"""Physical progression, causal signal delivery and resumable environmental state."""

import math
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Self

import numpy as np

from ..compilation import Plan, compile_inputs, session_inputs
from ..core.clock import (
    CLOCK_HZ,
    advance_steps,
    exposure_start,
    period_ticks,
    sampling_window,
    timing_columns,
)
from ..core.lifetime import Lifetime, initializing
from ..core.signals import Calibration
from ..core.state import checked, clone_array, decode_array, encode_array, seal
from ..devices import DeviceArray, upload
from ..errors import require
from ..execution import Devices, build
from ..recording import record
from ..rendering.snapshot import extract
from ..specs import number
from ..storage import canonical, sha
from ..version import SCHEMAS, version_info
from ..worlds.layout import World
from .actions import immediate_echo, prepare
from .checkpoints import CameraHandle, remember
from .modalities import CONTACT_CHANNELS, signal_bounds
from .motion import Graph
from .rig import Observer
from .sound import Transducer
from .streams import Cursor, Delivery, Observation, Stream
from .vision import convert, rgb_codes

_Command = (
    float
    | dict[str, float | np.generic]
    | list[float]
    | tuple[float, ...]
    | np.ndarray
    | np.generic
)


@dataclass(frozen=True, slots=True)
class Port:
    """Cooperative interface. Use a process boundary for untrusted consumers."""

    calibration: dict
    actions: dict
    _read: Callable[[Cursor | None], tuple[Mapping[str, Stream], Cursor]]
    _submit: Callable[[dict[str, _Command]], None]
    _oldest: Callable[[], Cursor]

    def read(self, *, since: Cursor | None = None) -> Observation:
        """Acknowledge arrived streams. Use a retained cursor to look back in buffer mode."""
        return Observation(*self._read(since))

    def act(self, **commands: _Command) -> None:
        """Submit each action by name with a full axis mapping or ordered values."""
        self._submit(commands)

    def oldest_cursor(self) -> Cursor:
        """Accept any gap before the oldest retained batch and return its local cursor."""
        return self._oldest()


def _gyro(previous, current, dt):
    r = previous.T @ current
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) * 0.5
    sine = np.linalg.norm(axis)
    cosine = (np.trace(r) - 1) * 0.5
    require(
        cosine > -0.999999, "imu", "Increase IMU frequency to resolve rotation.", "TIMING_ERROR"
    )
    return axis * (math.atan2(sine, cosine) / sine if sine > 1e-12 else 1) / dt


class _CameraTrack:
    """Scheduler-owned camera state."""

    clock_hz = CLOCK_HZ

    def __init__(self, receiver, key, options, capacity):
        self.receiver = receiver
        self.engine = receiver.engine
        self.key = key
        self.execution = receiver.execution
        self.step_ticks = receiver.graph.step_ticks
        self._render, self.views, self.renderer = options
        self._inspection: deque = deque(maxlen=capacity)
        self.spec = self.views.spec

    @property
    def tick(self):
        return self.receiver.graph.tick

    @property
    def calibration(self):
        return self.receiver.calibration

    @property
    def branch_id(self):
        return self.receiver.delivery.branch_id

    def _capture(self):
        if self._inspection.maxlen:
            self._inspection.append(remember(self))
        rgb = self.views.capture(self.engine, self.renderer).rgb
        if rgb.ndim == 4:
            rgb = rgb[None]
        rng = (
            self.receiver.random.get(self.key)
            if self.renderer.config["backend"] != "wgpu"
            else None
        )
        values = (
            convert(rgb_codes(rgb, self.renderer, self.spec.noise_std, rng), self.spec)
            if rng
            else convert(rgb, self.spec)
        )
        start = self.renderer.last_receipt.get("exposure", {}).get("start_tick", self.tick)
        self.receiver._emit(self.key, values, start=start)


class _Receiver:
    """A single actor's capabilities, clocks, histories and isolated delivery queue."""

    def __init__(self, owner, name, spec, actuators):
        self.owner = owner
        self.engine = owner.engine
        self.execution = owner.execution
        self.name = name
        self.graph = g = Graph(spec, self.engine.world, name, owner.stream_seed)
        self.delivery = Delivery(*owner.buffer)
        owner.own(self)
        self.last = {}
        self.cameras = {}
        self.arrays = {}
        self.random = {}
        self.history = {}
        self.signals = {}
        self.gpu = self.execution["sensors"] == "gpu"
        self.timing = g.schedule
        self.echo: dict[str, list[str]] = {}
        prepared = compile_inputs(
            [g], owner.render, self.execution, actuators, owner._cleanup, engine=self.engine
        )
        self.plan, self.runtime = prepared.plan(g), prepared.runtime
        self.actuators = prepared.actuators
        self.arrays = prepared.arrays
        self._calibration = prepared.exports
        for k, s in g.outputs.items():
            if k in self.arrays:
                continue
            if s.noise_std and s.kind not in ("joint", "echo"):
                self.random[k] = np.random.default_rng(s.seed)
            if s.kind == "echo":
                self.echo.setdefault(s.frame, []).append(k)
                continue
            if k in prepared.cameras:
                self.cameras[k] = _CameraTrack(
                    self, k, prepared.cameras[k], owner.inspection_capacity
                )
            if s.kind in CONTACT_CHANNELS or s.kind == "imu" and self.gpu:
                if self.gpu:
                    from .signals import Signals

                    self.signals[k] = Signals(self.engine, s, self.execution["output"])
                else:
                    self.signals[k] = Transducer(s)
        self.views = (
            self.runtime.views
            if self.runtime
            else {k: v.views.names for k, v in self.cameras.items()}
        )
        self._calibration = Calibration(self._calibration, self.delivery.branch_id)
        self.fast = (
            not any(a.span for a in self.arrays.values())
            and not any(s.kind in CONTACT_CHANNELS for s in g.outputs.values())
            and not any(t.renderer.optics and t.renderer.optics.span for t in self.cameras.values())
        )

    @property
    def tick(self):
        return self.graph.tick

    @property
    def calibration(self):
        return deepcopy(self._calibration)

    def close(self):
        self.delivery.pending.clear()
        self.delivery.blocks.clear()
        for track in getattr(self, "cameras", {}).values():
            track._inspection.clear()
        for name in ("cameras", "arrays", "signals", "history"):
            getattr(self, name, {}).clear()
        # Ports retain bound callbacks. Drop the graph and runtime along with the engine.
        self.engine = self.graph = self.runtime = None

    def reference(self, key):
        info = self._calibration["streams"][key]["provenance"]
        refs = [self.cameras[k].renderer.reference for k in info["sources"] if k in self.cameras]
        return (
            refs[0] if not info["stages"] and refs else dict(sources=refs, plan_id=info["plan_id"])
        )

    def take(self, cursor=None):
        self.owner.guard()
        if self.runtime:
            self.runtime.guard()
        return self.delivery.take(
            cursor,
            tick=self.tick,
            views=self.views,
            binding=self._calibration.source,
            specs=self._calibration["streams"],
        )

    def port(self):
        self.owner.guard()
        return Port(
            deepcopy(self._calibration),
            deepcopy(self._calibration["actions"]),
            self.take,
            self.act,
            self.oldest_cursor,
        )

    def oldest_cursor(self):
        self.owner.guard()
        return self.delivery.oldest_cursor()

    def act(self, commands):
        self.owner.guard()
        if self.runtime:
            self.runtime.guard()
        require(
            isinstance(commands, dict) and commands,
            "commands",
            "Supply a nonempty mapping of action names to values.",
        )
        pending = [
            (k, *prepare(self.graph, self.actuators, k, u, self.last.get(k), self.tick))
            for k, u in commands.items()
        ]
        if self.echo and immediate_echo(self.graph, self.runtime, commands):
            self.delivery.before_step()
        with self.owner.committing():
            for name, raw, value in pending:
                if name in self.graph.motors:
                    self.graph.motors[name].submit(self.tick, value)
                else:
                    self.actuators[name]._schedule(self.engine, raw, name=self.name + "/" + name)
                self.last[name] = self.tick
                for key in self.echo.get(name, ()):
                    self._emit(key, [value])
            self.delivery.release(self.tick, validate=self.engine.validate)

    def _emit(self, key, values, ends=None, start=None):
        s = self.graph.outputs[key]
        if ends is None:
            ends = np.array([self.tick], np.int64)
        timing = timing_columns(s, ends, start)
        output = self.execution["output"]
        if isinstance(values, DeviceArray):
            if output == "numpy" and not self.runtime:
                values = values.numpy()
        elif s.kind in ("joint", "echo"):
            values = self.graph.feedback(key, values)
        elif s.kind not in ("camera", "receptors"):
            v = np.asarray(values, float)
            if s.noise_std:
                v = v + self.random[key].normal(0, s.noise_std, v.shape)
            if s.quantization:
                v = np.rint(v / s.quantization) * s.quantization
            if s.kind in CONTACT_CHANNELS:
                v = np.clip(v, *signal_bounds(s))
            values = v.astype("f4")
        if self.runtime:
            self.runtime.deliver(self.delivery, key, values, timing)
            return
        if output != "numpy" and not isinstance(values, DeviceArray):
            values = upload(values, output == "dlpack")
        self.delivery.enqueue(key, values, timing)

    def _motion(self, key, s):
        g = self.graph
        i = g.index[s.frame]
        rotation = g.global_table[i, :3, :3].copy()
        velocity = g.rate[i, 0].copy()
        if key in self.history:
            old, previous = self.history[key]
            if self.gpu:
                value = self.signals[key].sample(
                    self.tick, motion=(old, rotation, previous, velocity)
                )
            else:
                specific = rotation.T @ ((velocity - previous) * s.frequency - g.world.gravity)
                value = [np.concatenate([specific, _gyro(old, rotation, 1 / s.frequency)])]
            self._emit(key, value)
        self.history[key] = (rotation, velocity)

    def _contact(self, key, s, initial):
        sig = self.signals[key]
        if self.gpu:
            sig.observe(self.tick)
        else:
            sig.observe(self.tick, self.engine.contacts(), self.engine.world)
        period, phase = self.timing[key]
        first = 0 if initial else self.tick - self.graph.step_ticks + 1
        first += (phase - first) % period
        ticks: np.ndarray = np.arange(first, self.tick + 1, period, dtype=np.int64)
        pos = None
        if s.kind == "sound":
            pose = self.graph.pose(s.frame)
            off = np.array([-0.5, 0.5]) if s.ear_spacing_m else np.zeros(1)
            ears = pose.position + off[:, None] * s.ear_spacing_m * pose.orientation[:, 0]
            pos = np.repeat(self.history.get(key, (ears,))[0][None], len(ticks), axis=0)
            if len(ticks) and ticks[-1] == self.tick:
                pos[-1] = ears
            self.history[key] = (ears,)
        if len(ticks):
            if self.gpu:
                v = sig.sample(self.tick, ticks, pos)
            elif s.kind == "sound":
                v = sig.audio(ticks, pos)
            elif s.kind == "touch":
                v = [[sig.pressure_pa]]
            else:
                v = sig.vibration(ticks)
            self._emit(key, v, ticks)
        if not self.gpu:
            sig.expire(self.tick)

    def _sample(self, initial=False):
        g = self.graph
        if initial:
            g.update(self.engine, baseline=True)
        for key, (period, phase) in self.timing.items():
            s = g.outputs[key]
            if s.kind in CONTACT_CHANNELS:
                self._contact(key, s, initial)
                continue
            if key in self.arrays:
                array = self.arrays[key]
                until = (phase - self.tick) % period
                if until <= array.span:
                    prior = self.history.pop(key, (None,))[0]
                    values = array.sample(self.engine, g, until=until, prior=prior)
                    if until:
                        self.history[key] = (values,)
                    else:
                        self._emit(key, values, start=exposure_start(self.tick, array.span))
                continue
            if (self.tick - phase) % period:
                if key in self.cameras:
                    t = self.cameras[key]
                    if t.renderer.optics and t.renderer.optics.span:
                        t.renderer.retain(extract(self.engine, t.renderer), t.views.camera())
                continue
            if s.kind == "camera":
                self.cameras[key]._capture()
            elif s.kind == "imu":
                self._motion(key, s)
            elif s.kind == "joint":
                if s.frame in g.motors:
                    m = g.motors[s.frame]
                    value = np.concatenate([m.q, m.v])
                else:
                    source = (
                        self.engine.inspect() if hasattr(self.engine, "gather") else self.engine
                    )
                    value = source.joint(g.spec.frames[s.frame].mount)
                self._emit(key, [value])

        if initial and g.has_imu:
            g.update(self.engine)
        self.delivery.release(self.tick, validate=self.engine.validate)

    def snapshot(self, store):
        arrays: dict[str, np.ndarray | DeviceArray] = {}
        optics = {}
        for key, track in self.cameras.items():
            if track.renderer.optics:
                temp: dict = {}
                state = track.renderer.optics.state(temp)
                optics[key] = [state, {k: store(v) for k, v in temp.items()}]
        return dict(
            definition=self.graph.spec if store is clone_array else self.graph.spec.to_dict(),
            **({"flow": self.runtime.snapshot(store)} if self.runtime else {}),
            graph=self.graph.snapshot(),
            last=dict(self.last),
            actuators={k: asdict(v) for k, v in self.actuators.items()},
            delivery=self.delivery.state(arrays),
            arrays={k: store(v) for k, v in arrays.items()},
            random={k: v.bit_generator.state for k, v in self.random.items()},
            history={k: [store(v) for v in rows] for k, rows in self.history.items()},
            optics=optics,
            signals={k: v.snapshot() for k, v in self.signals.items()},
        )

    def restore(self, data):
        self.graph.restore(data["graph"], self.engine)
        if self.runtime:
            self.runtime.restore(data["flow"])
        require(
            self.tick == self.owner.tick, "tick", "Restore matching clocks.", "SNAPSHOT_MISMATCH"
        )
        self.delivery = Delivery.restore(
            data["delivery"], {k: decode_array(v) for k, v in data["arrays"].items()}, self.tick
        )
        self._calibration = Calibration(self._calibration, self.delivery.branch_id)
        self.history = {
            k: tuple(decode_array(v) for v in rows) for k, rows in data["history"].items()
        }
        self.last = data["last"]
        for k, state in data["random"].items():
            self.random[k].bit_generator.state = state
        for k, state in data["signals"].items():
            self.signals[k].restore(state)
        for k, (state, values) in data["optics"].items():
            self.cameras[k].renderer.optics.restore(
                state,
                {name: decode_array(v) for name, v in values.items()},
                {
                    self.engine.names.index(name): asset
                    for name, asset in self.engine.world.visuals.items()
                },
            )


if TYPE_CHECKING:
    from ..worlds.engine import Engine


class Session(Lifetime["Engine"]):
    """One world clock. Independent consumers receive only their authorized ports."""

    clock_hz = CLOCK_HZ

    @initializing
    def __init__(
        self,
        scene,
        *,
        device: str = "auto",
        devices: Devices | None = None,
        output: str = "auto",
        stream_seed: int = 0,
        deterministic: bool = True,
        mode: str = "stream",
        capacity: int = 256,
        overflow: str = "pause",
        inspection_capacity: int = 0,
    ) -> None:
        """Start a Scene at tick zero. Capacity counts unread delivery blocks."""
        world = scene.world
        specs, drives, self.stream_seed, self._render, self._execution = session_inputs(
            Observer,
            world,
            scene.observer,
            **scene._settings(device, devices, output, stream_seed, deterministic),
        )
        self.engine = build(world, self.execution)
        self._init(
            (mode, number(capacity, "capacity", 1, 10**8, integer=True), overflow),
            inspection_capacity,
        )
        self._receivers = {k: _Receiver(self, k, s, drives.get(k, {})) for k, s in specs.items()}
        self._identify()
        for r in self._receivers.values():
            r._sample(initial=True)

    def _identify(self):
        self._branches = MappingProxyType(
            {k: r.delivery.branch_id for k, r in self._receivers.items()}
        )
        self.definition_id = sha(
            canonical(
                dict(
                    observers={k: r.plan.definition_id for k, r in self._receivers.items()},
                    buffer=self.buffer,
                    execution=self._execution,
                )
            )
        )

    def _init(self, buffer, inspection_capacity):
        self.step_ticks = period_ticks(self.engine.hz)
        self.buffer = buffer
        self.inspection_capacity = number(
            inspection_capacity, "inspection_capacity", 0, 10**6, integer=True
        )

    @property
    def observer_branches(self) -> Mapping[str, str]:
        """Read-only host routing identities, without live sampling objects."""
        self.guard()
        return self._branches

    def observer_definition(self, observer: str | None = None) -> Observer:
        """Return an editable copy for constructing another environment."""
        return self._receiver(observer).graph.spec.copy()

    def _receiver(self, observer=None) -> _Receiver:
        self.guard()
        if observer is None and len(self._receivers) == 1:
            return next(iter(self._receivers.values()))
        require(observer in self._receivers, "observer", "Select an existing observer by name.")
        return self._receivers[observer]

    def camera(self, key: str | None = None, *, observer: str | None = None) -> CameraHandle:
        """Query a physical camera by stream. Its host handle expires on close."""
        cameras = self._receiver(observer).cameras
        if key is None and len(cameras) == 1:
            return CameraHandle(next(iter(cameras.values())))
        require(key in cameras, "camera", "Select a named camera stream.")
        return CameraHandle(cameras[key])

    def port(self, observer: str | None = None) -> Port:
        """Bind to one observer's permitted actions and arrived exports."""
        return self._receiver(observer).port()

    def read(self, *, since: Cursor | None = None, observer: str | None = None) -> Observation:
        """Read one observer's exports on the same cursor as its Port."""
        return Observation(*self._receiver(observer).take(since))

    def oldest_cursor(self, observer=None) -> Cursor:
        """Return the earliest retained cursor for this observer and branch."""
        return self._receiver(observer).delivery.oldest_cursor()

    def stats(self, observer=None) -> dict:
        """Report retained and in-flight bytes, queue counts and drops."""
        return dict(tick=self.tick, **self._receiver(observer).delivery.stats())

    def record(self, path, *, observer=None) -> AbstractContextManager[None]:
        """Open an exclusive .osr file for arrived exports and read receipts. Close to seal it."""
        r = self._receiver(observer)
        calibration = r.calibration
        return record(
            r.delivery,
            path,
            calibration,
            {k: r.reference(k) for k in calibration.source.images},
        )

    @property
    def tick(self) -> int:
        """Return the local simulation time in 48,000 Hz ticks."""
        self.guard()
        return self.engine.tick * self.step_ticks

    @property
    def time(self) -> float:
        """Return elapsed simulation time in seconds."""
        return self.tick / CLOCK_HZ

    @property
    def calibration(self) -> Calibration:
        """Return the single observer's public signal and action geometry."""
        return self._receiver().calibration

    @property
    def branch_id(self) -> str:
        """Identify the single observer's current delivery branch."""
        return self._receiver().delivery.branch_id

    def act(self, **commands: _Command) -> None:
        """Submit a mapping of bounded commands at this tick. Rejected commands have no effect."""
        self._receiver().act(commands)

    def plan(self, observer: str | None = None) -> Plan:
        """Return the immutable host compilation plan for one observer."""
        return self._receiver(observer).plan

    def seed_report(self, observer=None) -> dict:
        """Inspect effective sensor seeds, including explicit overrides."""
        return self._receiver(observer).graph.seed_report()

    def manifest(self) -> dict:
        """Copy the host execution report with definitions, devices and provenance."""
        self.guard()
        return deepcopy(
            dict(
                schema=SCHEMAS["execution"],
                versions=version_info(),
                execution=self.execution,
                physics=self.engine.metadata,
                world_sha256=self.engine.world.digest,
                definition_id=self.definition_id,
                assets={k: v.digest for k, v in self.engine.world.visuals.items()},
                observers={
                    k: dict(
                        definition=r.graph.spec.to_dict(),
                        plan_id=r.plan.digest,
                        definition_id=r.plan.definition_id,
                        seeds=r.graph.seed_report(),
                        **({"flow": r.runtime.report()} if r.runtime else {}),
                        calibration=r.calibration,
                        render={
                            name: data["render"]
                            for name, data in r.plan.describe()["resources"].items()
                        },
                        frame_resources={
                            name: t.renderer.frame_resources for name, t in r.cameras.items()
                        },
                        actuators={a: asdict(v) for a, v in r.actuators.items()},
                    )
                    for k, r in self._receivers.items()
                },
            )
        )

    def advance(
        self,
        *,
        ms: int | float | None = None,
        seconds: int | float | None = None,
        frames: int | None = None,
        steps: int | None = None,
        ticks: int | None = None,
    ) -> Self:
        """Advance one exact interval. Frames count world frame periods, excluding the initial instant."""
        self.guard()
        steps = advance_steps(
            self.step_ticks,
            self.engine.frame_step,
            ms=ms,
            seconds=seconds,
            frames=frames,
            steps=steps,
            ticks=ticks,
        )
        while steps:
            n = steps
            for r in self._receivers.values():
                if r.runtime:
                    r.runtime.guard()
                r.delivery.before_step()
                if not r.fast:
                    n = 1
                if n > 1:
                    n = sampling_window(self.tick, r.timing, n * self.step_ticks) // self.step_ticks
                    for q in r.delivery.pending.values():
                        if q:
                            n = min(
                                n,
                                max(
                                    1,
                                    (int(q[0].timing[0, 3]) - self.tick + self.step_ticks - 1)
                                    // self.step_ticks,
                                ),
                            )
            with self.committing():
                self.engine.step(n)
                steps -= n
                for r in self._receivers.values():
                    r.graph.advance(self.tick, self.engine)
                    r._sample()
        return self

    def snapshot(self) -> dict:
        """Serialize privileged state including in-flight samples for exact restoration."""
        return seal(self._state(encode_array))

    def _state(self, store):
        self.guard()
        return dict(
            schema=SCHEMAS["environment"],
            world=self.engine.snapshot() if store is encode_array else None,
            stream_seed=self.stream_seed,
            buffer=self.buffer,
            render=self.render,
            execution=self.execution,
            receivers={name: r.snapshot(store) for name, r in self._receivers.items()},
        )

    @classmethod
    def restore(cls, snapshot, *, assets=(), inspection_capacity=0, plugins=()) -> Self:
        """Restore a sealed host snapshot with matching assets and trusted plugin implementations."""
        return cls._resume(
            checked(snapshot, SCHEMAS["environment"]),
            assets=assets,
            plugins=plugins,
            inspection_capacity=inspection_capacity,
        )

    @classmethod
    def _resume(
        cls, data, *, assets=(), plugins, inspection_capacity, source: "Engine|None" = None
    ):
        env = cls.__new__(cls)
        env._begin()
        with env.committing():
            env._execution = data["execution"]
            env.stream_seed = data["stream_seed"]
            if env.execution["adapter"] is not None:
                from ..devices import describe

                require(
                    describe() == env.execution["adapter"],
                    "adapter",
                    "Use the recorded device.",
                    "SNAPSHOT_MISMATCH",
                )
            env._render = data["render"]
            if source is not None:
                env.engine = build(source.world, env._execution)
                source.transfer_into(env.engine)
            else:
                env.engine = build(
                    World.parse(data["world"]["world"], assets=assets), env.execution
                ).restore(data["world"])
            env._init(data["buffer"], inspection_capacity)
            env._receivers = {}
            for name, entry in data["receivers"].items():
                r = env._receivers[name] = _Receiver(
                    env,
                    name,
                    entry["definition"]
                    if source is not None
                    else Observer.parse(entry["definition"], plugins=plugins),
                    entry["actuators"],
                )
                r.restore(entry)
            env._identify()
        return env

    @property
    def render(self) -> dict | None:
        """Copy the resolved global rendering options, if visual sources exist."""
        return deepcopy(self._render)

    def fork(self) -> Self:
        """Branch from the current tick, preserving simulation state and pending deliveries."""
        child = type(self)._resume(
            self._state(clone_array),
            source=self.engine,
            inspection_capacity=self.inspection_capacity,
            plugins=(),
        )
        for k, r in self._receivers.items():
            for name, t in r.cameras.items():
                child._receivers[k].cameras[name]._inspection = t._inspection.copy()
        return child
