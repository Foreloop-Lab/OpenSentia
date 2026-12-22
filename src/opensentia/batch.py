"""Homogeneous GPU worlds with independent frame trees and scheduled sensor streams."""

from collections import deque
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import asdict
from types import MappingProxyType
from typing import TYPE_CHECKING, Self

import numpy as np

from .compilation import Plan, batch_inputs, compile_inputs
from .core.clock import CLOCK_HZ, advance_steps, deadline, sampling_window, timing_columns
from .core.identity import new_branch_id
from .core.lifetime import Lifetime, initializing
from .core.signals import Calibration
from .core.state import checked, clone_array, decode_array, encode_array, seal
from .devices import DeviceArray, dispatch, pick, upload
from .errors import SentiaError, require
from .execution import build
from .rendering.snapshot import observe
from .sensing.actions import immediate_echo, prepare
from .sensing.motion import Graph
from .sensing.rig import Observer
from .sensing.signals import inertial_rows
from .sensing.vision import convert
from .specs import native
from .storage import canonical, sha
from .version import SCHEMAS
from .worlds.layout import World

# The view table goes directly into the native draw encoder. No camera readback.
_TRANSFORMS = """
@group(0) @binding(0) var<storage,read> config:array<vec4f>;
@group(0) @binding(1) var<storage,read> local:array<mat4x4f>;
@group(0) @binding(2) var<storage,read_write> cameras:array<vec4f>;
@compute @workgroup_size(64)
fn compose(@builtin(global_invocation_id) id:vec3u){
    let count=u32(config[0].x);
    let views=u32(config[0].y);
    let i=id.x;
    if 4u*i>=arrayLength(&cameras){return;}
    let base=i/views*count;
    let item=1u+2u*(i%views);
    var node=u32(config[item].x);
    var m=local[base+node];
    loop{
        let parent=i32(config[1u+2u*views+node].x);
        if parent<0{break;}
        node=u32(parent);
        m=local[base+node]*m;
    }
    for(var j=0u;j<4u;j++){
        cameras[4u*i+j]=vec4f(m[j].xyz,config[item+1u][j]);
    }
}
"""


class CameraBatch:
    def __init__(self, graphs, prepared):
        _, self.views, self.renderer = prepared
        self.spec = self.views.spec
        g = graphs[0]
        self.fixed = not any(g.dynamic for g in graphs)
        self.device = (
            not self.fixed
            and len(graphs) * len(self.views.names) >= 8
            and self.renderer.frame_resources["passes"] == 1
        )
        self.tables = None
        if self.device:
            e = len(self.views.indices)
            config: np.ndarray = np.zeros((1 + 2 * e + len(g.nodes), 4), "f4")
            config[0, :2] = [len(g.nodes), e]
            config[1 : 2 * e + 1 : 2, 0] = self.views.indices
            config[2 : 2 * e + 1 : 2] = self.views.intrinsics
            config[2 * e + 1 :, 0] = [p for _, _, p in g.nodes]
            self.config = upload(config)
            self.tables = DeviceArray((len(graphs), e, 4, 4), "f4")

    def sample(self, engine, graphs, seeds, locals_buffer):
        if self.device:
            dispatch(
                _TRANSFORMS,
                "compose",
                [self.config, locals_buffer, self.tables],
                ((len(graphs) * len(self.views.names) + 63) // 64, 1, 1),
            )
        elif not self.fixed or self.tables is None:
            table = (
                np.stack([g.global_table[self.views.indices] for g in graphs])
                .transpose(0, 1, 3, 2)
                .astype("f4")
            )
            table[:, :, :, 3] = self.views.intrinsics
            self.tables = table
        self.renderer.noise_seed = seeds
        rgb = observe(engine, self.views.camera(), renderer=self.renderer, cameras=self.tables).rgb
        if rgb.ndim == 4:
            rgb = rgb[None]
        return convert(rgb, self.spec)


if TYPE_CHECKING:
    from .worlds.accelerated import WarpEngine


class Batch(Lifetime["WarpEngine"]):
    """Each read consumes one released stream block. Rows carry local clocks and generations."""

    clock_hz = CLOCK_HZ

    @initializing
    def __init__(
        self,
        scene,
        count: int,
        *,
        rigs: list[Observer] | tuple[Observer, ...] | None = None,
        output="device",
        stream_seed=0,
        deterministic=True,
        capacity=64,
    ) -> None:
        """Start count homogeneous GPU worlds. A sequence of observers may vary pose within a shared topology. Close after use."""
        require(scene.observers is None, "observers", "Use one observer per world in Batch.")
        self._configure(
            scene.world,
            count,
            rigs if rigs is not None else scene.observer,
            scene._visual(),
            output,
            scene.actuators,
            stream_seed,
            deterministic,
            capacity,
            initial=True,
        )

    def _configure(
        self,
        world,
        count,
        observer,
        render,
        output,
        actuators,
        seed,
        deterministic,
        capacity,
        *,
        initial,
    ):
        (self.graphs, self.starts, seeds, self._options, self._execution, self.capacity) = (
            batch_inputs(
                Observer, world, count, observer, render, output, seed, deterministic, capacity
            )
        )
        self.count = count = len(self.graphs)
        self.seed = seeds[0]
        self._initial = np.asarray(seeds, "u4")
        self._seeds = self._initial.copy()
        g = self.graphs[0]
        self.spec, self.outputs = g.spec, g.outputs
        self.engine = build(world, self._execution, count)
        for graph in self.graphs:
            graph.world = self.engine.world
        prepared = compile_inputs(
            self.graphs,
            self._options,
            self._execution,
            actuators,
            self._cleanup,
            engine=self.engine,
            batch=True,
        )
        self._template, self.runtime = prepared.template, prepared.runtime
        self._base_calibration, self._calibration = prepared.physical, prepared.exports
        self.cameras = {k: CameraBatch(self.graphs, c) for k, c in prepared.cameras.items()}
        self.arrays = prepared.arrays
        self.history: dict[str, list[tuple[np.ndarray, ...] | None]] = {
            k: [None] * count for k, s in self.outputs.items() if s.kind == "imu"
        }
        self.schedule = g.schedule
        self.actuators = prepared.actuators
        self._device = any(cam.device for cam in self.cameras.values())
        self._local_only = (
            self._device
            and not (self.arrays or self.history)
            and all(cam.device for cam in self.cameras.values())
        )
        self._ticks = np.zeros(count, "i8")
        self._versions = np.zeros(count, "i8")
        self._queue: deque[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | DeviceArray]] = (
            deque()
        )
        self._last = {}
        self.branch_id = new_branch_id()
        self._refresh_keys()
        if not initial:
            return
        if self.history:
            for graph in self.graphs:
                graph.update(None, baseline=True)
        self._capture()
        if self.history:
            for graph in self.graphs:
                graph.update(None)

    def _refresh_keys(self):
        # Cache per-world keys outside the per-exposure GPU submission path.
        first = self.graphs[0]
        self.spec, self.outputs = first.spec, first.outputs
        self._base_calibration["links"] = first.calibration()["links"]
        if self.runtime:
            self._calibration["links"] = {
                k: self._base_calibration["links"][k] for k in self._calibration["links"]
            }
        self._keys = {
            k: np.array([g.outputs[k].device_key for g in self.graphs], "u4")
            for k, s in self.outputs.items()
            if s.kind in ("camera", "receptors", "imu")
        }

        self._bindings = tuple(self.calibration_for(i).source for i in range(self.count))
        self._plans = {}
        self._definition_id = None

    def seed_report(self) -> tuple[dict, ...]:
        """Return effective sensor seeds in world row order."""
        self.guard()
        return tuple(g.seed_report() for g in self.graphs)

    @property
    def calibration(self) -> Calibration:
        """Return public calibration bound to row zero."""
        return self.calibration_for(0)

    def calibration_for(self, world) -> Calibration:
        """Include the selected row's local mount geometry, excluding privileged pose."""
        self._ids([world])
        result = deepcopy(self._calibration)
        links = self.graphs[world].calibration()["links"]
        result["links"] = {k: links[k] for k in result["links"]}
        return Calibration(result, self.branch_id, world, int(self._versions[world]))

    @property
    def tick(self) -> int:
        """Return the global scheduler tick at 48,000 Hz."""
        self.guard()
        return self.engine.tick * self.graphs[0].step_ticks

    @property
    def world_ticks(self) -> tuple[int, ...]:
        """Return local ticks since each row's origin."""
        return tuple(self._ticks.tolist())

    @property
    def generations(self) -> tuple[int, ...]:
        """Identify replacement generations in row order."""
        return tuple(self._versions.tolist())

    @property
    def actions(self) -> dict:
        """Copy the public command limits and units."""
        return deepcopy(self._calibration["actions"])

    def _ids(self, worlds):
        self.guard()
        if worlds is None:
            return list(range(self.count))
        chosen = native(worlds, "worlds")
        require(
            isinstance(chosen, (list, tuple, range)), "worlds", "Supply row indices as a sequence."
        )
        ids = [native(i, "worlds") for i in chosen]
        require(
            ids
            and all(type(i) is int and 0 <= i < self.count for i in ids)
            and len(set(ids)) == len(ids),
            "worlds",
            "Select distinct world rows.",
        )
        return ids

    def act(self, *, worlds=None, **commands) -> None:
        """Submit commands for all worlds or a distinct subset at the current scheduler tick."""
        ids = self._ids(worlds)
        if self.runtime:
            self.runtime.guard()
        require(isinstance(commands, dict) and commands, "commands", "Supply named action rows.")
        pending = []
        for k, values in commands.items():
            if isinstance(values, np.ndarray):
                require(
                    values.ndim > 0
                    and values.dtype.kind in "iuf"
                    and not np.ma.isMaskedArray(values),
                    k,
                    "Supply numeric action rows.",
                )
            require(
                (k in self.graphs[0].motors or k in self.actuators)
                and isinstance(values, (tuple, list, np.ndarray))
                and len(values) == len(ids),
                "action",
                "Supply one row per world for an authorized action.",
            )
            for i, u in zip(ids, list(values), strict=True):
                pending.append(
                    (
                        i,
                        k,
                        *prepare(
                            self.graphs[i], self.actuators, k, u, self._last.get((i, k)), self.tick
                        ),
                    )
                )
        if immediate_echo(self.graphs[0], self.runtime, commands):
            self._delivery_window()

        with self.committing():
            for i, k, u, value in pending:
                if k in self.actuators:
                    self.actuators[k]._schedule(self.engine, u, name=f"{i}/{k}")
                    self.engine.pending[-1]["index"] = i
                else:
                    self.graphs[i].motors[k].submit(int(self._ticks[i]), value)
                self._last[i, k] = self.tick
            for key, s in self.outputs.items():
                if s.kind == "echo" and s.frame in commands:
                    v = np.zeros(
                        (self.count, *self._base_calibration["streams"][key]["shape"]), float
                    )
                    for row, name, _, value in pending:
                        if name == s.frame:
                            v[row] = value
                    self._enqueue(key, v, np.isin(np.arange(self.count), ids))

    def _enqueue(self, key, v, mask):
        s = self.outputs[key]
        if not isinstance(v, DeviceArray):
            if s.kind in ("joint", "echo"):
                if s.noise_std or s.quantization:
                    for i in np.flatnonzero(mask):
                        v[i] = self.graphs[i].feedback(key, v[i])
                v = v.astype("f4")
            if not self.runtime and self._execution["output"] != "numpy":
                v = upload(v, self._execution["output"] == "dlpack")
        elif not self.runtime and self._execution["output"] == "numpy":
            v = v.numpy()
        if self.runtime:
            for channel, values, _ in self.runtime.feed(key, v, self._ticks.copy(), mask):
                timing = self.runtime.clocks[channel]
                due = deadline(self.tick, timing)
                self._queue_row(channel, values, mask, due)
            return
        self._queue_row(key, v, mask, deadline(self.tick, s))

    def _queue_row(self, key, v, mask, ready):
        versions = np.where(mask, self._versions, -1)
        event = (ready, key, self._ticks.copy(), versions, v)
        if not self._queue or self._queue[-1][0] <= ready:
            self._queue.append(event)
        else:
            self._queue.insert(next(i for i, b in enumerate(self._queue) if b[0] > ready), event)

    def _capture(self):
        local = None
        for key, (period, phase) in self.schedule.items():
            mask = self._ticks % period == phase
            if not mask.any():
                continue
            s = self.outputs[key]
            if key in self.cameras:
                if self._device and local is None:
                    local = upload(
                        np.stack([g.local.transpose(0, 2, 1) for g in self.graphs]).astype("f4")
                    )
                seeds = self._keys[key] + self._ticks.astype("u4") * 0x85EBCA6B
                v = self.cameras[key].sample(self.engine, self.graphs, seeds, local)
            elif key in self.arrays:
                v = self.arrays[key].sample(self.engine, self.graphs, seeds=self._keys[key])
            elif s.kind == "joint":
                v = np.array(
                    [
                        np.concatenate((g.motors[s.frame].q, g.motors[s.frame].v))
                        for g in self.graphs
                    ]
                )
            else:
                v = inertial_rows(
                    self.graphs,
                    self.history[key],
                    mask,
                    s,
                    self._keys[key],
                    self._execution["output"] == "dlpack",
                )
            if mask.any():
                self._enqueue(key, v, mask)

    @property
    def time(self) -> float:
        """Return global scheduler time in seconds. World ages can differ after reset."""
        return self.tick / CLOCK_HZ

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
        if self.runtime:
            self.runtime.guard()
        steps = advance_steps(
            self.graphs[0].step_ticks,
            self.engine.frame_step,
            ms=ms,
            seconds=seconds,
            frames=frames,
            steps=steps,
            ticks=ticks,
        )
        remaining = steps * self.graphs[0].step_ticks
        while remaining:
            dt = sampling_window(self._ticks, self.schedule, remaining)
            window = self._delivery_window()
            if window is not None:
                dt = min(dt, window)
            with self.committing():
                self.engine.step(dt // self.graphs[0].step_ticks)
                remaining -= dt
                self._ticks += dt
                for graph, t in zip(self.graphs, self._ticks.tolist(), strict=True):
                    graph.advance(t, local_only=self._local_only)
                self._capture()
        return self

    def read(self, worlds=None) -> Mapping[str, object]:
        """Consume a ready block. Inspect world indices and local timing before using rows."""
        ids = self._ids(worlds)
        if self.runtime:
            self.runtime.guard()
        for index, (ready, key, ticks, versions, v) in enumerate(self._queue):
            if ready > self.tick:
                break
            valid = [i for i in ids if versions[i] == self._versions[i]]
            if not valid:
                continue
            self.engine.validate()
            values = v if valid == list(range(self.count)) else pick(v, valid)
            if isinstance(values, DeviceArray):
                values = values.readonly()
            delivered = tuple(versions[valid].tolist())
            if len(valid) == self.count:
                del self._queue[index]
            else:
                versions[valid] = -1
                if not (versions == self._versions).any():
                    del self._queue[index]
            if self.runtime:
                eyes = self.runtime.views.get(key, ())
                c = self.runtime.clocks[key]
                timing = timing_columns(c, ticks[valid])
            else:
                eyes = self.cameras[key].views.names if key in self.cameras else ()
                timing = timing_columns(self.outputs[key], ticks[valid])
            return MappingProxyType(
                dict(
                    stream=key,
                    observer="default",
                    values=values,
                    eyes=eyes,
                    worlds=tuple(valid),
                    branch_id=self.branch_id,
                    bindings=tuple(self._bindings[i] for i in valid),
                    generations=delivered,
                    release_tick=ready,
                    read_ticks=self._ticks[valid],
                    timing=timing,
                )
            )
        return MappingProxyType({})

    def drain(self) -> Iterator[Mapping[str, object]]:
        """Yield all ready blocks in order without advancing time."""
        while value := self.read():
            yield value

    def reset(self, worlds=None) -> None:
        """Reset selected rows and invalidate their prior deliveries."""
        self._replace(self._ids(worlds), None)

    def copy_world(self, source, targets) -> None:
        """Replace targets with the source world state and advance target generations."""
        self._ids([source])
        ids = self._ids(targets)
        require(source not in ids, "source", "Choose distinct destinations.")
        self._replace(ids, source)

    def _replace(self, ids, source):
        with self.committing():
            self.engine.copy_state(ids, source)
            self._ticks[ids] = 0 if source is None else self._ticks[source]
            self._seeds[ids] = self._initial[ids] if source is None else self._seeds[source]
            self._versions[ids] += 1
            self._queue = deque(
                entry for entry in self._queue if (entry[3] == self._versions).any()
            )
            for i in ids:
                old = self.graphs[source] if source is not None else None
                if old is None:
                    # All rows share one compiled flow. Reset the pose and sensors
                    # without looking the existing nodes up in a candidate list.
                    start = self.starts[i].copy()
                    start.pop("flow", None)
                    spec = Observer.parse(start)
                    spec._flow = self.graphs[i].spec._flow
                else:
                    spec = old.spec
                g = self.graphs[i] = Graph(
                    spec,
                    self.engine.world,
                    stream_seed=int(self._seeds[i]),
                )
                if old is not None:
                    g.restore(old.snapshot())
                elif self.history:
                    g.update(None, baseline=True)
                for key, h in self.history.items():
                    j = g.index[self.outputs[key].frame]
                    h[i] = (
                        h[source]
                        if old
                        else (g.global_table[j, :3, :3].copy(), g.rate[j, 0].copy())
                        if not self.outputs[key].phase_ticks
                        else None
                    )
                if old is None and self.history:
                    g.update(None)
                for name in self._calibration["actions"]:
                    self._last.pop((i, name), None)
                    if (source, name) in self._last:
                        self._last[i, name] = self._last[source, name]

            for cam in self.cameras.values():
                if cam.fixed:
                    cam.tables = None
                    cam.fixed = not any(g.dynamic for g in self.graphs)
            self._refresh_keys()
            if self.runtime:
                self.runtime.replace(ids, source)

    def _delivery_window(self):
        """Stop at the first physical step with a full set of unread deliveries."""
        if len(self._queue) < self.capacity:
            return None
        # The queue is in global arrival order. All simultaneous arrivals are atomic.
        delta = self._queue[self.capacity - 1][0] - self.tick
        if delta <= 0:
            raise SentiaError(
                "BACKPRESSURE", "capacity", "Read delivered rows before advancing.", retry=True
            )
        step = self.graphs[0].step_ticks
        return ((delta + step - 1) // step) * step

    def plan(self, world: int = 0) -> Plan:
        """Inspect the compiled host plan for one current row."""
        self._ids([world])
        if world not in self._plans:
            self._plans[world] = self._template.bind(
                self.graphs[world],
                self._base_calibration,
                self.calibration_for(world),
                self.runtime,
                world=world,
                generation=int(self._versions[world]),
            )
        return self._plans[world]

    @property
    def definition_id(self) -> str:
        """Identify the complete host batch definition."""
        self.guard()
        if self._definition_id is None:
            self._definition_id = sha(
                canonical(
                    dict(
                        rows=[self.plan(i).definition_id for i in range(self.count)],
                        starts=self.starts,
                        seed=self.seed,
                        capacity=self.capacity,
                        execution=self._execution,
                    )
                )
            )
        return self._definition_id

    def plugin_report(self) -> dict | None:
        """Inspect plugin execution and transfer details if a graph is active."""
        self.guard()
        return self.runtime.report() if self.runtime else None

    def snapshot(self) -> dict:
        """Serialize privileged state including pending rows and plugin history."""
        return seal(self._state(encode_array))

    def _state(self, store):
        self.guard()
        return dict(
            schema=SCHEMAS["batch"],
            **({"flow": self.runtime.snapshot(store)} if self.runtime else {}),
            world=self.engine.snapshot() if store is encode_array else None,
            capacity=self.capacity,
            seed=self.seed,
            seeds=self._seeds.tolist(),
            versions=self.generations,
            ticks=self.world_ticks,
            starts=deepcopy(self.starts),
            graphs=[
                [g.spec if store is clone_array else g.spec.to_dict(), g.snapshot()]
                for g in self.graphs
            ],
            execution=self._execution,
            render=self._options,
            actuators={k: asdict(a) for k, a in self.actuators.items()},
            last=[[i, k, t] for (i, k), t in self._last.items()],
            queue=[[r, k, t.tolist(), v.tolist(), store(a)] for r, k, t, v, a in self._queue],
            history={
                k: [None if m is None else [v.tolist() for v in m] for m in h]
                for k, h in self.history.items()
            },
        )

    @classmethod
    def restore(cls, snapshot, *, assets=(), plugins=()) -> Self:
        """Restore a sealed batch with matching resources on a compatible device."""
        return cls._resume(checked(snapshot, SCHEMAS["batch"]), assets=assets, plugins=plugins)

    @classmethod
    def _resume(cls, data, *, assets=(), plugins, source: "WarpEngine|None" = None):
        world = (
            source.world
            if source is not None
            else World.parse(data["world"]["world"], assets=assets)
        )
        exe = data["execution"]
        b = cls.__new__(cls)
        b._begin()
        with b.committing():
            b._configure(
                world,
                len(data["graphs"]),
                [
                    s if source is not None else Observer.parse(s, plugins=plugins)
                    for s, _ in data["graphs"]
                ],
                render=data["render"],
                output=exe["output"],
                deterministic=exe["deterministic"],
                capacity=data["capacity"],
                actuators=data["actuators"],
                seed=data["seed"],
                initial=False,
            )
            require(b.execution == exe, "device", "Use the original adapter.", "SNAPSHOT_MISMATCH")
            if source is not None:
                source.transfer_into(b.engine)
            else:
                b.engine.restore(data["world"])
            b.starts = data["starts"]
            b._ticks = np.asarray(data["ticks"], "i8")
            b._versions = np.asarray(data["versions"], "i8")
            b._seeds = np.asarray(data["seeds"], "u4")
            for i, (_, state) in enumerate(data["graphs"]):
                g = b.graphs[i]
                if g.stream_seed != int(b._seeds[i]):
                    g = b.graphs[i] = Graph(g.spec, b.engine.world, stream_seed=int(b._seeds[i]))
                g.restore(state)
            b._refresh_keys()
            if b.runtime:
                b.runtime.restore(data["flow"])
            b._queue = deque(
                (r, k, np.asarray(t, "i8"), np.asarray(v, "i8"), decode_array(a))
                for r, k, t, v, a in data["queue"]
            )
            b._last = {(i, k): t for i, k, t in data["last"]}
            b.history = {
                k: [None if m is None else tuple(map(np.asarray, m)) for m in h]
                for k, h in data["history"].items()
            }
        return b

    def fork(self) -> Self:
        """Copy the batch into an independent branch without serializing it to disk."""
        return type(self)._resume(self._state(clone_array), source=self.engine, plugins=())
