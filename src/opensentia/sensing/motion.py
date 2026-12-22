"""Compiled transforms and independently delayed joint controllers."""

import math
from collections import deque
from dataclasses import asdict, replace

import numpy as np

from ..core.clock import CLOCK_HZ, period_ticks
from ..core.identity import identifier, seed_for
from ..core.signals import physical
from ..errors import require
from ..geometry.rotation import Pose, matrix, rotation
from ..specs import number, vector
from ..version import SCHEMAS
from .actions import actuator_spec
from .modalities import CONTACT_CHANNELS


def rotation_ypr(angles):
    yaw, pitch, roll = angles
    return rotation((0, 0, yaw)) @ rotation((pitch, 0, 0)) @ rotation((0, roll, 0))


def turn(axis, q):
    x, y, z = axis
    c = math.cos(q)
    return (
        c * np.eye(3)
        + (1 - c) * np.outer(axis, axis)
        + math.sin(q) * np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    )


class Motor:
    def __init__(self, joint, seed):
        self.spec = joint
        self.q = np.array(joint.initial, float)
        self.v = np.array(joint.velocity, float)
        self.target = self.v.copy() if joint.drive.mode == "velocity" else self.q.copy()
        self.lower, self.upper = np.array(joint.limits).T
        if joint.drive.mode == "velocity":
            self._curve(0, joint.initial, joint.velocity)
        self.queue = deque()
        self.rng = np.random.default_rng(seed)

    def prepare(self, value):
        d = self.spec.drive
        u = np.asarray(vector(value, "action", len(self.q), -1e9, 1e9), float)
        require(
            np.all(np.abs(u) <= d.max_speed)
            if d.mode == "velocity"
            else np.all((u >= self.lower) & (u <= self.upper)),
            "action",
            "Respect the configured joint bounds.",
            "ACTION_LIMIT",
        )
        return u

    def submit(self, tick, u):
        d = self.spec.drive
        if d.noise_std:
            u = u + self.rng.normal(0, d.noise_std, u.shape)
            u = (
                np.clip(u, -d.max_speed, d.max_speed)
                if d.mode == "velocity"
                else np.clip(u, self.lower, self.upper)
            )
        self.queue.append((tick + d._delay, u))

    def _curve(self, tick, q, v):
        """Anchor velocity motion at the command, independent of sampling boundaries."""
        self.origin = (tick, tuple(q), tuple(v))
        a = self.spec.drive.max_acceleration
        self.axes = []
        for x, speed, target, (low, high) in zip(
            q, v, self.target.tolist(), self.spec.limits, strict=True
        ):
            # Only a reversal can encounter a stop and leave it on the same command.
            stop = high if speed > 0 else low
            hit = math.inf
            if speed * target < 0:
                distance = abs(stop - x)
                remaining = speed * speed - 2 * a * distance
                if remaining >= 0:
                    hit = 2 * distance / (abs(speed) + math.sqrt(remaining))
            self.axes.append((x, speed, target, low, high, stop, hit))

    def _velocity(self, end):
        elapsed = (end - self.origin[0]) / CLOCK_HZ
        a = self.spec.drive.max_acceleration
        for i, (x, v, target, low, high, stop, hit) in enumerate(self.axes):
            dt = elapsed
            if dt >= hit:
                x, v, dt = stop, 0.0, dt - hit
            delta = target - v
            ramp = min(dt, abs(delta) / a)
            speed = target if abs(delta) <= a * dt else v + math.copysign(a * dt, delta)
            x += (v + speed) * 0.5 * ramp + speed * (dt - ramp)
            if x >= high:
                x, speed = high, min(0.0, speed)
            elif x <= low:
                x, speed = low, max(0.0, speed)
            self.q[i], self.v[i] = x, speed

    def _position(self, dt):
        d = self.spec.drive
        error = self.target - self.q
        goal = np.sign(error) * np.minimum(
            d.max_speed, np.sqrt(2 * d.max_acceleration * abs(error))
        )
        dv = goal - self.v
        move = np.clip(dv, -d.max_acceleration * dt, d.max_acceleration * dt)
        self.v += move
        self.q += self.v * dt - 0.5 * move * abs(move) / d.max_acceleration
        reached = error * (self.target - self.q) <= 0
        self.q[reached] = self.target[reached]
        self.v[reached] = 0
        self.v[
            ((self.q <= self.lower) & (self.v < 0)) | ((self.q >= self.upper) & (self.v > 0))
        ] = 0
        np.clip(self.q, self.lower, self.upper, out=self.q)

    def advance(self, start, end, step):
        while self.queue and self.queue[0][0] <= end:
            due, target = self.queue.popleft()
            self.move(start, due, step)
            start = due
            self.target = target
            if self.spec.drive.mode == "velocity":
                self._curve(due, self.q.tolist(), self.v.tolist())
        self.move(start, end, step)

    def move(self, start, end, step):
        if self.spec.drive.mode == "velocity":
            if end > start:
                self._velocity(end)
            return
        while start < end:
            last = min(end, (start // step + 1) * step)
            self._position((last - start) / CLOCK_HZ)
            start = last

    def snapshot(self):
        return dict(
            q=self.q.tolist(),
            v=self.v.tolist(),
            target=self.target.tolist(),
            origin=self.origin if self.spec.drive.mode == "velocity" else None,
            queue=[[t, u.tolist()] for t, u in self.queue],
            rng=self.rng.bit_generator.state,
        )

    def restore(self, data):
        self.q[:] = data["q"]
        self.v[:] = data["v"]
        self.target[:] = data["target"]
        if self.spec.drive.mode == "velocity":
            self._curve(*data["origin"])
        self.queue = deque((t, np.array(v)) for t, v in data["queue"])
        self.rng.bit_generator.state = data["rng"]


class Graph:
    """Frames are compiled in stable parent-first order, with dense local and world tables."""

    def __init__(self, observer, world, namespace="default", stream_seed=0):
        observer = self.spec = observer.copy()
        self.world = world
        self.namespace = namespace
        self.tick = 0
        require(
            CLOCK_HZ % world.physics_hz == 0, "physics_hz", "Use a divisor of the sensor clock."
        )
        self.step_ticks = CLOCK_HZ // world.physics_hz
        self.index = {}
        self.motors = {}
        self.nodes = []
        self.seed = seed_for(observer.seed, namespace)
        self.stream_seed = number(stream_seed, "stream_seed", 0, 2**32 - 1, integer=True)
        self.drive_seeds = {}
        pending = dict(observer.frames)
        while pending:
            ready = sorted(k for k, f in pending.items() if not f.parent or f.parent in self.index)
            require(ready, "parent", "Resolve missing parents and cycles.", frames=list(pending))
            for name in ready:
                f = pending.pop(name)
                if f.mount:
                    require(
                        f.mount in world.objects
                        and (f.link == "base" or world.objects[f.mount].mobility == "joint"),
                        "mount",
                        "Attach to an existing body and link.",
                    )
                if f.joint:
                    seed = self.scoped_seed(seed_for(self.seed, name, "drive"))
                    self.drive_seeds[name] = seed
                    self.motors[name] = Motor(f.joint, seed)
                self.index[name] = len(self.nodes)
                self.nodes.append((name, f, self.index.get(f.parent, -1)))
        n = len(self.nodes)
        self.local = np.zeros((n, 4, 4))
        self.local[:, 3, 3] = 1
        self.global_table = self.local.copy()
        self.rate = np.zeros((n, 2, 3))
        self.dynamic = []
        self.mounts = []
        self.rest = []
        for i, (_name, f, _) in enumerate(self.nodes):
            self.local[i, :3, :3] = rotation_ypr(f.yaw_pitch_roll_rad)
            self.local[i, :3, 3] = f.position_m + self.local[i, :3, :3] @ f.pivot_m
            self.rest.append(
                (self.local[i, :3, :3].copy(), np.array(f.position_m), np.array(f.pivot_m))
            )
            if f.joint or f.trajectory:
                self.dynamic.append(i)
            if f.mount:
                self.mounts.append(i)
        self.groups = {}
        self.sensors = {}
        self.outputs = {}
        require(observer.sensors, "sensors", "Add at least one sensor.")

        def stream_name(name, sensor):
            return sensor.group or name if sensor.kind == "camera" else name

        overrides = {}
        for name, raw in observer.sensors.items():
            if raw.seed is not None:
                key = stream_name(name, raw)
                require(
                    overrides.setdefault(key, raw.seed) == raw.seed,
                    "seed",
                    "Use one shared seed per synchronized group or separate the streams.",
                )
        for name, raw in observer.sensors.items():
            key = stream_name(name, raw)
            hz = raw.frequency or dict(
                sound=12000, vibration=2400, camera=world.frame_hz, receptors=world.frame_hz
            ).get(raw.kind, 240)
            seed = overrides[key] if key in overrides else seed_for(self.seed, key, "sensor")
            s = replace(raw, frequency=hz, seed=self.scoped_seed(seed))
            if s.kind == "echo":
                require(
                    raw.frequency is None and not raw.phase_ticks,
                    "echo",
                    "Command echoes are event driven. Omit rate and phase.",
                )
            require(
                s.kind == "echo" or s.frame in self.index,
                "frame",
                "Choose an existing sensor frame.",
            )
            if s.kind == "joint":
                mount = self.spec.frames[s.frame].mount
                require(
                    s.frame in self.motors or (mount and world.objects[mount].mobility == "joint"),
                    "joint",
                    "Choose a driven frame or a physical joint attachment.",
                )
            if s.kind == "camera":
                require(
                    not s.quantization,
                    "quantization",
                    "Use camera resolution and uint8 color codes.",
                )
            if s.kind in CONTACT_CHANNELS:
                require(
                    world.backend == "mujoco",
                    "backend",
                    "Use MuJoCo for contact sensors.",
                    "UNSUPPORTED_SENSOR",
                )
                if s.kind != "sound":
                    require(
                        s.contact_mount in world.objects
                        or (s.contact_mount == "floor" and world.floor_z_m is not None),
                        "contact_mount",
                        "Attach to a contacting body or floor.",
                    )
            if s.kind not in ("sound", "vibration", "echo"):
                require(
                    world.physics_hz % hz == 0 and s.phase_ticks % self.step_ticks == 0,
                    "frequency",
                    "Align sample rate and phase with the physics clock.",
                    "TIMING_ERROR",
                )
            require(
                s.phase_ticks < CLOCK_HZ // hz,
                "phase_ticks",
                "Choose a phase shorter than the sample period.",
            )
            if key in self.groups:
                first = self.sensors[self.groups[key][0]]
                require(
                    s.kind == first.kind == "camera"
                    and s.group
                    and first.group
                    and replace(
                        first,
                        frame=s.frame,
                        focal_px=s.focal_px,
                        vfov_deg=s.vfov_deg,
                        hfov_deg=s.hfov_deg,
                        principal_px=s.principal_px,
                    )
                    == s,
                    "group",
                    "Match size, timing, color and rendering or use separate streams.",
                )
            self.groups.setdefault(key, []).append(name)
            self.sensors[name] = s
            self.outputs.setdefault(key, s)
        self.has_imu = any(s.kind == "imu" for s in self.outputs.values())
        self.schedule = {
            k: (period_ticks(s.frequency), s.phase_ticks)
            for k, s in self.outputs.items()
            if s.kind != "echo"
        }
        self.update(None, local_only=bool(self.mounts))

    def scoped_seed(self, seed):
        return seed_for(seed, "world", self.stream_seed) if self.stream_seed else seed

    def seed_report(self):
        """Resolved seeds for the host only, independent of branch identifiers."""
        return dict(
            observer=self.spec.seed,
            namespace=self.namespace,
            stream_seed=self.stream_seed,
            drives=dict(self.drive_seeds),
            sensors={k: s.seed for k, s in self.outputs.items()},
            device_keys={k: s.device_key for k, s in self.outputs.items()},
        )

    def feedback(self, key, value):
        """Apply encoder or command-copy error once, indexed by local sample time."""
        s = self.outputs[key]
        v = np.asarray(value, float)
        if s.noise_std:
            rng = np.random.default_rng([s.seed, self.tick])
            v = v + rng.normal(0, s.noise_std, v.shape)
        if s.quantization:
            v = np.rint(v / s.quantization) * s.quantization
        return v.astype("f4")

    def bind_actuators(self, definitions, calibration):
        drives = {}
        for k, v in definitions.items():
            require(
                identifier(k) not in self.motors,
                "name",
                "Give body and frame drives distinct names.",
            )
            a = actuator_spec(v, k)
            a.validate(self.world)
            drives[k] = a
            calibration["actions"][k] = {f: x for f, x in asdict(a).items() if f != "body"}
        for k, s in self.outputs.items():
            if s.kind == "echo":
                require(s.frame in calibration["actions"], "echo", "Choose an authorized drive.")
                if s.frame in drives:
                    width = 1 if drives[s.frame].kind == "joint_force" else 3
                    calibration["streams"][k]["shape"] = (width,)
        return drives

    def actions(self):
        return {
            k: dict(
                axes=m.spec.axes,
                axis_names=m.spec.axis_names,
                translations=m.spec.translations,
                mode=m.spec.drive.mode,
                limits=m.spec.limits,
                max_speed=m.spec.drive.max_speed,
                max_acceleration=m.spec.drive.max_acceleration,
                delay=m.spec.drive.delay,
            )
            for k, m in self.motors.items()
        }

    def calibration(self):
        info = {}
        for key, s in self.outputs.items():
            names = self.groups[key]
            entry = dict(
                kind=s.kind,
                hz=None if s.kind == "echo" else s.frequency,
                phase_ticks=s.phase_ticks,
                delay_ticks=s.delay_ticks,
                processing_ticks=s.processing_ticks,
                noise_std=s.noise_std,
                quantization=s.quantization,
            )
            if s.kind == "camera":
                entry.update(
                    views=list(names),
                    size_px=s.resolution,
                    color=s.color,
                    intrinsics=[self.sensors[k].intrinsics for k in names],
                    grouped=bool(s.group),
                    sampling="pixel center",
                )
            if s.kind == "receptors":
                entry.update(s.receptors.calibration())
            entry["shape"] = self.shape(key)
            entry["provenance"] = physical(key, names, s.kind)
            entry["dtype"] = "uint8" if s.kind == "camera" else "float32"
            info[key] = entry
        # Only static local mounting geometry is public. Exclude world poses, prescribed paths and actual motion.
        links = {
            k: dict(
                parent=f.parent,
                position_m=f.position_m if f.parent and not f.trajectory else None,
                yaw_pitch_roll_rad=f.yaw_pitch_roll_rad if f.parent and not f.trajectory else None,
                pivot_m=f.pivot_m,
                controlled=f.joint is not None,
                motion="joint"
                if f.joint
                else "trajectory"
                if f.trajectory
                else "mount"
                if f.mount
                else "fixed",
            )
            for k, f, _ in self.nodes
        }
        for k, item in info.items():
            if item["kind"] == "echo":
                item["command"] = self.outputs[k].frame
                item["frames"] = []
            else:
                item["frames"] = [self.sensors[name].frame for name in self.groups[k]]
        return dict(
            schema=SCHEMAS["observer"],
            observer=self.namespace,
            clock_hz=CLOCK_HZ,
            default_camera=next((k for k, s in self.outputs.items() if s.kind == "camera"), None),
            streams=info,
            actions=self.actions(),
            links=links,
        )

    def shape(self, key):
        s = self.outputs[key]
        if s.kind == "camera":
            return ((len(self.groups[key]),) if s.group else ()) + (
                *reversed(s.resolution),
                3 if s.color == "rgb" else 1,
            )
        if s.kind == "receptors":
            return (len(s.receptors.directions), s.receptors.channels)
        if s.kind == "echo" and s.frame not in self.motors:
            return (1,)
        if s.kind == "joint" and s.frame not in self.motors:
            return (2,)
        if s.kind in ("joint", "echo"):
            return (len(self.motors[s.frame].q) * (2 if s.kind == "joint" else 1),)
        if s.kind == "sound":
            return (2 if s.ear_spacing_m else 1,)
        return (6 if s.kind == "imu" else 1,)

    def advance(self, tick, engine=None, local_only=False):
        for motor in self.motors.values():
            motor.advance(self.tick, tick, self.step_ticks)
        self.tick = tick
        if self.dynamic or self.mounts:
            self.update(engine, local_only=local_only)

    def update(self, engine, local_only=False, baseline=False):
        rates = {}
        for i in self.dynamic:
            name, f, _ = self.nodes[i]
            r, p, pivot = self.rest[i]
            omega = np.zeros(3)
            if f.trajectory:
                pose, vel = f.trajectory.sample(self.tick)
                if baseline and not self.tick:
                    vel = f.trajectory.sample(1)[1]
                p = pose[:3]
                v = vel[:3]
                r = np.eye(3)
                angles = pose[3:]
                axes = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
                speed = vel[3:]
            else:
                m = self.motors[name]
                t = m.spec.translations
                if t:
                    basis = r @ np.asarray(m.spec.axes[:t]).T
                    p = p + basis @ m.q[:t]
                    v = basis @ m.v[:t]
                else:
                    v = np.zeros(3)
                axes = m.spec.axes[t:]
                angles = m.q[t:]
                speed = m.v[t:]
            for axis, q, dq in zip(axes, angles, speed, strict=True):
                if self.has_imu and dq:
                    omega += r @ axis * dq
                if q:
                    r = r @ turn(axis, q)
            arm = r @ pivot
            self.local[i, :3, :3] = r
            self.local[i, :3, 3] = p + arm
            if self.has_imu:
                rates[i] = (v + np.cross(omega, arm), omega)
        if local_only:
            return
        for i, (_name, f, parent) in enumerate(self.nodes):
            local = self.local[i]
            if f.mount:
                b = engine.state(f.mount, link=f.link)
                rot = matrix(b.orientation)
                self.global_table[i, :3, :3] = rot @ local[:3, :3]
                self.global_table[i, :3, 3] = b.position + rot @ local[:3, 3]
                v, w = np.asarray(b.velocity), np.asarray(b.angular)
            elif parent >= 0:
                self.global_table[i] = self.global_table[parent] @ local
                rot = self.global_table[parent, :3, :3]
                v, w = self.rate[parent]
            else:
                self.global_table[i] = local
                if self.has_imu and i in rates:
                    self.rate[i] = rates[i]
                continue
            if self.has_imu:
                self.rate[i, 0] = v + np.cross(w, rot @ local[:3, 3])
                self.rate[i, 1] = w
                if i in rates:
                    self.rate[i, 0] += rot @ rates[i][0]
                    self.rate[i, 1] += rot @ rates[i][1]

    def pose(self, name):
        a = self.global_table[self.index[name]]
        return Pose(a[:3, 3].copy(), a[:3, :3].copy())

    def snapshot(self):
        return dict(tick=self.tick, motors={k: v.snapshot() for k, v in self.motors.items()})

    def restore(self, data, engine=None):
        self.tick = data["tick"]
        for name, state in data["motors"].items():
            self.motors[name].restore(state)
        self.update(engine)
