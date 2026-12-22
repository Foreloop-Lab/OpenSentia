"""Declarative, named observer frames. No world state is stored in a definition."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Self, TypedDict, Unpack

import numpy as np

from ..compilation import describe
from ..core.clock import duration_text, duration_ticks
from ..core.identity import identifier
from ..errors import require
from ..execution import Devices, Render
from ..geometry.parts import ZERO
from ..plugins.flow import Flow, Pipeline
from ..specs import normalize_fields, number, vector
from ..storage import canonical, decode
from .arrays import ReceptorArray
from .modalities import Sensor
from .trajectory import Trajectory

AXES = {
    "x": (1, 0, 0),
    "y": (0, 1, 0),
    "z": (0, 0, 1),
    "yaw": (0, 0, 1),
    "pitch": (1, 0, 0),
    "roll": (0, 1, 0),
}


@dataclass(frozen=True)
class Drive:
    """Rate controller with per-second velocity and acceleration limits and an exact time delay."""

    mode: str = "velocity"
    max_speed: float = 8.0
    max_acceleration: float = 50.0
    delay: str = "0ms"
    noise_std: float = 0.0

    def __post_init__(self):
        normalize_fields(self)
        require(self.mode in ("position", "velocity"), "mode", "Use position or velocity.")
        number(self.max_speed, "max_speed", 1e-8, 1e6)
        number(self.max_acceleration, "max_acceleration", 1e-8, 1e9)
        span = number(duration_ticks(self.delay, "delay"), "delay", 0, 10**8, integer=True)
        object.__setattr__(self, "delay", duration_text(span))
        object.__setattr__(self, "_delay", span)
        number(self.noise_std, "noise_std", 0, 1e5)


@dataclass(frozen=True)
class Joint:
    """Coordinates use metres for translations and radians for rotations, in declared axis order."""

    axes: tuple
    translations: int = 0
    limits: tuple = ()
    drive: Drive = field(default_factory=Drive)
    initial: tuple = ()
    velocity: tuple = ()

    def __post_init__(self):
        normalize_fields(self)
        number(self.translations, "translations", 0, 3, integer=True)
        n = len(self.axes)
        require(
            1 <= n <= 6 and 0 <= self.translations <= min(n, 3) and n - self.translations <= 3,
            "axes",
            "Use up to three translations followed by up to three rotations.",
        )
        axes = []
        for axis in self.axes:
            a = np.asarray(
                vector(AXES.get(axis, ()) if isinstance(axis, str) else axis, "axis"), float
            )
            length = np.linalg.norm(a)
            require(length > 1e-10, "axis", "Provide a nonzero local axis.")
            # Keep unit vectors stable across serialized definitions and forks.
            if abs(length - 1.0) > 4 * np.finfo(float).eps:
                a = a / length
            axes.append(tuple(a.tolist()))
        object.__setattr__(self, "axes", tuple(axes))
        if isinstance(self.drive, dict):
            require(
                self.drive.keys() <= Drive.__dataclass_fields__.keys(),
                "drive",
                "Use the supported drive fields including delay.",
            )
            object.__setattr__(self, "drive", Drive(**self.drive))
        require(isinstance(self.drive, Drive), "drive", "Provide a Drive.")
        limits = (
            tuple(vector(pair, "limits", 2, -1e9, 1e9) for pair in self.limits)
            or ((-1e9, 1e9),) * n
        )
        q = vector(self.initial or (0,) * n, "initial", n, -1e9, 1e9)
        v = vector(
            self.velocity or (0,) * n, "velocity", n, -self.drive.max_speed, self.drive.max_speed
        )
        require(
            len(limits) == n
            and all(a <= x <= b and a < b for (a, b), x in zip(limits, q, strict=True)),
            "limits",
            "Provide one ordered interval per axis containing its initial value.",
        )
        for k, t in (("limits", limits), ("initial", q), ("velocity", v)):
            object.__setattr__(self, k, t)

    @property
    def axis_names(self) -> tuple[str, ...]:
        """Return ordered names for canonical local axes, or an empty tuple for a custom basis."""
        result = []
        for i, axis in enumerate(self.axes):
            choices = ("x", "y", "z") if i < self.translations else ("yaw", "pitch", "roll")
            name = next((n for n in choices if AXES[n] == axis), None)
            if name is None or name in result:
                return ()
            result.append(name)
        return tuple(result)

    @classmethod
    def rotation(cls, axes=("yaw", "pitch", "roll"), **kwargs):
        """Build a rotation joint on ordered local axes. Angles are radians and rates are rad/s."""
        return cls(axes, **kwargs)

    @classmethod
    def translation(cls, axes=("x", "y", "z"), **kwargs):
        """Build a translation joint on ordered local axes. Positions are metres and rates are m/s."""
        return cls(axes, len(axes), **kwargs)

    @classmethod
    def free(cls, **kwargs):
        """Build six coordinates in x, y, z (m), yaw, pitch, roll (rad) order with Joint options."""
        return cls(("x", "y", "z", "yaw", "pitch", "roll"), 3, **kwargs)


@dataclass(frozen=True)
class Frame:
    """Parent-relative placement with an optional joint or prescribed trajectory."""

    parent: str | None = None
    position_m: tuple = ZERO
    yaw_pitch_roll_rad: tuple = ZERO
    pivot_m: tuple = ZERO
    joint: Joint | None = None
    trajectory: Trajectory | None = None
    mount: str | None = None
    link: str = "base"

    def __post_init__(self):
        normalize_fields(self)
        for key in ("position_m", "yaw_pitch_roll_rad", "pivot_m"):
            object.__setattr__(self, key, vector(getattr(self, key), key))
        for key, kind in (("joint", Joint), ("trajectory", Trajectory)):
            obj = getattr(self, key)
            if isinstance(obj, dict):
                object.__setattr__(self, key, kind(**obj))
            else:
                require(
                    obj is None or isinstance(obj, kind),
                    key,
                    "Select the declared controller type.",
                )
        require(
            not (self.parent and self.mount)
            and self.link in ("base", "moving")
            and not (self.trajectory and self.joint),
            "frame",
            "Use a single parent or physical attachment and at most one controller.",
        )
        if self.parent is not None:
            identifier(self.parent)
        if self.mount is not None:
            require(
                isinstance(self.mount, str) and bool(self.mount),
                "mount",
                "Choose a physical attachment.",
            )


class PoseOptions(TypedDict, total=False):
    parent: str | None
    yaw_pitch_roll_rad: tuple[float, float, float]
    pivot_m: tuple[float, float, float]
    joint: Joint | None
    trajectory: Trajectory | None
    mount: str | None
    link: str


class Placement(PoseOptions, total=False):
    position_m: tuple[float, float, float]


class SignalOptions(TypedDict, total=False):
    processing_ticks: int
    noise_std: float
    quantization: float
    phase_ticks: int


class RateOptions(SignalOptions, total=False):
    frequency: int | None
    delay: str


class TimingOptions(RateOptions, total=False):
    seed: int


class Mounted(Placement, TimingOptions, total=False):
    frame: str


class Optics(TypedDict, total=False):
    vfov_deg: float
    hfov_deg: float
    focal_px: tuple[float, float]
    principal_px: tuple[float, float]
    color: str
    render: str | dict


class CameraOptions(Mounted, Optics, total=False):
    resolution: tuple[int, int]
    group: str


class StereoPreset(PoseOptions, SignalOptions, Optics):
    pass


class MonoPreset(StereoPreset, total=False):
    group: str


class CompoundPreset(PoseOptions, RateOptions, total=False):
    render: str


class StereoOptions(MonoPreset, total=False):
    position_m: tuple[float, float, float]
    seed: int
    eye_joint: Joint | None


class AudioOptions(Mounted, total=False):
    ear_spacing_m: float
    audio_range_m: float
    audio_limit: float


class TouchOptions(Mounted, total=False):
    pressure_area_m2: float
    response_s: float
    pressure_limit_pa: float


class VibrationOptions(Mounted, total=False):
    vibration_limit: float


class ArrayOptions(Mounted, total=False):
    render: str


class NodeOptions(TypedDict, total=False):
    name: str
    names: dict
    joint: bool
    processing_ticks: int
    delay_ticks: int
    device: str
    origin_radius_m: float


class CompileOptions(TypedDict, total=False):
    render: str | dict | Render
    device: str
    output: str
    actuators: dict
    devices: Devices
    deterministic: bool
    name: str
    stream_seed: int


class Observer:
    """A reusable builder. Sessions compile independent copies of the definition."""

    def __init__(
        self, *, seed: int = 0, frames: dict | None = None, sensors: dict | None = None
    ) -> None:
        """Build a reusable observer from named frames and sensors. Seed controls derived noise streams."""
        self.seed = number(seed, "seed", 0, 2**63 - 1, integer=True)
        self.frames = {}
        self.sensors = {}
        self._flow = None
        for k, v in (frames or {}).items():
            self.add_frame(k, **(asdict(v) if isinstance(v, Frame) else v))
        for k, v in (sensors or {}).items():
            self.add_sensor(k, **(asdict(v) if isinstance(v, Sensor) else v))

    def to_dict(self) -> dict:
        """Encode the ordered rig and optional flow without runtime history."""
        return decode(
            canonical(
                dict(
                    seed=self.seed,
                    frames={k: asdict(v) for k, v in self.frames.items()},
                    sensors={k: asdict(v) for k, v in self.sensors.items()},
                    order=list(self.sensors),
                    **(dict(flow=self._flow.to_dict()) if self._flow else {}),
                )
            )
        )

    @classmethod
    def parse(cls, config: dict, *, plugins=()) -> Self:
        """Parse a preset or explicit frame graph. Only supplied plugins are trusted."""
        cfg = dict(config)
        flow = cfg.pop("flow", None)
        if (order := cfg.pop("order", None)) is not None:
            require(
                isinstance(order, (tuple, list))
                and all(isinstance(k, str) for k in order)
                and isinstance(cfg.get("sensors"), dict)
                and set(order) == set(cfg["sensors"])
                and len(order) == len(set(order)),
                "order",
                "Specify each sensor once.",
            )
            cfg["sensors"] = {k: cfg["sensors"][k] for k in order}
        preset = cfg.pop("preset", None)
        require(
            preset in (None, "mono", "stereo", "head_eyes", "compound"),
            "preset",
            "Choose an observer preset.",
        )
        obs = cls(**cfg) if preset is None else getattr(cls, preset)(**cfg)
        if flow is not None:
            obs._flow = Flow.parse(flow, plugins)
        return obs

    def pipeline(self, target="rgb", *, policy=None) -> Pipeline:
        """Begin a graph at a named source. Export permitted outputs explicitly."""
        return Pipeline(self, target, policy)

    def use(self, plugin, target="rgb", *, policy=None, **options: Unpack[NodeOptions]) -> Self:
        """Attach one plugin to a stream and export its result."""
        return self.pipeline(target, policy=policy).use(plugin, **options).export()

    def export(self, *names) -> Self:
        """Restrict delivery to the named graph outputs."""
        require(self._flow is not None, "flow", "Add a plugin before selecting exports.")
        self._flow.export(*names)
        return self

    def copy(self) -> Self:
        """Make an independent editable definition."""
        return deepcopy(self)

    def add_frame(self, name: str, **kwargs: Unpack[Placement]) -> Self:
        """Add a local transform in metres and radians. Choose one parent or body mount and at most one controller."""
        require(identifier(name) not in self.frames, "name", "Use a unique frame name.")
        self.frames[name] = Frame(**kwargs)
        return self

    def add_sensor(self, name: str, kind: str, frame: str | None = None, **kwargs: object) -> Self:
        """Attach a sensor to an existing frame or define a new placement inline."""
        require(identifier(name) not in self.sensors, "name", "Use a unique sensor name.")
        placement = {k: kwargs.pop(k) for k in list(kwargs) if k in Frame.__annotations__}
        if frame is None:
            if name not in self.frames:
                self.add_frame(name, **placement)
            else:
                require(not placement, "frame", "Configure the existing frame separately.")
            frame = name
        else:
            require(not placement, "frame", "Use an existing frame or supply a new placement.")
        self.sensors[name] = Sensor(kind, frame, **kwargs)
        return self

    def configure(self, name: str | None = None, **changes: object) -> Self:
        """Replace placement or sensor parameters on a named node."""
        from dataclasses import replace

        if name is None:
            groups = {getattr(s, "group", None) or k for k, s in self.sensors.items()}
            require(len(groups) == 1, "sensor", "Select a sensor or camera group by name.")
            name = groups.pop()
        group = [k for k, s in self.sensors.items() if getattr(s, "group", None) == name]
        if group:
            require(
                not Frame.__annotations__.keys() & changes.keys(),
                "frame",
                "Edit each camera mount separately.",
            )
            require(
                set(changes)
                <= self.sensors[group[0]].__dataclass_fields__.keys() - {"kind", "frame"},
                "sensor",
                "Use camera parameters for a camera group.",
            )
            self.sensors.update({k: replace(self.sensors[k], **changes) for k in group})
            return self
        pose = {k: changes.pop(k) for k in list(changes) if k in Frame.__annotations__}
        if pose:
            require(name in self.frames, "frame", "Choose an existing frame.")
            self.frames[name] = replace(self.frames[name], **pose)
        if changes:
            require(name in self.sensors, "sensor", "Choose an existing sensor.")
            require(
                set(changes) <= self.sensors[name].__dataclass_fields__.keys() - {"kind"},
                "sensor",
                "Configure existing modality fields only.",
            )
            self.sensors[name] = replace(self.sensors[name], **changes)
        return self

    def add_camera(self, name: str, **kw: Unpack[CameraOptions]) -> Self:
        """Add a pinhole view. Size is width, height in pixels. Choose focal lengths or fields of view in degrees."""
        return self.add_sensor(name, "camera", **kw)

    def add_imu(self, name: str, **kw: Unpack[Mounted]) -> Self:
        """Sample local acceleration and angular velocity in SI units."""
        return self.add_sensor(name, "imu", **kw)

    def add_microphone(self, name: str, **kw: Unpack[AudioOptions]) -> Self:
        """Add contact sound samples. Ear spacing is in metres."""
        return self.add_sensor(name, "sound", **kw)

    def add_touch(self, name: str, body: str, **kw: Unpack[TouchOptions]) -> Self:
        """Measure pressure in Pa at a body contact mount."""
        return self.add_sensor(name, "touch", contact_mount=body, **kw)

    def add_vibration(self, name: str, body: str, **kw: Unpack[VibrationOptions]) -> Self:
        """Sense contact vibration on the selected body."""
        return self.add_sensor(name, "vibration", contact_mount=body, **kw)

    def add_joint_sensor(self, name: str, frame: str, **kw: Unpack[TimingOptions]) -> Self:
        """Sample joint coordinates and rates on a controlled frame."""
        return self.add_sensor(name, "joint", frame, **kw)

    def add_echo(self, name: str, frame: str, **kw: Unpack[TimingOptions]) -> Self:
        """Deliver accepted command copies from the named joint or actuator."""
        return self.add_sensor(name, "echo", frame, **kw)

    def add_receptors(self, name: str, receptors, **kw: Unpack[ArrayOptions]) -> Self:
        """Attach a calibrated array of directed samples to a frame."""
        return self.add_sensor(name, "receptors", receptors=receptors, **kw)

    @classmethod
    def mono(
        cls,
        *,
        name: str = "rgb",
        position_m: tuple[float, float, float] = (0, 0, 1.1),
        seed: int = 0,
        resolution: tuple[int, int] = (160, 120),
        frequency: int | None = None,
        delay: str = "0ms",
        **kw: Unpack[MonoPreset],
    ) -> Self:
        """Place one view at 1.1 m by default. No synthetic stereo axis is added."""
        return cls(seed=seed).add_camera(
            name,
            position_m=position_m,
            resolution=resolution,
            frequency=frequency,
            delay=delay,
            **kw,
        )

    @classmethod
    def stereo(
        cls,
        *,
        baseline: float = 0.064,
        position_m: tuple[float, float, float] = (0, 0, 1.1),
        seed: int = 0,
        group="rgb",
        eye_joint: Joint | None = None,
        resolution: tuple[int, int] = (160, 120),
        frequency: int | None = None,
        delay: str = "0ms",
        **kw: Unpack[StereoPreset],
    ) -> Self:
        """Place left then right eyes along local X about the head. Default baseline is 0.064 m."""
        baseline = number(baseline, "baseline", 1e-8, 1e3)
        base = {k: kw.pop(k) for k in list(kw) if k in Frame.__annotations__}
        obs = cls(seed=seed).add_frame("head", position_m=position_m, **base)
        for name, x in (("left_eye", -baseline / 2), ("right_eye", baseline / 2)):
            obs.add_camera(
                name,
                parent="head",
                position_m=(x, 0, 0),
                group=group,
                joint=eye_joint,
                resolution=resolution,
                frequency=frequency,
                delay=delay,
                **kw,
            )
        return obs

    @classmethod
    def head_eyes(
        cls,
        *,
        eye_motion: bool = True,
        head_motion: bool = True,
        baseline: float = 0.064,
        resolution: tuple[int, int] = (160, 120),
        frequency: int | None = None,
        delay: str = "0ms",
        **kw: Unpack[StereoOptions],
    ) -> Self:
        """Build a stereo rig with independently controllable head and eyes by default."""
        kw.setdefault("joint", Joint.rotation() if head_motion else None)
        kw.setdefault("eye_joint", Joint.rotation(("yaw", "pitch")) if eye_motion else None)
        return cls.stereo(
            resolution=resolution, frequency=frequency, delay=delay, baseline=baseline, **kw
        )

    @classmethod
    def compound(
        cls,
        *,
        receptors=4096,
        coverage_deg=180,
        name="compound",
        position_m: tuple[float, float, float] = (0, 0, 1.1),
        seed: int = 0,
        **kw: Unpack[CompoundPreset],
    ) -> Self:
        """Sample a receptor array or a dome with the requested count and angular coverage in degrees."""
        if isinstance(receptors, (int, np.integer)):
            receptors = number(receptors, "receptors", 1, 10**6, integer=True)
            receptors = ReceptorArray.dome(receptors, coverage_deg)
        return cls(seed=seed).add_receptors(name, receptors, position_m=position_m, **kw)

    def describe(self, world, **options: Unpack[CompileOptions]) -> dict:
        """Compile inputs without constructing or advancing a physical simulation."""

        return describe(self, world, **options)
