"""Modality-specific definitions sharing common timing, seed and precision rules."""

import math
from dataclasses import dataclass

from ..core.clock import CLOCK_HZ, duration_text, duration_ticks
from ..core.identity import identifier, seed_for
from ..errors import require
from ..specs import normalize_fields, number, numeric_tree, vector
from .arrays import ReceptorArray

CONTACT_CHANNELS = frozenset(("sound", "vibration", "touch"))


@dataclass(frozen=True)
class Sensor:
    """Sensor dispatch requires kind and frame. Each kind accepts its own fields from schema scene.

    Rates divide 48,000 Hz. Transmission delay accepts ms, s or ticks. Phase and processing
    use integer ticks. A missing frequency is resolved when the observer is compiled.
    """

    kind: str
    frame: str
    frequency: int | None = None
    delay: str = "0ms"
    processing_ticks: int = 0
    noise_std: float = 0.0
    phase_ticks: int = 0
    quantization: float = 0.0
    seed: int | None = None

    def __new__(cls, kind=None, *args, **kwargs):
        if cls is Sensor and kind is not None:
            cls = _SENSORS.get(kind, Sensor)
            unknown = set(kwargs) - cls.__dataclass_fields__.keys()
            require(
                not unknown,
                "sensor",
                "Use fields for the selected sensor kind.",
                "UNKNOWN_FIELD",
                fields=sorted(unknown),
            )
        return object.__new__(cls)

    def __post_init__(self):
        normalize_fields(self)
        require(
            self.kind
            in {"camera", "receptors", "imu", "joint", "sound", "touch", "vibration", "echo"},
            "sensor",
            "Select a supported sensor.",
        )
        identifier(self.frame)
        if self.seed is not None:
            number(self.seed, "seed", 0, 2**32 - 1, integer=True)
        span = duration_ticks(self.delay, "delay")
        object.__setattr__(self, "delay", duration_text(span))
        object.__setattr__(self, "delay_ticks", span)
        for k in ("phase_ticks", "processing_ticks", "delay_ticks"):
            number(getattr(self, k), k, 0, 10**8, integer=True)
        number(self.noise_std, "noise_std", 0, 1e6)
        number(self.quantization, "quantization", 0, 1e6)
        if self.frequency is not None:
            number(self.frequency, "frequency", 1, CLOCK_HZ, integer=True)
            require(CLOCK_HZ % self.frequency == 0, "frequency", "Use a divisor of 48000.")

    @property
    def device_key(self):
        """Mix adjacent user seeds before addressing consecutive device lanes."""
        return seed_for(self.seed, self.kind, "device")


@dataclass(frozen=True)
class CameraSensor(Sensor):
    group: str | None = None
    resolution: tuple = (160, 120)
    vfov_deg: float | None = None
    hfov_deg: float | None = None
    focal_px: tuple | None = None
    principal_px: tuple | None = None
    color: str = "rgb"
    render: object = None

    def __post_init__(self):
        super().__post_init__()
        if self.group is not None:
            identifier(self.group)
        require(self.color in ("rgb", "mono"), "color", "Select mono or rgb.")
        w, h = vector(self.resolution, "resolution", 2, 32, 4096, True)
        object.__setattr__(self, "resolution", (w, h))
        if self.vfov_deg is not None:
            number(self.vfov_deg, "vfov_deg", 1, 175)
        if self.hfov_deg is not None:
            number(self.hfov_deg, "hfov_deg", 1, 175)
        require(
            self.focal_px is None or (self.hfov_deg is None and self.vfov_deg is None),
            "focal_px",
            "Choose focal lengths or fields of view.",
        )
        if self.focal_px is not None:
            object.__setattr__(self, "focal_px", vector(self.focal_px, "focal_px", 2, 1e-3, 1e7))
        if self.principal_px is not None:
            object.__setattr__(
                self, "principal_px", vector(self.principal_px, "principal_px", 2, -1e6, 1e6)
            )
        if isinstance(self.render, dict):
            object.__setattr__(self, "render", numeric_tree(self.render, "render"))

    @property
    def intrinsics(self):
        w, h = self.resolution
        fy = h * 0.5 / math.tan(math.radians(self.vfov_deg or 68) * 0.5)
        fx = w * 0.5 / math.tan(math.radians(self.hfov_deg) * 0.5) if self.hfov_deg else fy
        return (*(self.focal_px or (fx, fy)), *(self.principal_px or (w * 0.5, h * 0.5)))


@dataclass(frozen=True)
class ArraySensor(Sensor):
    receptors: object = None
    render: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.receptors, dict):
            object.__setattr__(self, "receptors", ReceptorArray(**self.receptors))
        require(
            isinstance(self.receptors, ReceptorArray), "receptors", "Provide a receptor layout."
        )
        require(
            self.render is None
            or (self.receptors.method == "environment" and self.render in ("realtime", "flat3d")),
            "render",
            "Use flat3d or realtime with an environment array.",
        )


@dataclass(frozen=True)
class Microphone(Sensor):
    ear_spacing_m: float = 0.0
    audio_range_m: float = 100.0
    audio_limit: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        number(self.ear_spacing_m, "ear_spacing_m", 0, 1e6)
        number(self.audio_range_m, "audio_range_m", 1e-9, 1e8)
        number(self.audio_limit, "audio_limit", 1e-9, 1e8)


@dataclass(frozen=True)
class Touch(Sensor):
    contact_mount: str | None = None
    pressure_area_m2: float = 0.01
    response_s: float = 0.003
    pressure_limit_pa: float = 5e4

    def __post_init__(self):
        super().__post_init__()
        for key in ("pressure_area_m2", "response_s", "pressure_limit_pa"):
            number(getattr(self, key), key, 1e-9, 1e8)


@dataclass(frozen=True)
class Vibration(Sensor):
    contact_mount: str | None = None
    vibration_limit: float = 50.0

    def __post_init__(self):
        super().__post_init__()
        number(self.vibration_limit, "vibration_limit", 1e-9, 1e8)


def signal_bounds(sensor):
    if sensor.kind == "sound":
        return -sensor.audio_limit, sensor.audio_limit
    if sensor.kind == "vibration":
        return -sensor.vibration_limit, sensor.vibration_limit
    return 0, sensor.pressure_limit_pa


_SENSORS = {
    "camera": CameraSensor,
    "receptors": ArraySensor,
    "sound": Microphone,
    "touch": Touch,
    "vibration": Vibration,
}
