"""Resolve and report device choices once, before an environment starts."""

import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from importlib.util import find_spec

from .devices import cuda, describe
from .errors import SentiaError, require
from .specs import numeric_tree


@dataclass(frozen=True, slots=True)
class Devices:
    """Per-stage device policy. Optical processing follows rendering unless explicitly set."""

    physics: str = "auto"
    rendering: str = "auto"
    sensors: str = "auto"

    def __post_init__(self):
        for name in ("physics", "rendering", "sensors"):
            require(getattr(self, name) in ("cpu", "gpu", "auto"), name, "Choose cpu, gpu or auto.")


@dataclass(slots=True)
class Render:
    """Editable visual settings. Keep backend-specific controls in options."""

    profile: str = "flat3d"
    shadows: bool | str | None = None
    samples: int | None = None
    options: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, value):
        """Accept an existing Render by reference or build one from a profile name or copied mapping."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        require(isinstance(value, dict), "render", "Supply a profile or mapping.")
        settings = deepcopy(value)
        return cls(
            settings.pop("profile", "flat3d"),
            settings.pop("shadows", None),
            settings.pop("samples", None),
            settings,
        )

    def to_dict(self) -> dict:
        """Expand common controls before device and backend validation."""
        require(
            isinstance(self.options, dict)
            and not {"profile", "shadows", "samples"} & self.options.keys(),
            "render",
            "Set profile, shadows and samples directly.",
        )
        data = dict(deepcopy(self.options), profile=self.profile)
        if self.shadows is not None:
            data["shadows"] = (
                {"realtime": "soft", "pathtraced": "physical"}.get(self.profile, "hard")
                if self.shadows is True
                else "off"
                if self.shadows is False
                else self.shadows
            )
        if self.samples is not None:
            sampling = data.setdefault("sampling", {})
            require(
                isinstance(sampling, dict) and "spp" not in sampling,
                "render.samples",
                "Specify the sample count only once.",
                "RENDER_CONFLICT",
            )
            sampling["spp"] = self.samples
        return numeric_tree(data, "render")


def policy(device, devices):
    require(
        devices is None or isinstance(devices, Devices) and device == "auto",
        "devices",
        "Select one device or pass a Devices policy.",
        "DEVICE_CONFLICT",
    )
    if devices is None:
        return dict(device=device)
    return dict(
        physics_device=devices.physics,
        render_device=devices.rendering,
        sensor_device=devices.sensors,
    )


def select(
    world,
    visual,
    render,
    device,
    physics_device,
    render_device,
    sensor_device,
    output,
    deterministic,
):
    require(device in ("auto", "cpu", "gpu"), "device", "Choose a default execution device.")
    for v in (device, physics_device, render_device, sensor_device):
        require(v is None or v in ("auto", "gpu", "cpu"), "device", "Use auto, gpu or cpu.")
    require(output in ("auto", "numpy", "device", "dlpack"), "output", "Select a supported output.")
    require(type(deterministic) is bool, "deterministic", "Use a boolean.")
    options = deepcopy(render) if isinstance(render, dict) else {"profile": render or "flat3d"}
    require(visual or render is None, "render", "Enable the RGB channel.")
    profile = options.get("profile")
    path = profile == "pathtraced"
    physics = physics_device or device
    if physics == "auto" and world.backend == "reference":
        physics = "cpu"
    forced = options.get("backend")
    explicit = options.get("device") or {"cpu": "cpu", "wgpu": "gpu"}.get(forced)
    require(
        explicit in (None, "cpu", "gpu")
        and (forced not in ("cpu", "wgpu") or explicit == ("cpu" if forced == "cpu" else "gpu")),
        "render",
        "Match the backend and render device.",
        "RENDER_CONFLICT",
    )
    rd = render_device or device
    require(
        not explicit or rd == "auto" or rd == explicit,
        "render",
        "Match the render and environment devices.",
        "RENDER_CONFLICT",
    )
    rd = explicit or rd
    if forced:
        require(
            forced in ("wgpu", "cpu", "mitsuba") and (forced == "mitsuba") == path,
            "backend",
            "Select wgpu, cpu or mitsuba.",
            "UNSUPPORTED_RENDER",
        )
    reasons = []
    gpu = None
    if rd != "cpu" or physics != "cpu" or output in ("device", "dlpack") or sensor_device == "gpu":
        try:
            gpu = describe()
        except SentiaError as e:
            if "gpu" in (rd, physics, sensor_device) or output in ("device", "dlpack"):
                raise
            reasons.append(e.details["code"])
    if rd == "auto":
        rd = "gpu" if gpu else "cpu"
    if physics != "cpu":
        try:
            require(
                world.backend == "mujoco" and gpu and find_spec("mujoco_warp") is not None,
                "physics",
                "Use the batch extra, a MuJoCo world and a matching GPU.",
                "GPU_PHYSICS_UNAVAILABLE",
            )
            cuda()
            physics = "gpu"
        except SentiaError as e:
            if physics == "gpu":
                raise
            physics = "cpu"
            reasons.append(e.details["code"])
    sd = sensor_device or rd
    if sd == "auto":
        sd = rd
    if visual:
        require(
            profile != "realtime" or rd == "gpu",
            "profile",
            "Use wgpu for realtime or choose a CPU-capable profile.",
            "UNSUPPORTED_RENDER",
        )
        require(
            rd == sd,
            "sensor_device",
            "Use the rendering device for optical processing.",
            "DEVICE_CONFLICT",
        )
        options["device"] = rd
        options["backend"] = "mitsuba" if path else "wgpu" if rd == "gpu" else "cpu"
        if path and rd == "gpu":
            try:
                from .rendering.config import resolve

                resolve(options)
            except SentiaError as e:
                if (
                    explicit
                    or (render_device or device) == "gpu"
                    or sensor_device == "gpu"
                    or e.details["code"] not in ("RENDER_CONTEXT", "BACKEND_MISSING")
                ):
                    raise
                reasons.append(e.details["code"])
                rd = sd = options["device"] = "cpu"
    else:
        options = None
    if output == "auto":
        output = "device" if sd == "gpu" and not path else "numpy"
    require(
        output == "numpy" or (sd == "gpu" and not path),
        "output",
        "Device output requires the GPU sensor path. Transport returns host radiance.",
        "DEVICE_CONFLICT",
    )
    if output == "dlpack":
        cuda()
    if reasons:
        warnings.warn(
            "Automatic device selection: " + ", ".join(reasons), RuntimeWarning, stacklevel=3
        )
    return options, dict(
        physics=physics,
        render=rd if options else None,
        sensors=sd,
        output=output,
        deterministic=deterministic,
        adapter=gpu,
        reasons=reasons,
    )


def build(world, execution, count=1):
    engine = world.build()
    if execution["physics"] == "gpu":
        from .worlds.accelerated import WarpEngine

        engine = WarpEngine(engine, count, execution["deterministic"])
    return engine
