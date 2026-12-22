"""Strict render recipe expansion. No detection-based device substitutions."""

from copy import deepcopy
from dataclasses import asdict, dataclass

from ..errors import require
from ..specs import number
from ..version import IMPLEMENTATIONS, SCHEMAS, check_version

SCHEMA = SCHEMAS["render"]
PROFILES = {
    "mono2d": dict(
        dimension=2, projection="canvas", backend="canvas", integrator="layers", color="silhouette"
    ),
    "color2d": dict(dimension=2, projection="canvas", backend="canvas", integrator="layers"),
    "flat3d": dict(),
    "pbr": dict(integrator="pbr", lights=True, shadows="hard"),
    "realtime": dict(backend="wgpu", device="gpu", integrator="pbr", lights=True, shadows="soft"),
    "pathtraced": dict(
        backend="mitsuba", device="cpu", integrator="path", lights=True, shadows="physical"
    ),
    "lit3d": dict(integrator="diffuse", lights=True, shadows="hard"),
}
DEFAULTS = dict(
    dimension=3,
    projection="perspective",
    backend="cpu",
    device="cpu",
    integrator="flat",
    color="albedo",
    lights=False,
    shadows="off",
    seed=0,
    materials={},
    sampling=dict(spp=1),
    postprocess=dict(exposure_ev=0),
)


def capabilities():
    from importlib.metadata import PackageNotFoundError, version

    from ..devices import device_info

    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return dict(
        schema=SCHEMA,
        profiles=deepcopy(PROFILES),
        defaults=deepcopy(DEFAULTS),
        backends={
            "cpu": dict(available=True, device="cpu", integrators=["flat", "diffuse", "pbr"]),
            "canvas": dict(available=True, devices=["cpu", "gpu"], integrators=["layers"]),
            "mitsuba": dict(
                available=bool(installed("mitsuba") and installed("drjit")),
                required_extra="raytracing",
                device="cpu",
                version=installed("mitsuba"),
                integrators=["path"],
                limits=["scalar RGB", "physical shadowing", "no baked occlusion"],
            ),
            "wgpu": dict(
                **device_info(),
                device="gpu",
                integrators=["flat", "diffuse", "pbr"],
                limits=["one directional shadow map", "no rectangular lights"],
            ),
        },
        extensions=dict(
            transport_devices=["cpu", "gpu"],
            gpu="CUDA RGB and optional OptiX. Probe requested variants at compile.",
            visuals="glTF, GLB and Wavefront OBJ with local materials",
        ),
        default="hardware GPU first",
        camera="CPU and wgpu. Calibrated perspective and single-eye orthographic projection.",
        observer_side_px=dict(minimum=32, maximum=4096, per_eye=True),
    )


def validate_slots(config, names):
    unknown = sorted((set(config["materials"])) - set(names) - {"*"})
    require(
        not unknown,
        "render.materials",
        "Bind a material to an existing object or '*'.",
        "UNKNOWN_OBJECT",
        slots=unknown,
    )


def _merge(base, override, path, sources):
    require(isinstance(override, dict), path, "Use a mapping of rendering parameters.")
    for key, value in override.items():
        name = f"{path}.{key}"
        require(key in base, name, "Use a supported render parameter.", "UNKNOWN_FIELD")
        if isinstance(base[key], dict):
            _merge(base[key], value, name, sources)
        else:
            base[key] = deepcopy(value)
            sources[name] = "override"


@dataclass(frozen=True)
class RasterOptions:
    environment: bool = True
    environment_reflection: bool = True
    extent_m: float = 3.0
    shadow_resolution: int = 1024
    fog_per_m: float = 0.0
    screen_occlusion: float = 0.0


@dataclass(frozen=True)
class TransportOptions:
    bounces: int = 5
    tile_px: int = 0
    denoise: bool = False


def resolve(value):
    if isinstance(value, str):
        value = {"profile": value}
    require(isinstance(value, dict), "render", "Supply a render profile or mapping.")
    check_version(value.get("schema", SCHEMA), SCHEMA, "render.schema")
    name = value.get("profile")
    require(
        isinstance(name, str) and name in PROFILES,
        "render.profile",
        "Choose an available render profile.",
        "UNSUPPORTED_RENDER",
    )
    from ..geometry.materials import validate
    from .lighting import DEFAULT_LIGHTS, expand

    config = deepcopy(DEFAULTS)
    if "camera" in value:
        from .optics import DEFAULT

        config["camera"] = deepcopy(DEFAULT)
    backend = value.get("backend", PROFILES[name].get("backend", "cpu"))
    if (
        name in ("flat3d", "lit3d", "pbr")
        and value.get("device") == "gpu"
        and "backend" not in value
    ):
        backend = "wgpu"
        value = dict(value, backend=backend)
    raster = backend == "wgpu"
    traced = backend == "mitsuba"
    if (
        "lighting" in value
        or name == "pbr"
        or traced
        or raster
        or "materials" in value
        or value.get("shadows") == "soft"
        or value.get("integrator") == "pbr"
    ):
        config["lighting"] = deepcopy(DEFAULT_LIGHTS)
        config["sampling"]["shadow_samples"] = 4
    if raster:
        config["device"] = "gpu"
        config["raster"] = asdict(
            RasterOptions(shadow_resolution=2048 if name == "realtime" else 1024)
        )
        raster_controls = value.get("raster", {})
        if isinstance(raster_controls, dict):
            for key, default in (
                ("reflection", 0.0),
                ("studio_gain", 0.0),
                ("studio_yaw", 0.0),
                ("anisotropy", 1),
                ("pcf_radius", 1),
                ("glass_distance_m", 0.035),
            ):
                if key in raster_controls:
                    config["raster"][key] = default
        config["postprocess"]["tone"] = "filmic" if name == "realtime" else "none"
        config["sampling"] = dict(spp=4 if name == "realtime" else 1)
    if traced:
        config["transport"] = asdict(TransportOptions())
        controls = value.get("transport", {})
        if isinstance(controls, dict):
            for key, default in (
                ("strength", 1.0),
                ("reject_visible_lights", False),
                ("filter", "bilateral"),
            ):
                if key in controls:
                    config["transport"][key] = default
        config["sampling"] = dict(spp=4)
        config["postprocess"]["tone"] = "filmic"
    if value.get("projection") == "orthographic":
        config["ortho_width_m"] = 2.4
    config.update(deepcopy(PROFILES[name]))
    sources = {"render." + k: "preset" if k in PROFILES[name] else "default" for k in config}
    _merge(
        config,
        {k: v for k, v in value.items() if k not in ("schema", "profile", "materials")},
        "render",
        sources,
    )
    if traced:
        require(
            config["transport"]["denoise"]
            or not {"filter", "strength"}.intersection(value.get("transport", {})),
            "transport",
            "Enable denoising to configure its filter.",
            "RENDER_CONFLICT",
        )
    if raster and config["shadows"] == "soft":
        # Keep the filter footprint similar when increasing the map resolution.
        fx = config["raster"]
        if "pcf_radius" not in fx:
            fx["pcf_radius"] = (
                2 if name == "realtime" and fx["shadow_resolution"] in (2048, 4096) else 1
            )
            sources["render.raster.pcf_radius"] = "default"
    assets = {}
    if "materials" in value:
        config["materials"], assets = validate(value["materials"])
        if traced:
            for slot, material in value["materials"].items():
                require(
                    material.get("filter") != "trilinear",
                    "render.materials." + slot + ".filter",
                    "Use nearest or bilinear filtering for the path tracer.",
                    "UNSUPPORTED_RENDER",
                )
        sources["render.materials"] = "override"
        for mat in config["materials"].values():
            require(
                (
                    traced
                    or (
                        raster
                        and config["integrator"] == "pbr"
                        and mat["opacity"] == 1
                        and mat["metallic"] == 0
                    )
                    or mat["transmission"] == 0
                )
                and (mat["opacity"] == 1 or (raster)),
                "materials",
                "Choose an integrator with transmission support.",
                "UNSUPPORTED_RENDER",
            )
    if "lighting" in config:
        config["lighting"] = expand(config["lighting"])
        if not (raster or traced):
            number(config["sampling"]["shadow_samples"], "shadow_samples", 1, 32, integer=True)
        require(
            config["dimension"] == 3,
            "render",
            "Select a 3D profile for physical materials.",
            "RENDER_CONFLICT",
        )
        require(
            raster
            or traced
            or config["shadows"] != "soft"
            or config["sampling"]["shadow_samples"] > 1,
            "shadow_samples",
            "Use more than one sample for a soft shadow.",
            "RENDER_CONFLICT",
        )
    for key, allowed in (
        ("color", ("albedo", "silhouette", "pastel")),
        ("shadows", ("physical",) if traced else ("off", "hard", "soft")),
    ):
        require(
            config[key] in allowed,
            "render." + key,
            "Choose a supported parameter.",
            "UNSUPPORTED_RENDER",
            allowed=allowed,
        )
    require(type(config["lights"]) is bool, "render.lights", "Set a boolean.")
    number(config["seed"], "render.seed", 0, 2**32 - 1, integer=True)
    number(config["postprocess"]["exposure_ev"], "render.postprocess.exposure_ev", -12, 12)
    number(
        config["sampling"]["spp"],
        "render.sampling.spp",
        1,
        16 if raster else 65536 if traced else 1,
        integer=True,
    )
    if "ortho_width_m" in config:
        number(config["ortho_width_m"], "render.ortho_width_m", 1e-4, 1e3)
    mode = config["integrator"]
    planar = config["dimension"] == 2
    require(
        type(config["dimension"]) is int
        and config["device"] in (("cpu", "gpu") if traced else (("gpu",) if raster else ("cpu",)))
        and (
            (
                planar
                and config["projection"] == "canvas"
                and config["backend"] == "canvas"
                and mode == "layers"
            )
            or (
                config["dimension"] == 3
                and (
                    config["projection"] == "perspective"
                    or (config["projection"] == "orthographic")
                )
                and config["backend"] in ("cpu", "wgpu", "mitsuba")
                and mode in (("path",) if traced else ("flat", "diffuse", "pbr"))
            )
        ),
        "render.backend",
        "Match dimension, projection, backend, device and integrator.",
        "UNSUPPORTED_RENDER",
    )
    require(
        (config["shadows"] == "off" or config["lights"])
        and (not config["lights"] or mode in ("diffuse", "pbr", "path")),
        "render.shadows",
        "Select a lit integrator to use direct lights and shadows.",
        "RENDER_CONFLICT",
    )
    if planar:
        require(
            config["color"] in ("albedo", "silhouette")
            and config["postprocess"]["exposure_ev"] == 0,
            "render.color",
            "Select the canvas palette or binary ink without 3D optics.",
            "UNSUPPORTED_RENDER",
        )
    if "camera" in config:
        from .optics import validate as validate_camera

        validate_camera(config)
    hardware = {}
    if traced:
        from .transport import validate as validate_transport

        hardware = dict(hardware=validate_transport(config))
    if raster:
        from .raster import validate as validate_gpu

        hardware = dict(hardware=validate_gpu(config))
    return dict(
        **hardware,
        schema=SCHEMA,
        profile=name,
        **(dict(assets=assets) if "lighting" in config else {}),
        settings=config,
        sources=sources,
        missing=[],
        device=config["device"],
        renderer=IMPLEMENTATIONS[config["backend"]],
        sampling="independent subpixel"
        if traced
        else {4: "2x2 grid", 9: "3x3 grid", 16: "4x4 grid"}[config["sampling"]["spp"]]
        if raster and config["sampling"]["spp"] > 1
        else "pixel center",
    )
