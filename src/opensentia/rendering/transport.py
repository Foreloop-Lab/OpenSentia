"""Optional Mitsuba 3 CPU and CUDA path transport. All geometry and textures are in memory."""

import math
from dataclasses import asdict
from functools import lru_cache, wraps
from importlib.metadata import version
from threading import RLock

import numpy as np

from ..errors import SentiaError, require
from ..geometry import mesh, textures
from ..geometry.color import to_srgb
from ..geometry.materials import material
from ..specs import number
from ..storage import canonical, sha
from ..version import IMPLEMENTATIONS
from .cpu import base_color
from .lighting import axes
from .snapshot import Frame

FORMAT = IMPLEMENTATIONS["mitsuba"]


_LOCK = RLock()


def _serialized(fn):
    # Mitsuba selects a process-wide variant. Do not switch while a render is running.
    @wraps(fn)
    def call(*args, **kwargs):
        with _LOCK:
            return fn(*args, **kwargs)

    return call


@lru_cache(maxsize=1)
def _cuda_details():
    import ctypes as c
    import sys

    import drjit as dr

    require(
        dr.has_backend(dr.JitBackend.CUDA),
        "device",
        "Provide a working NVIDIA CUDA driver.",
        "RENDER_CONTEXT",
    )
    driver = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")
    name = c.create_string_buffer(256)
    device = c.c_int()
    version_id = c.c_int()
    values = dr.cuda.Float([1.0, 2.0]) + 1.0
    kind, ordinal = values.__dlpack_device__()
    ready = np.array(values)
    require(
        ready.tolist() == [2.0, 3.0]
        and kind == 2
        and driver.cuDeviceGet(c.byref(device), ordinal) == 0
        and driver.cuDeviceGetName(name, 256, device) == 0
        and driver.cuDriverGetVersion(c.byref(version_id)) == 0,
        "device",
        "Initialize a CUDA context and verify a real device readback.",
        "RENDER_CONTEXT",
    )
    return dict(
        driver=f"CUDA {version_id.value}",
        renderer=name.value.decode(errors="replace"),
        ordinal=device.value,
    )


@_serialized
def engine(device="cpu"):
    try:
        import drjit as dr
        import mitsuba as mi
    except (ImportError, OSError) as exc:
        raise SentiaError(
            "BACKEND_MISSING",
            "mitsuba",
            "Install opensentia[raytracing] in a compatible environment.",
        ) from exc
    try:
        variant = "cuda_ad_rgb" if device == "gpu" else "scalar_rgb"
        require(
            variant in mi.variants(),
            "device",
            "Install Mitsuba with the requested RGB variant.",
            "BACKEND_MISSING",
            variant=variant,
        )
        if mi.variant() != variant:
            mi.set_variant(variant)
        if device == "gpu":
            _cuda_details()
        else:
            dr.set_thread_count(2)
        require(
            mi.variant() == variant,
            "mitsuba",
            "Select the requested RGB variant.",
            "RENDER_CONTEXT",
        )
        return mi
    except (RuntimeError, ImportError, OSError, AttributeError) as exc:
        raise SentiaError(
            "RENDER_CONTEXT",
            "mitsuba",
            "Check the requested Mitsuba variant and device driver.",
            device=device,
            reason=str(exc)[:240],
        ) from exc


@_serialized
def validate(cfg):
    require(
        cfg["device"] in ("cpu", "gpu")
        and cfg["integrator"] == "path"
        and cfg["projection"] == "perspective"
        and cfg["lights"]
        and cfg["shadows"] == "physical",
        "render.backend",
        "Select perspective path transport with physical visibility.",
        "UNSUPPORTED_RENDER",
    )
    t = cfg["transport"]
    number(t.get("strength", 1.0), "transport.strength", 0, 1)
    require(
        type(t.get("reject_visible_lights", False)) is bool
        and t.get("filter", "bilateral") in ("bilateral", "detail", "optix")
        and (t["denoise"] or not ("strength" in t or "filter" in t)),
        "transport",
        "Enable denoising to configure its filter or strength. Use a boolean light guard.",
        "RENDER_CONFLICT",
    )
    number(t["bounces"], "transport.bounces", 1, 48, integer=True)
    number(t["tile_px"], "transport.tile_px", 0, 4096, integer=True)
    require(
        (t["tile_px"] == 0 or t["tile_px"] >= 8) and type(t["denoise"]) is bool,
        "transport",
        "Select whole images or tiles of at least eight pixels and a boolean denoiser.",
    )
    require(
        cfg["postprocess"]["tone"] in ("none", "reinhard", "filmic"),
        "tone",
        "Select none, reinhard or filmic.",
    )
    require(
        cfg["color"] != "silhouette",
        "color",
        "Use flat3d for a binary silhouette.",
        "UNSUPPORTED_RENDER",
    )
    require(
        all(item.get("casts_shadow", True) for item in cfg["lighting"]),
        "shadows",
        "A path tracer uses physical visibility for every emitter.",
        "RENDER_CONFLICT",
    )
    table = cfg["materials"]
    for m in table.values() if isinstance(table, dict) else table:
        require(
            "occlusion" not in m["maps"] and m["ao"] == 1 and m["opacity"] == 1,
            "material",
            "Remove baked occlusion and use physical transmission instead of alpha.",
            "UNSUPPORTED_RENDER",
        )
        require(
            not (m["metallic"] and m["transmission"]),
            "transmission",
            "Use a dielectric or a metal.",
            "RENDER_CONFLICT",
        )
    mi = engine(cfg["device"])
    if t.get("filter") == "optix":
        require(
            cfg["device"] == "gpu" and hasattr(mi, "OptixDenoiser"),
            "transport.filter",
            "Select GPU transport with OptiX denoising.",
            "UNSUPPORTED_RENDER",
        )
    return dict(
        implementation=FORMAT,
        mitsuba=mi.__version__,
        drjit=version("drjit"),
        variant=mi.variant(),
        **(_cuda_details() if cfg["device"] == "gpu" else dict(driver="CPU scalar", threads=2)),
        approximations=[
            "Faceted primary geometry with interpolated vertex normals, finite 100 m ground plane.",
            "No mipmaps. Trilinear requests use bilinear within the base level. Point and spot lights are delta emitters.",
            "Author depth and instances use center rays against the original parametric solids.",
            "Directional lights have zero angular extent. Use a rectangle for a finite source.",
        ],
    )


def _load(mi, description, *, optimize=True):
    # Cold parallel plugin construction can stall inside load_dict, even on scalar_rgb.
    # Keep this local to object creation. Rendering still uses the selected backend and pool.
    return mi.load_dict(description, parallel=False, optimize=optimize)


def spectrum(color):
    return dict(type="rgb", value=list(map(float, color)))


def _map(mi, m, role, tint):
    data = m["maps"].get(role)
    if data is None:
        return spectrum(tint) if np.ndim(tint) else float(tint)
    pixels = textures.levels(data, role)[0]
    if role == "normal":
        signed = pixels * 2 - 1
        signed[:, :, :2] *= m["normal_scale"]
        if m["normal_y"] == "down":
            signed[:, :, 1] *= -1
        pixels = 0.5 + 0.5 * signed / np.maximum(
            1e-12, np.linalg.norm(signed, axis=2, keepdims=True)
        )
    elif np.ndim(tint):
        pixels = pixels * tint
    else:
        pixels = pixels[:, :, 0] * float(tint)
    return dict(
        type="bitmap",
        bitmap=mi.Bitmap(np.ascontiguousarray(pixels[::-1], dtype="f4")),
        raw=True,
        wrap_mode="repeat",
        filter_type="nearest" if getattr(data, "mode", m["filter"]) == "nearest" else "bilinear",
    )


def _surface(mi, s, m, cfg):
    base = base_color(m["base_color"] if m["base_color"] is not None else s.rgb, cfg["color"])
    albedo = _map(mi, m, "color", base)
    if m["transmission"] == 1 and m["roughness"] <= 0.001:
        model = dict(
            type="dielectric", int_ior=float(m["ior"]), ext_ior=1.0, specular_transmittance=albedo
        )
    elif m["metallic"] == 1 and m["roughness"] <= 0.001:
        model = dict(type="conductor", material="none", specular_reflectance=albedo)
    else:
        model = dict(
            type="principled",
            base_color=albedo,
            roughness=_map(mi, m, "roughness", m["roughness"]),
            metallic=_map(mi, m, "metallic", m["metallic"]),
            eta=float(m["ior"]),
            spec_trans=float(m["transmission"]),
        )
    if "normal" in m["maps"]:
        model = dict(type="normalmap", normalmap=_map(mi, m, "normal", 1.0), bsdf=model)
    if m.get("double_sided"):
        model = dict(type="twosided", material=model)
    return _load(mi, model)


def _mesh(mi, s, m, cfg, i):
    geom = mesh.triangles(s).world(s)
    props = mi.Properties()
    props["bsdf"] = _surface(mi, s, m, cfg)
    if any(m["emissive"]):
        props["emitter"] = _load(
            mi, dict(type="area", radiance=_map(mi, m, "emissive", m["emissive"]))
        )
    result = mi.Mesh(
        f"surface{i}",
        len(geom.positions),
        len(geom.triangles),
        props,
        has_vertex_normals=True,
        has_vertex_texcoords=True,
    )
    values = mi.traverse(result)
    uv = geom.uv.copy()
    if m["mirror_u"]:
        uv[:, 0] = 1 - uv[:, 0]
    uv *= m["repeat"]
    for key, array in (
        ("vertex_positions", geom.positions),
        ("vertex_normals", geom.normals),
        ("vertex_texcoords", uv),
    ):
        values[key] = array.astype("f4").ravel()
    values["faces"] = geom.triangles.astype("u4").ravel()
    values.update()
    return result


def _emitters(mi, description, cfg):
    transform = mi.ScalarTransform4f
    env = np.zeros(3)
    for i, light in enumerate(cfg["lighting"]):
        if not light["enabled"] or not light["power"]:
            continue
        kind = light["kind"]
        flux = np.array(light["color"]) * light["power"]
        if kind == "environment":
            env += flux
            continue
        if kind == "directional":
            lamp = dict(
                type="directional",
                direction=-np.asarray(light["direction"], float),
                irradiance=spectrum(flux),
            )
        elif kind == "point":
            lamp = dict(type="point", position=light["position_m"], intensity=spectrum(flux))
        else:
            pos = np.asarray(light["position_m"])
            a, _, v = axes(light["direction"])
            pose = transform().look_at(origin=pos, target=pos + a, up=v)
            if kind == "area":
                w, h = light["size_m"]
                lamp = dict(
                    type="rectangle",
                    to_world=pose @ transform().scale([w * 0.5, h * 0.5, 1.0]),
                    emitter=dict(type="area", radiance=spectrum(flux)),
                )
            else:
                lamp = dict(
                    type="spot",
                    to_world=pose,
                    intensity=spectrum(flux),
                    cutoff_angle=float(light["outer_deg"]),
                    beam_width=float(light["inner_deg"]),
                )
        description["light" + str(i)] = lamp
    if env.any():
        description["ambient"] = dict(type="constant", radiance=spectrum(env))


def build(scene, cfg):
    mi = engine(cfg["device"])
    data = dict(
        type="scene",
        integrator=dict(type="path", max_depth=cfg["transport"]["bounces"] + 1, rr_depth=5),
    )
    for i, s in enumerate(scene.solids):
        data["shape" + str(i)] = _mesh(mi, s, material(cfg, s), cfg, i)
    _emitters(mi, data, cfg)
    # Disable scene optimization on CUDA to keep emitter registration order fixed.
    return _load(mi, data, optimize=cfg["device"] != "gpu")


def sensor(req, eye, rectangle, device="cpu"):
    mi = engine(device)
    origin = req.origin(eye)
    rot = req.rotation(eye)
    pose = mi.ScalarTransform4f().look_at(origin=origin, target=origin + rot[:, 1], up=rot[:, 2])
    left, top, w, h = rectangle
    film = dict(
        type="hdrfilm",
        pixel_format="rgb",
        width=req.width,
        height=req.height,
        crop_width=w,
        crop_height=h,
        crop_offset_x=left,
        crop_offset_y=top,
        rfilter=dict(type="box"),
    )
    return _load(
        mi,
        dict(
            type="perspective",
            to_world=pose,
            near_clip=0.002,
            far_clip=100.0,
            fov_axis="y",
            fov=math.degrees(2 * math.atan(req.height * 0.5 / req.intrinsics(eye)[1])),
            film=film,
            sampler=dict(type="independent", sample_count=1),
        ),
    )


def schedule(req, cfg):
    tile = cfg["transport"]["tile_px"] or max(req.width, req.height)
    for index, eye in enumerate(req.eyes):
        for y in range(0, req.height, tile):
            for x in range(0, req.width, tile):
                rect = (x, y, min(tile, req.width - x), min(tile, req.height - y))
                seed = int(sha(canonical([req.seed, req.time_s, eye, x, y]))[:8], 16)
                yield index, eye, rect, seed


def _guides(scene, req, cfg):
    from .cpu import render

    flat = dict(cfg, materials={}, lights=False, integrator="flat", postprocess=dict(exposure_ev=0))
    flat.pop("lighting", None)
    return render(scene, req, flat)


def denoise(rgb, guide, *, detail=False):
    """Same-exposure cross bilateral filter. No past, future or opposite eye."""
    normal = guide.normals
    depth = np.minimum(guide.depth_m, 100.0)
    total = np.zeros_like(rgb)
    weights = np.zeros(depth.shape)
    for y in range(-2, 3):
        for x in range(-2, 3):

            def shift(a, offset=(y, x)):
                return np.roll(a, offset, axis=(1, 2))

            prior = shift(rgb)
            agreement = np.maximum(0, (normal * shift(normal)).sum(axis=-1)) ** 12
            a = np.exp(-0.22 * (x * x + y * y) - 40 * abs(depth - shift(depth)))
            a *= np.where(depth == 100.0, 1.0, agreement)
            a /= 1 + np.square(np.clip(prior - rgb, -10, 10)).mean(axis=-1)
            if detail:
                # Guide the weights with a relative contrast in display-like intensity.
                delta = np.sqrt(np.maximum(prior, 0)) - np.sqrt(np.maximum(rgb, 0))
                a *= np.exp(-22 * np.mean(delta * delta, axis=-1))
            if x > 0:
                a[:, :, :x] = 0
            if x < 0:
                a[:, :, x:] = 0
            if y > 0:
                a[:, :y] = 0
            if y < 0:
                a[:, y:] = 0
            total += prior * a[..., None]
            weights += a
    return total / np.maximum(1e-9, weights[..., None])


def develop(linear, guide, cfg):
    """Re-develop the exact same samples for paired denoiser controls."""
    options = cfg["transport"]
    strength = options.get("strength", 1.0) if options["denoise"] else 0.0
    if strength == 0:
        return encode(linear, cfg)
    if options.get("filter") == "optix":
        with _LOCK:
            mi = engine("gpu")
            try:
                height, width = linear.shape[1:3]
                clean = mi.OptixDenoiser((width, height), temporal=False)
                filtered = np.stack(
                    [
                        np.array(
                            clean(mi.TensorXf(np.ascontiguousarray(eye, dtype="f4"))), copy=True
                        )
                        for eye in linear
                    ]
                )
                require(
                    np.isfinite(filtered).all(), "denoise", "Check OptiX output.", "RENDER_FAILED"
                )
            except (RuntimeError, OSError, AttributeError, TypeError) as exc:
                raise SentiaError(
                    "RENDER_FAILED",
                    "denoise",
                    "Verify OptiX support for this image.",
                    reason=str(exc)[:180],
                ) from exc
    else:
        filtered = denoise(linear, guide, detail=options.get("filter") == "detail")
    return encode(filtered if strength == 1 else linear + strength * (filtered - linear), cfg)


def encode(linear, cfg):
    post = cfg["postprocess"]
    c = np.maximum(linear * 2 ** post["exposure_ev"], 0)
    if post["tone"] == "reinhard":
        c = c / (1 + c)
    if post["tone"] == "filmic":
        c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
    return to_srgb(c)


@_serialized
def render(scene, request, cfg, tiles=None):
    """Transport a complete exposure, or use an explicit audited tile checkpoint."""
    from .visibility import check_lights

    check_lights(request, cfg)
    mi = engine(cfg["device"])
    linear = np.empty((len(request.eyes), request.height, request.width, 3), dtype=np.float32)
    description = None
    if tiles is not None:

        def encoding(value):
            if isinstance(value, textures.Bitmap):
                return dict(
                    digest=value.digest,
                    role=value.role,
                    wrap=value.wrap,
                    mode=value.mode,
                    mag=value.mag,
                    shape=value.pixels.shape,
                )
            if isinstance(value, dict):
                return {k: encoding(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [encoding(v) for v in value]
            return value

        tiles.bind(sha(canonical([asdict(scene), asdict(request), encoding(cfg), validate(cfg)])))
    for index, eye, rect, seed in schedule(request, cfg):
        x, y, w, h = rect
        tile = tiles.read(index, rect, seed) if tiles is not None else None
        if tile is None:
            if description is None:
                description = build(scene, cfg)
            tile = np.array(
                mi.render(
                    description,
                    sensor=sensor(request, eye, rect, cfg["device"]),
                    seed=seed,
                    spp=cfg["sampling"]["spp"],
                ),
                copy=True,
            )
            require(
                tile.shape == (h, w, 3) and np.isfinite(tile).all(),
                "transport",
                "Inspect emitted radiance and materials.",
                "RENDER_FAILED",
            )
            if tiles is not None:
                tiles.write(index, rect, seed, tile)
        linear[index, y : y + h, x : x + w] = tile
    if tiles is not None:
        tiles.finish()
    linear *= scene.gain
    guide = _guides(scene, request, cfg)
    return Frame(develop(linear, guide, cfg), guide.depth_m, guide.instance, guide.normals, linear)
