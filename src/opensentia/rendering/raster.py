"""Resident meshes, materials and batched sensor dispatch over native wgpu."""

import math
from collections import OrderedDict
from threading import local

import numpy as np

from ..devices import DeviceArray, describe, raster_layout
from ..devices import context as gpu
from ..errors import require
from ..geometry import mesh, textures
from ..geometry.color import to_linear
from ..geometry.intersect import unit
from ..geometry.materials import material
from ..storage import canonical, sha
from .cpu import base_color
from .lighting import axes
from .snapshot import Frame

_state = local()
ROLES = ("color", "normal", "roughness", "metallic", "occlusion", "emissive", "alpha")


def validate(cfg):
    require(
        cfg["projection"] in ("perspective", "orthographic")
        and cfg["integrator"] in ("pbr", "flat", "diffuse")
        and cfg["device"] == "gpu",
        "render.backend",
        "Use the wgpu settings.",
        "UNSUPPORTED_RENDER",
    )
    direct = [x for x in cfg["lighting"] if x["enabled"] and x["kind"] != "environment"]
    require(
        len(direct) <= 8 and all(x["kind"] != "area" for x in direct),
        "render.lighting",
        "Use up to eight analytic lights. Use the CPU for rectangular lights.",
        "UNSUPPORTED_RENDER",
    )
    shadows = [x for x in direct if x["casts_shadow"] and cfg["shadows"] != "off"]
    require(
        len(shadows) <= 1 and all(x["kind"] == "directional" for x in shadows),
        "render.shadows",
        "Select one shadow-casting directional light.",
        "UNSUPPORTED_RENDER",
    )
    require(
        cfg["sampling"]["spp"] in (1, 4, 9, 16),
        "render.sampling.spp",
        "Choose 1, 4, 9 or 16 samples for rasterization.",
    )
    from ..specs import number

    fx = cfg["raster"]
    number(fx["extent_m"], "extent_m", 0.1, 1000)
    number(fx["fog_per_m"], "fog_per_m", 0, 10)
    number(fx["screen_occlusion"], "screen_occlusion", 0, 1)
    require(
        fx["shadow_resolution"] in (256, 512, 1024, 2048, 4096)
        and type(fx["shadow_resolution"]) is int
        and type(fx["environment"]) is bool
        and type(fx["environment_reflection"]) is bool,
        "raster",
        "Select a supported shadow map and boolean environment reflection.",
    )
    require(
        cfg["postprocess"]["tone"] in ("none", "reinhard", "filmic"),
        "tone",
        "Select none, reinhard or filmic.",
    )
    for key, lo, hi in (
        ("studio_gain", 0, 100),
        ("studio_yaw", -1000, 1000),
        ("reflection", 0, 1),
        ("glass_distance_m", 0, 2),
    ):
        number(fx.get(key, 0.0), "raster." + key, lo, hi)
    number(fx.get("pcf_radius", 1), "raster.pcf_radius", 1, 5, integer=True)
    number(fx.get("anisotropy", 1), "raster.anisotropy", 1, 16, integer=True)
    require(
        (not fx.get("studio_gain") or cfg["lights"])
        and (not fx.get("reflection") or cfg["integrator"] == "pbr")
        and ("pcf_radius" not in fx or cfg["shadows"] == "soft"),
        "raster",
        "Use lighting for the studio, PBR for reflections and soft shadows for PCF.",
        "RENDER_CONFLICT",
    )
    return describe()


def context(stereo=True):
    if not hasattr(_state, "raster"):
        _state.raster = {}
    key = bool(stereo and gpu().multiview)
    if key not in _state.raster:
        _state.raster[key] = Raster(key)
    return _state.raster[key]


def _keep(cache, key, item, limit):
    cache[key] = item
    if len(cache) > limit:
        cache.popitem(last=False)
    return item


def _part_key(s):
    if s.kind in ("triangles", "mesh"):
        return s.kind, id(s.vertices), id(s.faces)
    return (s.kind, s.size)


class Raster:
    def __init__(self, multi):
        from ..version import native_module

        self.pipeline = native_module().Raster(gpu(), multi)
        self.geometry = OrderedDict()
        self.images = OrderedDict()
        self.skins = OrderedDict()
        self.multi = multi

    def _geometry(self, s):
        key = _part_key(s)
        if key not in self.geometry:
            m = mesh.triangles(s)
            sign = m.handedness if m.handedness is not None else np.ones(len(m.positions))
            data = np.column_stack((m.positions, m.normals, m.uv, m.tangent, sign)).astype("f4")
            geometry = self.pipeline.geometry(
                data.tobytes(), m.triangles.astype("u4", copy=False).tobytes()
            )
            # Pin the source tuples while identity keys are resident.
            _keep(self.geometry, key, (geometry, s.vertices, s.faces), 192)
        self.geometry.move_to_end(key)
        return self.geometry[key][0]

    def _image(self, tex, role, mode, aniso):
        bitmap = isinstance(tex, textures.Bitmap)
        wrap = tex.wrap if bitmap else ("repeat", "repeat")
        if bitmap:
            mode = tex.mode
        mag = (tex.mag if bitmap else mode) != "nearest"
        tag = (
            (tex.digest, tex.pixels.shape)
            if bitmap
            else sha(canonical(tex))
            if tex is not None
            else None
        )
        key = (tag, role in ("color", "emissive"), mode, mag, wrap, aniso)
        if key not in self.images:
            pixels = (
                tex.pixels
                if bitmap
                else (textures.pixels(tex) if tex is not None else np.full((1, 1, 3), 255, "u1"))
            )
            h, w = pixels.shape[:2]
            data = np.full((h, w, 4), 255, np.uint8)
            data[:, :, : pixels.shape[2]] = pixels
            addressing = tuple(("repeat", "clamp", "mirror").index(k) for k in wrap)
            filtering = (
                "nearest",
                "bilinear",
                "nearest-mip",
                "linear-mip",
                "nearest-linear",
                "trilinear",
            ).index(mode)
            image = self.pipeline.image(
                w, h, data.tobytes(), key[1], addressing, filtering, mag, aniso
            )
            _keep(self.images, key, image, 80)
        self.images.move_to_end(key)
        return self.images[key]

    def prepare(self, scene, settings):
        items = []
        rows = np.empty((len(scene.solids), 5, 4), "f4")
        aniso = settings["raster"].get("anisotropy", 1)
        for i, s in enumerate(scene.solids):
            mat = material(settings, s)
            images = tuple(
                self._image(mat["maps"].get(role), role, mat["filter"], aniso) for role in ROLES
            )
            if images not in self.skins:
                _keep(self.skins, images, self.pipeline.skin(images), 96)
            self.skins.move_to_end(images)
            translucent = (
                mat["transmission"] > 0 or mat.get("alpha_mode") == "BLEND" or mat["opacity"] < 1
            )
            items.append((self._geometry(s), self.skins[images], translucent))
            k = mat["normal_scale"] if "normal" in mat["maps"] else 0.0
            rows[i, 0] = [
                *base_color(
                    mat["base_color"] if mat["base_color"] is not None else s.rgb, settings["color"]
                ),
                s.owner,
            ]
            rows[i, 1] = [mat["roughness"], mat["metallic"], mat["ao"], mat["opacity"]]
            rows[i, 2] = [
                *mat["emissive"],
                mat["cutoff"] if mat.get("alpha_mode") == "MASK" else -1.0,
            ]
            rows[i, 3] = [
                *mat["repeat"],
                -k if mat["mirror_u"] else k,
                k if mat["normal_y"] == "up" else -k,
            ]
            rows[i, 4] = [
                mat["mirror_u"],
                not mat.get("double_sided", True),
                mat["transmission"],
                mat["ior"],
            ]
        return items, rows.tobytes()

    def render(
        self,
        scene,
        req,
        cfg,
        *,
        linear=False,
        diagnostic=True,
        output="numpy",
        poses=None,
        worlds=1,
        cameras=None,
        prepared=None,
        noise=0.0,
        noise_seed=0,
        raw=False,
    ):
        w, h = req.width, req.height
        e = len(req.eyes)
        if self.multi and e % 2:
            return context(False).render(
                scene,
                req,
                cfg,
                linear=linear,
                diagnostic=diagnostic,
                output=output,
                poses=poses,
                worlds=worlds,
                cameras=cameras,
                prepared=prepared,
                noise=noise,
                noise_seed=noise_seed,
                raw=raw,
            )
        if prepared is None and any(
            material(cfg, s)["opacity"] < 1 or material(cfg, s)["transmission"]
            for s in scene.solids
        ):
            from dataclasses import replace

            scene = replace(
                scene,
                solids=tuple(
                    sorted(
                        scene.solids,
                        key=lambda s: -np.linalg.norm(np.subtract(req.rig, s.position)),
                    )
                ),
            )
        items, params = prepared or self.prepare(scene, cfg)
        settings, side = _constants(req, cfg, scene, noise, noise_seed, worlds, cameras)
        if poses is None:
            require(worlds == 1, "poses", "Supply batched world transforms.")
            a = np.zeros((max(1, len(items)), 4, 4), "f4")
            for i, s in enumerate(scene.solids):
                a[i, 0, :3] = s.position
                a[i, 1:, :3] = np.reshape(s.axes, (3, 3)).T
            poses = DeviceArray(a.shape, a.dtype)
            poses.write(a)
        stride = 5 if linear or raw else 2 if diagnostic else 0
        settings[15, :2] = len(items), stride
        aux = DeviceArray((worlds, e, h, w, stride), "f4") if stride else None
        image = DeviceArray((worlds, e, h, w, 3), shared=output == "dlpack")
        self.pipeline.draw(
            (w, h, int(settings[4, 2]), e, worlds),
            side,
            items,
            settings.tobytes(),
            params,
            poses.buffer,
            image.buffer,
            aux.buffer if aux else None,
            cameras.buffer if isinstance(cameras, DeviceArray) else None,
        )
        if raw:
            return aux
        if output == "numpy":
            image = image.numpy()
            if worlds == 1:
                image = image[0]
        if not stride:
            return Frame(image, None, None)
        data = aux.numpy()
        if worlds == 1:
            data = data[0]
        return Frame(
            image,
            np.where(data[..., 0] > 0, data[..., 0], np.inf),
            data[..., 1].astype("i4"),
            linear=data[..., 2:] if linear else None,
        )


def _constants(req, cfg, scene, noise, noise_seed, worlds, cameras):
    fx = cfg["raster"]
    device_views = isinstance(cameras, DeviceArray)
    e = len(req.eyes)
    layout = raster_layout()
    require(
        1 <= worlds <= layout.worlds and 1 <= e and worlds * e <= layout.layers,
        "cameras",
        "Split batches exceeding native layout limits.",
        "FRAME_LIMIT",
    )
    if cameras is not None:
        require(
            cameras.shape == (worlds, e, 4, 4) and cameras.dtype == np.float32,
            "cameras",
            "Provide a float32 transform per world and view.",
        )
    rows_count = layout.camera_base + (0 if device_views else layout.camera_columns * worlds * e)
    settings = np.zeros((rows_count, 4), "f4")
    settings[2, 3] = req.focal
    if cfg["projection"] == "orthographic":
        settings[3, 3] = cfg["ortho_width_m"]
    if not device_views:
        rows = settings[layout.camera_base :].reshape(worlds * e, 4, 4)
        if cameras is None:
            require(worlds == 1, "cameras", "Provide all world views.")
            rows[:] = np.asarray(req.tables).reshape(e, 4, 4)
        else:
            rows[:] = cameras.reshape(worlds * e, 4, 4)
    settings[4] = [req.width, req.height, math.isqrt(cfg["sampling"]["spp"]), len(req.eyes)]
    mono = cfg["color"] == "silhouette"
    settings[5, :3] = 0.0 if mono else to_linear(scene.sky) * scene.gain
    settings[5, 3] = scene.gain
    settings[7] = [
        ("flat", "diffuse", "pbr").index(cfg["integrator"]) if cfg["lights"] else 0,
        mono,
        fx["environment"],
        fx.get("studio_gain", 0.0),
    ]
    settings[8] = [
        fx.get("studio_yaw", 0.0),
        -1.0,
        fx["pcf_radius"] if cfg["shadows"] == "soft" else 0.0,
        fx["extent_m"],
    ]
    settings[9, 3] = 2.0 ** cfg["postprocess"]["exposure_ev"]
    settings[10, 3] = ("none", "reinhard", "filmic").index(cfg["postprocess"]["tone"])
    settings[11, 3] = fx["fog_per_m"]
    settings[12] = [0.0, 1.4, 0.6, fx.get("glass_distance_m", 0.035)]
    settings[13] = [
        fx["screen_occlusion"],
        fx.get("reflection", 0.0),
        noise,
        fx["environment_reflection"],
    ]
    seeds = settings.view("u4")[layout.seed_base : layout.camera_base].reshape(-1)
    if isinstance(noise_seed, np.ndarray):
        seeds[: len(noise_seed)] = noise_seed + np.uint32(req.seed)
    else:
        seeds[0] = (req.end_tick * 0x85EBCA6B + req.seed + noise_seed) & 0xFFFFFFFF
    camera = cfg.get("camera", {})
    settings[14, :2] = camera.get("radial", (0.0, 0.0))
    if any(settings[14, :2]):
        k1, k2 = settings[14, :2]
        edge = (req.width**2 + req.height**2) / (4 * req.focal**2)
        r = min(edge, max(0, -3 * k1 / (10 * k2))) if k2 > 0 else edge
        require(
            min(1 + 3 * k1 * x + 5 * k2 * x * x for x in (edge, r)) > 0.05,
            "radial",
            "Avoid folded sensor rays.",
            "RENDER_CONFLICT",
        )
    if "_pupil" in cfg:
        i = cfg["_pupil"]
        theta = i * 2.399963
        r = math.sqrt((i + 0.5) / camera["lens_samples"]) * camera["aperture_radius_m"]
        delta = r * np.array([math.cos(theta), math.sin(theta)])
        rows[:, 3, :3] += delta[0] * rows[:, 0, :3] + delta[1] * rows[:, 2, :3]
        settings[14, 2:] = 2 * delta * req.focal / (camera["focus_m"] * settings[4, :2])
    if camera.get("temporal_aa"):
        from .optics import stream

        settings[14, 2:] += stream(req, 0, "jitter").uniform(-1, 1, 2) / settings[4, :2]
    idx = side = 0
    for light in cfg["lighting"]:
        if not light["enabled"]:
            continue
        power = np.asarray(light["color"]) * light["power"]
        kind = light["kind"]
        if kind == "environment":
            settings[6, :3] += power
            continue
        pos, energy, cone = settings[16 + 3 * idx : 19 + 3 * idx]
        energy[:3] = power
        if kind == "directional":
            pos[:3] = unit(np.asarray(light["direction"]))
            if light["casts_shadow"] and cfg["shadows"] != "off":
                d, u, v = axes(pos[:3])
                settings[8, 1] = idx
                settings[9:12, :3] = [u, v, d]
                side = fx["shadow_resolution"]
        else:
            pos[:3] = light["position_m"]
            pos[3] = 1.0
            if kind == "spot":
                pos[3] = 2.0
                cone[:3] = unit(np.array(light["direction"]))
                cone[3] = np.cos(np.deg2rad(light["outer_deg"]))
                energy[3] = np.cos(np.deg2rad(light["inner_deg"]))
        idx += 1
    settings[6, 3] = idx
    return settings, side
