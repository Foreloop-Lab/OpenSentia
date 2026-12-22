"""Render a scene snapshot with optional device-resident poses."""

from dataclasses import asdict
from hashlib import sha256

import numpy as np

from ..core.clock import CLOCK_HZ, period_ticks
from ..geometry.materials import bind
from ..storage import canonical, sha
from .config import resolve
from .snapshot import Request, View


def array_digest(array):
    data = np.ascontiguousarray(array)
    h = sha256(canonical([data.dtype.str, data.shape]))
    h.update(memoryview(data).cast("B"))
    return h.hexdigest()


class Renderer:
    def __init__(self, value, *, retain_linear=False):
        self.plan = resolve(value)
        self.config = self.plan["settings"]
        from ..errors import require

        require(
            type(retain_linear) is bool
            and (not retain_linear or self.config["backend"] == "mitsuba"),
            "retain_linear",
            "Use transport to retain linear radiance.",
            "UNSUPPORTED_RENDER",
        )
        self.retain_linear = retain_linear
        self._assets = {}
        self.output = "numpy"
        self.diagnostic = True
        self.noise = 0.0
        self.noise_seed = 0
        self._prepared = None
        self._resource_key = None
        self.last_linear = None
        self.last_receipt = None
        self._layout = self.frame_resources = None
        self._buffered = 1
        self._glass = False
        self.optics = None
        if "camera" in self.config:
            from .optics import Optics

            c = self.config["camera"]
            if self.config["backend"] == "wgpu" and any(
                c[k]
                for k in (
                    "auto_exposure",
                    "temporal_aa",
                    "aperture_radius_m",
                    "rolling_ticks",
                    "shutter_ticks",
                )
            ):
                from .integration import DeviceOptics

                self.optics = DeviceOptics(c)
            else:
                self.optics = Optics(c)

    def attach(self, visuals):
        from ..errors import require

        if not visuals:
            return
        require(
            not set(visuals).intersection(self.config["materials"]),
            "visuals",
            "Imported assets supply their own materials.",
            "RENDER_CONFLICT",
        )
        if "lighting" not in self.config:
            from .lighting import DEFAULT_LIGHTS, expand

            self.config["lighting"] = expand(DEFAULT_LIGHTS)
            self.config["sampling"]["shadow_samples"] = 4
        for asset in visuals.values():
            for _, m in asset._parts_at(0):
                if m["alpha_mode"] == "BLEND" or m["opacity"] < 1 or m["transmission"] > 0:
                    self._glass = True
                if self.config["backend"] == "mitsuba":
                    require(
                        "occlusion" not in m["maps"]
                        and m["alpha_mode"] == "OPAQUE"
                        and all(
                            tex.wrap == ("repeat", "repeat") and tex.mode in ("nearest", "bilinear")
                            for tex in m["maps"].values()
                        ),
                        "materials",
                        "Use opaque, repeating, base-level maps without baked AO for transport.",
                        "UNSUPPORTED_RENDER",
                    )
        self._assets = dict(visuals)
        self.plan["resources"] = {k: v.digest for k, v in visuals.items()}

    def reset(self):
        self.last_linear = None
        if self.optics is not None:
            self.optics.reset()

    @property
    def reference(self):
        """Host-only reference to the resolved settings, without scene or asset names."""
        return dict(
            profile=self.plan["profile"],
            backend=self.config["backend"],
            spp=self.config["sampling"]["spp"],
            shadows=self.config["shadows"],
            settings_sha256=sha(canonical(self.config)),
        )

    @property
    def needs_template(self):
        return self._prepared is None or any(m.animated for m in self._assets.values())

    def bind_template(self, geometry, names, tick):
        self._bound = bind(
            geometry, names, self.config, time_s=tick / CLOCK_HZ, visuals=self._assets
        )
        self._prepared = None

    @property
    def template(self):
        return self._bound[0]

    def _resident(self, source, request):
        from .raster import context

        runner = context(len(request.eyes) % 2 == 0)
        if self._prepared is None:
            self._prepared = runner.prepare(*self._bound)
        return runner, source.geometry, self._bound[1], source.poses

    def retain(self, source, cam):
        req = Request.create(cam, source.end_tick, self.config["seed"])
        if source.poses is not None:
            _, scene, _, poses = self._resident(source, req)
            self.optics.retain(scene, req, poses)
        else:
            scene, _ = bind(
                source.geometry, source.names, self.config, time_s=req.time_s, visuals=self._assets
            )
            self.optics.retain(scene, req)

    def check_layout(self, size, eyes, worlds=1, buffered=None):
        from .sizing import frame_resources

        if buffered is not None:
            self._buffered = buffered
        layout = size, eyes, worlds, self.diagnostic, self._buffered, self._glass
        if layout != self._layout:
            self.frame_resources = frame_resources(
                self.config,
                size,
                eyes,
                worlds,
                diagnostic=self.diagnostic,
                integrated=hasattr(self.optics, "integrate"),
                buffered=self._buffered,
                glass=self._glass
                or any(
                    m.get("transmission", 0) or m.get("opacity", 1) < 1
                    for m in self.config["materials"].values()
                ),
            )
            self._layout = layout

    def capture(self, source, cam, *, cameras=None):
        self.check_layout(
            (cam.width, cam.height), len(cam.tables), len(cameras) if cameras is not None else 1
        )
        try:
            if self.frame_resources.get("passes", 1) > 1:
                return self._chunks(source, cam, cameras)
            return self._capture(source, cam, cameras=cameras)
        except MemoryError as exc:
            from ..errors import SentiaError

            raise SentiaError(
                "FRAME_LIMIT",
                "size_px",
                "Free memory or reduce the image size.",
                **self.frame_resources,
            ) from exc

    def _chunks(self, source, cam, cameras):
        """Split a synchronized group by device layers without advancing physics."""
        from dataclasses import replace

        from ..devices import DeviceArray, concatenate, pick

        views = self.frame_resources["views_per_pass"]
        worlds = self.frame_resources["worlds"]
        count = len(cam.tables)
        parts = []
        order = []
        seed = self.noise_seed
        try:
            for start in range(0, count, views):
                subset = slice(start, start + views)
                group = replace(cam, tables=cam.tables[subset])
                e = len(group.tables)
                order.extend(j * count + start + i for j in range(worlds) for i in range(e))
                self.noise_seed = seed + start * cam.width * cam.height * 3
                part = self._capture(
                    source,
                    group,
                    cameras=None if cameras is None else cameras[:, subset],
                )
                parts.append(part)
        finally:
            self.noise_seed = seed

        def join(values):
            first = values[0]
            if first is None:
                return None
            if isinstance(first, DeviceArray):
                arrays = [v.reshape((v.shape[0] * v.shape[1], *v.shape[2:])) for v in values]
                block = concatenate(arrays)
                if worlds > 1:
                    block = pick(block, np.argsort(order).tolist())
                return block.reshape((worlds, count, *block.shape[1:]))
            return np.concatenate(values, axis=int(worlds > 1))

        return View(
            *(join([getattr(v, k) for v in parts]) for k in ("rgb", "depth_m", "instance")),
            source.names,
        )

    def _capture(self, source, cam, *, cameras=None):
        if self.optics is not None and self.optics.span:
            from .optics import validate_rate

            validate_rate(
                self.optics.control, source.physics_hz, getattr(self, "rate", source.frame_hz)
            )
            self.optics.step_ticks = period_ticks(source.physics_hz)
        request = Request.create(cam, source.end_tick, self.config["seed"])
        if source.poses is not None:
            runner, scene, settings, poses = self._resident(source, request)
            if hasattr(self.optics, "integrate"):
                _, rgb, exposure = self.optics.integrate(self, scene, request, settings, poses)
            else:
                noise = np.hypot(self.noise, settings.get("camera", {}).get("noise_std_codes", 0))
                rgb = runner.render(
                    scene,
                    request,
                    settings,
                    output=self.output,
                    diagnostic=False,
                    prepared=self._prepared,
                    poses=poses,
                    worlds=source.count,
                    cameras=cameras,
                    noise=noise,
                    noise_seed=self.noise_seed,
                ).rgb
                exposure = dict(start_tick=request.end_tick)
            if cameras is None:
                self.last_receipt = dict(
                    request=asdict(request), worlds=source.count, exposure=exposure
                )
            else:
                # Batch.read supplies each world's local exposure and delivery clocks.
                self.last_receipt = dict(worlds=source.count, scheduler_tick=source.end_tick)
            return View(rgb, None, None, source.names)
        scene = source.geometry
        return self.expose(scene, request, source.names)

    def expose(self, scene, request, names):
        from ..errors import require
        from .cpu import render

        require(
            request.seed == self.config["seed"],
            "seed",
            "Use the registered render seed.",
            "RENDER_CONFLICT",
        )

        geometry_digest = sha(canonical(asdict(scene))) if self.diagnostic else None
        scene, settings = bind(
            scene, names, self.config, time_s=request.time_s, visuals=self._assets
        )
        extra = {}
        if hasattr(self.optics, "integrate"):
            image, rgb, exposure = self.optics.integrate(self, scene, request, settings)
            extra = dict(exposure=exposure)
        elif settings["backend"] == "wgpu":
            from .raster import context

            runner = context(len(request.eyes) % 2 == 0)
            ids = tuple(
                (s.owner, s.kind, s.size, s.rgb, s.material, id(s.vertices)) for s in scene.solids
            )
            if ids != self._resource_key or any(a.animated for a in self._assets.values()):
                self._prepared = runner.prepare(scene, settings)
                self._resource_key = ids
            image = runner.render(
                scene,
                request,
                settings,
                output=self.output,
                diagnostic=self.diagnostic,
                prepared=self._prepared,
                noise=np.hypot(self.noise, settings.get("camera", {}).get("noise_std_codes", 0)),
                noise_seed=self.noise_seed,
            )
            rgb = image.rgb
            extra["exposure"] = {"start_tick": request.end_tick}
        elif self.optics is not None:
            image, rgb, exposure = self.optics.expose(scene, request, settings)
            extra = dict(exposure=exposure)
        elif settings["backend"] == "mitsuba":
            from . import transport

            image = transport.render(scene, request, settings)
        else:
            image = render(scene, request, settings)
        if self.retain_linear:
            self.last_linear = image.linear
            self.last_linear.setflags(write=False)
            extra["linear_sha256"] = array_digest(image.linear)
        if self.optics is None:
            rgb = image.rgb
        if not self.diagnostic:
            self.last_receipt = dict(request=asdict(request), **extra)
            return View(rgb, image.depth_m, image.instance, names)
        self.last_receipt = dict(
            request=asdict(request),
            **extra,
            geometry_sha256=geometry_digest,
            raw_rgb_sha256=array_digest(image.rgb),
            received_rgb_sha256=array_digest(rgb),
            depth_sha256=array_digest(image.depth_m),
            instance_sha256=array_digest(image.instance),
        )
        return View(rgb, image.depth_m, image.instance, names)
