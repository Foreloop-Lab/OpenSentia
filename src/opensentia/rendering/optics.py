"""Single-eye optical integration on already sampled, causal physics states."""

import math
from dataclasses import asdict, replace

import numpy as np

from ..core.clock import CLOCK_HZ as CLOCK
from ..errors import require
from ..geometry.intersect import unit
from ..geometry.scene import Snapshot, Solid
from ..specs import number, vector
from ..storage import canonical, sha
from . import cpu
from .snapshot import Frame, Request

DEFAULT = dict(
    shutter_ticks=0,
    rolling_ticks=0,
    scan_bands=8,
    time_samples=4,
    aperture_radius_m=0.0,
    focus_m=1.5,
    lens_samples=6,
    radial=[0.0, 0.0],
    noise_std_codes=0.0,
    temporal_aa=0.0,
    auto_exposure=False,
)


def validate(cfg):
    c = cfg["camera"]
    require(
        cfg["backend"] in ("cpu", "wgpu") and cfg["projection"] == "perspective",
        "render.camera",
        "Use perspective CPU or wgpu optics.",
        "UNSUPPORTED_RENDER",
    )
    for key in ("shutter_ticks", "rolling_ticks"):
        number(c[key], key, 0, CLOCK, integer=True)
    for key, lo in (("time_samples", 2), ("scan_bands", 2), ("lens_samples", 2)):
        number(c[key], key, lo, 64, integer=True)
    number(c["focus_m"], "focus_m", 0.01, 1e4)
    number(c["aperture_radius_m"], "aperture_radius_m", 0, 0.25)
    number(c["noise_std_codes"], "noise_std_codes", 0, 255)
    number(c["temporal_aa"], "temporal_aa", 0, 0.98)
    require(type(c["auto_exposure"]) is bool, "auto_exposure", "Set a boolean metering control.")
    vector(c["radial"], "radial", 2, -0.8, 0.8)
    require(
        not (any(c["radial"]) and c["temporal_aa"]),
        "camera.radial",
        "Use a rectilinear lens for temporal reprojection.",
        "RENDER_CONFLICT",
    )


def validate_rate(c, hz, fps, phase_ticks=0):
    if not (c["shutter_ticks"] or c["rolling_ticks"]):
        return
    require(
        phase_ticks == 0 or phase_ticks >= c["shutter_ticks"] + c["rolling_ticks"],
        "phase_ticks",
        "Use zero for an instantaneous first sample or allow a complete shutter and readout window.",
        "TIMING_ERROR",
    )
    require(
        CLOCK % hz == 0
        and CLOCK % fps == 0
        and (c["shutter_ticks"] + c["rolling_ticks"] < CLOCK // fps)
        and all(c[k] % (CLOCK // hz) == 0 for k in ("shutter_ticks", "rolling_ticks")),
        "camera",
        "Use whole physics steps and keep total readout shorter than one frame interval.",
        "TIMING_ERROR",
    )


def stream(req, eye, tag):
    seed = int(sha(canonical([req.seed, req.time_s, eye, tag]))[:16], 16)
    return np.random.default_rng(seed)


def lens(req, cfg, eye, rays, origin, axes):
    c = cfg["camera"]
    local = rays / rays[:, 1:2]
    if c["temporal_aa"]:
        noise = stream(req, eye, "jitter").uniform(-0.5, 0.5, 2)
        local[:, [0, 2]] += noise / req.focal
    k1, k2 = c["radial"]
    if k1 or k2:
        rr = local[:, 0] ** 2 + local[:, 2] ** 2
        require(
            np.all(1 + 3 * k1 * rr + 5 * k2 * rr * rr > 0.05),
            "radial",
            "Avoid folded sensor rays.",
            "RENDER_CONFLICT",
        )
        local[:, [0, 2]] *= (1 + k1 * rr + k2 * rr * rr)[:, None]
    radius = c["aperture_radius_m"]
    if radius and "_pupil" in cfg:
        i = cfg["_pupil"]
        r = radius * math.sqrt((i + 0.5) / c["lens_samples"])
        angle = i * math.pi * (3 - math.sqrt(5))
        delta = np.array([math.cos(angle) * r, 0.0, math.sin(angle) * r])
        origin = origin + axes @ delta
        local = local * c["focus_m"] - delta
    return unit(local), origin


def _pack(item):
    # Recreate instanced triangles from their asset at this exposure on restore.
    scene, request = item
    solids = []
    for s in scene.solids:
        if s.kind == "triangles":
            solids.append(
                dict(
                    kind="triangles",
                    owner=s.owner,
                    position=s.position,
                    axes=s.axes,
                    material=s.material,
                    part=s.part,
                )
            )
        else:
            solids.append(asdict(s))
    return [dict(solids=solids, sky=scene.sky, gain=scene.gain), asdict(request)]


def unpack_exposure(record, resources):
    scene, request = record

    def freeze_value(v):
        return tuple(map(freeze_value, v)) if isinstance(v, (tuple, list)) else v

    req = Request(**{key: freeze_value(value) for key, value in request.items()})
    solids = []
    for item in scene["solids"]:
        values = {k: freeze_value(v) for k, v in item.items()}
        if item["kind"] == "triangles":
            asset = resources[item["owner"]]
            part, _ = asset._parts_at(req.time_s)[item["part"]]
            solids.append(replace(part, **values))
        else:
            solids.append(Solid(**values))
    return Snapshot(tuple(solids), tuple(scene["sky"]), scene["gain"]), req


def _reproject(linear, guide, now, prior, history, weight):
    """Reject occluded history using a depth test, then bound it by the current neighborhood."""
    scene, req = now
    previous, old = prior
    if (req.width, req.height, req.eyes, req.focal) != (old.width, old.height, old.eyes, old.focal):
        return linear, 0
    y, x = np.indices((req.height, req.width))
    result = linear.copy()
    used = 0
    new_axes = {s.owner: s for s in scene.solids}
    old_axes = {s.owner: s for s in previous.solids}
    for i, eye in enumerate(req.eyes):
        rotation, old_rotation = req.rotation(eye), old.rotation(eye)
        fx, fy, cx, cy = req.intrinsics(eye)
        rays = (
            np.stack([(x + 0.5 - cx) / fx, np.ones_like(x), (cy - y - 0.5) / fy], axis=-1)
            @ rotation.T
        )
        valid = np.isfinite(guide.depth_m[i])
        row, col = np.where(valid)
        jitter = stream(req, eye, "jitter").uniform(-0.5, 0.5, 2)
        offset = rotation @ np.array([jitter[0], 0.0, jitter[1]]) / req.focal
        hit = req.origin(eye) + (rays[valid] + offset) * guide.depth_m[i][valid, None]
        ids = guide.instance[i][valid]
        for owner in np.unique(ids):
            if owner not in new_axes or owner not in old_axes:
                continue
            if new_axes[owner].kind == "triangles":
                # No stable correspondence for an animated vertex on a multi-part proxy.
                hit[ids == owner] = old.origin(eye)
                continue
            a, b = new_axes[owner], old_axes[owner]
            mask = ids == owner
            hit[mask] = (hit[mask] - a.position) @ np.asarray(a.axes).reshape(3, 3) @ np.asarray(
                b.axes
            ).reshape(3, 3).T + b.position
        q = (hit - old.origin(eye)) @ old_rotation
        z = np.maximum(q[:, 1], 1e-8)
        dx, dy = stream(old, eye, "jitter").uniform(-0.5, 0.5, 2)
        u = np.floor(req.width / 2 + req.focal * q[:, 0] / z - dx).astype(np.int64)
        v = np.floor(req.height / 2 - req.focal * q[:, 2] / z + dy).astype(np.int64)
        ok = (q[:, 1] > 0) & (u >= 0) & (v >= 0) & (u < req.width) & (v < req.height)
        u, v = np.clip(u, 0, req.width - 1), np.clip(v, 0, req.height - 1)
        ok &= (history["instance"][i, v, u] == ids) & (
            np.abs(history["depth"][i, v, u] - z) <= 0.01 + 0.01 * z
        )
        old_rgb = history["linear"][i, v[ok], u[ok]]
        a, b = row[ok], col[ok]
        lo = hi = linear[i, a, b]
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            pixel = linear[i, np.clip(a + dy, 0, req.height - 1), np.clip(b + dx, 0, req.width - 1)]
            lo = np.minimum(lo, pixel)
            hi = np.maximum(hi, pixel)
        result[i, a, b] = linear[i, a, b] * (1 - weight) + np.clip(old_rgb, lo, hi) * weight
        used += int(ok.sum())
    return result, used


class Optics:
    """One rig with distinct eye planes. The only persistent state is its own prefix."""

    def __init__(self, control):
        self.control = control
        self.span = control["shutter_ticks"] + control["rolling_ticks"]
        self.step_ticks = None
        self.reset()

    def reset(self):
        self.samples = {}
        self.previous_end = None
        self.prior = None
        self.history = {}

    def state(self, arrays):
        for k, v in self.history.items():
            arrays["optics_" + k] = v
        return dict(
            samples=[_pack(self.samples[t]) for t in sorted(self.samples)],
            previous_end=self.previous_end,
            prior=_pack(self.prior) if self.prior else None,
        )

    def restore(self, state, arrays, resources):
        self.reset()
        self.previous_end = state.get("previous_end")
        for item in state["samples"]:
            self.retain(*unpack_exposure(item, resources))
        if state["prior"]:
            self.prior = unpack_exposure(state["prior"], resources)
            self.history = {
                k: arrays["optics_" + k].copy() for k in ("linear", "depth", "instance")
            }

    def retain(self, scene, req):
        if self.span:
            now = req.end_tick
            require(
                not self.samples or max(self.samples) <= now,
                "history",
                "Reset the camera before starting a new branch.",
                "TIMING_ERROR",
            )
            self.samples[now] = (scene, req)
            self.samples = {t: v for t, v in self.samples.items() if t >= now - self.span}

    def _schedule(self, now, height):
        c = self.control
        if not self.span or (len(self.samples) == 1 and self.previous_end is None):
            return [(0, height, [now])]
        times = np.asarray(sorted(self.samples), np.int64)
        require(
            times[-1] == now
            and times[0] == now - self.span
            and (self.step_ticks is None or np.all(np.diff(times) == self.step_ticks)),
            "camera",
            "Retain every required physics state up to the current exposure.",
            "TIMING_ERROR",
        )
        bands = min(height, c["scan_bands"]) if c["rolling_ticks"] else 1
        result = []
        for i in range(bands):
            lead = round(c["rolling_ticks"] * (bands - 1 - i) / max(1, bands - 1))
            end = now - lead
            schedule = (
                np.linspace(end - c["shutter_ticks"], end, c["time_samples"])
                if c["shutter_ticks"]
                else [end]
            )
            ix = np.searchsorted(times, schedule, side="right") - 1
            selected = times[ix].tolist()
            require(
                max(selected) <= now and min(selected) >= now - self.span,
                "exposure",
                "Read only the observed interval.",
                "FUTURE_SIGNAL",
            )
            result.append((i * height // bands, (i + 1) * height // bands, selected))
        return result

    def expose(self, scene, req, cfg):
        c = self.control
        now = req.end_tick
        if self.span:
            require(
                self.previous_end is None or now > self.previous_end,
                "history",
                "Reset before reusing a shutter on another branch.",
                "TIMING_ERROR",
            )
        self.retain(scene, req)
        schedule = self._schedule(now, req.height)
        self.previous_end = now

        # The instantaneous center-lens buffer remains a separate author diagnostic.
        def sample_frame(s, r, settings):
            return cpu.render(s, r, settings)

        guide = sample_frame(scene, req, cfg)
        linear = np.zeros_like(guide.linear)
        counts = np.zeros(req.height)
        raw_samples = []
        for tick in sorted({v for _, _, ticks in schedule for v in ticks}):
            subject, camera = self.samples[tick] if self.span else (scene, req)
            require(
                camera.time_s <= req.time_s and camera.eyes == req.eyes,
                "samples",
                "Use this rig's causal history.",
                "FUTURE_SIGNAL",
            )
            if c["aperture_radius_m"]:
                sample = (
                    sum(
                        sample_frame(subject, camera, dict(cfg, _pupil=j)).linear
                        for j in range(c["lens_samples"])
                    )
                    / c["lens_samples"]
                )
            else:
                sample = guide.linear if tick == now else sample_frame(subject, camera, cfg).linear
            raw_samples.append(
                dict(
                    tick=tick,
                    input_sha256=sha(canonical(_pack((subject, camera)))),
                    linear_sha256=sha(sample.astype("<f8", copy=False).tobytes()),
                )
            )
            for a, b, ticks in schedule:
                weight = ticks.count(tick)
                if weight:
                    linear[:, a:b] += sample[:, a:b] * weight
                    counts[a:b] += weight
        linear /= counts[None, :, None, None]
        raw = cpu.to_srgb(linear)
        used = 0
        if c["temporal_aa"]:
            if self.prior:
                require(
                    self.prior[1].time_s < req.time_s,
                    "history",
                    "Reset the camera on a new branch or repeat.",
                    "TIMING_ERROR",
                )
                linear, used = _reproject(
                    linear, guide, (scene, req), self.prior, self.history, c["temporal_aa"]
                )
            self.prior = (scene, req)
            self.history = dict(
                linear=linear.copy(), depth=guide.depth_m.copy(), instance=guide.instance.copy()
            )
        gains = []
        rgb = []
        for i, eye in enumerate(req.eyes):
            gain = 2.0 ** cfg["postprocess"]["exposure_ev"]
            if c["auto_exposure"]:
                luma = float(np.mean(linear[i] @ [0.2126, 0.7152, 0.0722]))
                gain *= float(np.clip(0.18 / max(luma, 1e-5), 0.125, 8.0))
            gains.append(gain)
            values = cpu.to_srgb(linear[i] * gain)
            if c["noise_std_codes"]:
                noise = stream(req, eye, "read-noise").normal(
                    0, c["noise_std_codes"], size=values.shape
                )
                values = np.clip(np.rint(values + noise), 0, 255).astype("u1")
            rgb.append(values)
        info = dict(
            clock_hz=CLOCK,
            end_tick=now,
            start_tick=min(t["tick"] for t in raw_samples),
            rows=schedule,
            samples=raw_samples,
            exposure_gain=gains,
            history_pixels=used,
            geometry="Current center-lens depth and owner, diagnostic only.",
        )
        return Frame(raw, guide.depth_m, guide.instance, guide.normals, linear), np.stack(rgb), info


def calibrate(sensor, plan):
    """Describe nominal optics separately from per-exposure sampling receipts."""
    cfg = plan["settings"]
    sensor.update(projection=cfg["projection"], sampling=plan["sampling"])
    if cfg["projection"] == "orthographic":
        sensor.pop("focal_px", None)
        sensor["ortho_width_m"] = cfg["ortho_width_m"]
        sensor["meters_per_pixel"] = cfg["ortho_width_m"] / sensor["size_px"][0]
    c = cfg.get("camera")
    if c is None:
        return {}, 0
    if any(c["radial"]):
        sensor["distortion"] = dict(
            model="sensor-to-ray radial scale 1 + k1*r^2 + k2*r^4",
            coefficients=c["radial"],
        )
    if c["temporal_aa"]:
        sensor["sampling"] = "jitter and per-eye causal reprojection"
    timing = dict(
        optics=c,
        optical_clock_hz=CLOCK,
        readout_ticks=c["rolling_ticks"],
        exposure_window_ticks=c["shutter_ticks"] + c["rolling_ticks"],
        first_exposure="instantaneous without an observed prefix",
    )
    return timing, c["shutter_ticks"]
