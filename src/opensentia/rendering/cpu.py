"""Offline direct illumination of the first visible surface in linear color."""

import numpy as np

from ..geometry.color import to_linear, to_srgb
from ..geometry.intersect import cast, local_normals, unit
from ..geometry.vectors import local_rays
from .snapshot import Frame


def base_color(rgb, mode):
    x = to_linear(rgb)
    if mode == "pastel":
        return x * 0.74 + np.array([0.16, 0.115, 0.085])
    return x


def eye_sample(scene, req, eye, cfg):
    axes = req.rotation(eye)
    rays = local_rays(req.width, req.height, *req.intrinsics(eye))
    vectors = np.ascontiguousarray(rays @ axes.T)
    origin = req.origin(eye)
    if "camera" in cfg:
        from .optics import lens

        rays, origin = lens(req, cfg, eye, rays, origin, axes)
        vectors = np.ascontiguousarray(rays @ axes.T)
    ortho = cfg["projection"] == "orthographic"
    if ortho:
        from ..errors import require

        require(
            len(req.eyes) == 1,
            "eyes",
            "Use one physical eye for an orthographic projection.",
            "RENDER_CONFLICT",
        )
        step = cfg["ortho_width_m"] / req.width
        grid = (rays / rays[:, 1:2] - np.array([0, 1, 0])) * req.focal * step
        origin = origin + grid @ axes.T
        vectors = np.broadcast_to(axes[:, 1], vectors.shape)
    minimum = np.full(len(rays), 1e-8)
    remaining = np.ones(len(rays))
    composite = np.zeros_like(vectors)
    for layer in range(32):
        image, depth, owner, normal, dist, opacity = _layer(
            scene, req, cfg, origin, vectors, rays, ortho, step if ortho else None, minimum
        )
        if layer == 0:
            first = depth, owner, normal
        composite += image * (opacity * remaining)[:, None]
        remaining *= 1 - opacity
        if not (remaining > 1e-6).any():
            return composite, *first
        minimum = np.where(remaining > 1e-6, dist + 1e-8, np.inf)
    from ..errors import SentiaError

    raise SentiaError(
        "TRANSPARENCY_LIMIT", "layers", "Reduce the number of overlapping translucent surfaces."
    )


def _layer(scene, req, cfg, origin, vectors, rays, ortho, step, minimum):
    ids, dist, tri, opacity = cast(scene, origin, vectors, cfg=cfg, details=True, minimum=minimum)
    depth = dist if ortho else dist * rays[:, 1]
    owner = np.zeros(len(rays), dtype=np.int32)
    normal = np.zeros_like(vectors)
    image = np.broadcast_to(to_linear(scene.sky), vectors.shape).copy()
    hit = ids >= 0
    points = np.zeros_like(vectors)
    points[hit] = (origin[hit] if ortho else origin) + dist[hit, None] * vectors[hit]
    physical = "lighting" in cfg
    if physical:
        from ..geometry.materials import evaluate, material
        from .lighting import shade

        rough = np.zeros(len(rays))
        metal = np.zeros(len(rays))
        ao = np.ones(len(rays))
        glow = np.zeros_like(image)
        geom = np.zeros_like(image)
    for i, s in enumerate(scene.solids):
        mask = ids == i
        if not mask.any():
            continue
        local = np.asarray(s.axes).reshape(3, 3)
        p = (points[mask] - s.position) @ local
        owner[mask] = s.owner
        frame = None
        if s.kind == "triangles":
            from ..geometry.triangles import attributes

            n, frame = attributes(s, p, tri[mask], vectors[mask] @ local)
        else:
            n = local_normals(s, p)
        normal[mask] = n @ local.T
        if physical:
            geom[mask] = normal[mask]
            m = material(cfg, s)
            base = base_color(
                m["base_color"] if m["base_color"] is not None else s.rgb, cfg["color"]
            )
            footprint = np.full(len(p), step) if ortho else depth[mask] / req.focal
            image[mask], n, rough[mask], metal[mask], ao[mask], glow[mask] = evaluate(
                s, p, n, vectors[mask] @ local, footprint, m, base, frame=frame
            )
            normal[mask] = n @ local.T
        else:
            image[mask] = base_color(s.rgb, cfg["color"])
    if cfg["color"] == "silhouette":
        image[:] = np.where(owner[:, None] >= 2, 1.0, 0.0)
    if physical:
        if cfg["lights"]:
            image[hit] = shade(
                scene,
                cfg,
                points[hit],
                vectors[hit],
                geom[hit],
                normal[hit],
                image[hit],
                rough[hit],
                metal[hit],
                ao[hit],
                glow[hit],
            )
        else:
            image[hit] += glow[hit]
    elif cfg["lights"]:
        light = unit(np.array([-0.54, -0.64, 0.91]))
        facing = np.maximum(0, normal @ light)
        lit = facing > 0
        if cfg["shadows"] != "off" and lit.any():
            starts = points[lit] + normal[lit] * 1e-6
            occluder, _ = cast(scene, starts, np.broadcast_to(light, starts.shape), shadow=True)
            facing[lit] *= occluder < 0
        image[hit] *= (0.16 + 0.09 * normal[hit, 2] + 1.18 * facing[hit, None].ravel())[:, None]
    image *= scene.gain
    return image, depth, owner, normal, dist, opacity


def render(scene, request, cfg):
    shape = (len(request.eyes), request.height, request.width)
    samples = [eye_sample(scene, request, eye, cfg) for eye in request.eyes]
    image, depth, ids, normals = (
        np.stack(v).reshape(shape + extra)
        for v, extra in zip(zip(*samples, strict=True), [(3,), (), (), (3,)], strict=True)
    )
    rgb = to_srgb(image * 2.0 ** cfg["postprocess"]["exposure_ev"])
    return Frame(rgb, depth, ids, normals, image)
