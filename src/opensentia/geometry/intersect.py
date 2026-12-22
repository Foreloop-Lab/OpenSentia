"""CPU ray intersections for one immutable exposure and its shadow rays."""

from functools import lru_cache

import numpy as np

from .vectors import dot, unit


def _ball(p, v, r):
    a = dot(v, v)
    b = dot(p, v)
    d = b * b - a * (dot(p, p) - r * r)
    s = np.sqrt(np.maximum(0, d))
    t = np.where(-b > s, -b - s, -b + s) / a
    return np.where((t > 0) & (d >= 0), t, np.inf)


@lru_cache(maxsize=64)
def planes(vertices, faces):
    vertices = np.asarray(vertices)
    tris = vertices[np.asarray(faces)]
    normals = unit(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]))
    normals *= np.sign(dot(tris[:, 0] - vertices.mean(axis=0), normals))[:, None]
    return normals, (vertices @ normals.T).max(axis=0)


def _slabs(p, v, size, mesh=False):
    zero = np.abs(v) < 1e-15
    denominator = np.where(zero, 1, v)
    first = (size - p) / denominator
    last = first if mesh else (-size - p) / denominator
    inside = p <= size if mesh else np.abs(p) <= size
    near = np.where(zero, -np.inf, np.where(v < 0, first, -np.inf if mesh else last)).max(axis=1)
    far = np.where(
        zero, np.where(inside, np.inf, -np.inf), np.where(v > 0, first, np.inf if mesh else last)
    ).min(axis=1)
    return np.where((near <= far) & (far > 0), np.where(near > 0, near, far), np.inf)


def distance(s, p, v):
    size = np.asarray(s.size)
    if s.kind == "plane":
        return np.divide(-p[..., 2], v[:, 2], out=np.full(len(v), np.inf), where=v[:, 2] < -1e-12)
    if s.kind == "sphere":
        return _ball(p, v, size[0])
    if s.kind == "ellipsoid":
        return _ball(p / size, v / size, 1.0)
    if s.kind == "box":
        return _slabs(p, v, size)
    if s.kind == "mesh":
        normals, limit = planes(s.vertices, s.faces)
        return _slabs(p @ normals.T, v @ normals.T, limit, True)
    if s.kind not in ("capsule", "cylinder"):
        raise ValueError("Unsupported visual solid.")
    r, h = size[:2]
    a = dot(v[:, :2], v[:, :2])
    b = dot(p[..., :2], v[:, :2])
    d = b * b - a * (dot(p[..., :2], p[..., :2]) - r * r)
    best = np.full(len(v), np.inf)
    for side in (-1, 1):
        t = (-b + side * np.sqrt(np.maximum(0, d))) / np.where(a > 0, a, 1)
        valid = (a > 0) & (d >= 0) & (t > 0) & (np.abs(p[..., 2] + t * v[:, 2]) <= h)
        best = np.minimum(best, np.where(valid, t, np.inf))
        if s.kind == "capsule":
            cap = _ball(p - np.array([0, 0, side * h]), v, r)
        else:
            t = (side * h - p[..., 2]) / np.where(v[:, 2] == 0, 1, v[:, 2])
            xy = p[..., :2] + v[:, :2] * t[:, None]
            cap = np.where((v[:, 2] != 0) & (t > 0) & (dot(xy, xy) <= r * r), t, np.inf)
        best = np.minimum(best, cap)
    return best


def cast(
    scene, origin, vectors, *, limit=np.inf, shadow=False, cfg=None, details=False, minimum=1e-8
):
    minimum = np.broadcast_to(minimum, (len(vectors),))
    faces = np.full(len(vectors), -1, np.int32)
    opacity = np.ones(len(vectors))

    depth = np.broadcast_to(limit, (len(vectors),)).copy().astype(float)
    ids = np.full(len(vectors), -1, dtype=np.int32)
    for i, s in enumerate(scene.solids):
        delta = np.asarray(s.position) - origin
        if s.kind == "plane":
            use = np.arange(len(vectors))
        else:
            bound = np.linalg.norm(s.size) + 1e-6
            if s.kind == "capsule":
                bound = s.size[0] + s.size[1] + 1e-6
            if s.kind == "mesh":
                bound = np.linalg.norm(s.vertices, axis=1).max() + 1e-6
            near = dot(delta, delta) - bound * bound
            along = vectors @ delta if delta.ndim == 1 else dot(delta, vectors)
            use = np.flatnonzero(
                ((near <= 0) | (along >= np.sqrt(np.maximum(0, near))))
                & ((ids < 0) if shadow else True)
            )
        if not len(use):
            continue
        axes = np.asarray(s.axes).reshape(3, 3)
        p = -(delta if delta.ndim == 1 else delta[use]) @ axes
        if s.kind == "triangles":
            from .triangles import hit

            m = cfg["materials"][s.material] if cfg and cfg["materials"] else None
            t, tri, alpha = hit(s, p, vectors[use] @ axes, m, minimum[use])
        else:
            t = distance(s, p, vectors[use] @ axes)
        closer = (t > minimum[use]) & (t < depth[use])
        target = use[closer]
        depth[target] = t[closer]
        ids[target] = i
        if s.kind == "triangles":
            faces[target] = tri[closer]
            opacity[target] = alpha[closer]
        else:
            opacity[target] = 1.0
    return (ids, depth, faces, opacity) if details else (ids, depth)


def local_normals(s, p):
    if s.kind == "plane":
        return np.broadcast_to((0.0, 0.0, 1.0), p.shape).copy()
    if s.kind == "box":
        axis = np.argmax(np.abs(p) / s.size, axis=1)
        return np.eye(3)[axis] * np.sign(p)
    if s.kind == "mesh":
        normals, limit = planes(s.vertices, s.faces)
        return normals[np.argmax(p @ normals.T - limit, axis=1)]
    if s.kind == "sphere":
        return unit(p)
    if s.kind == "ellipsoid":
        return unit(p / np.square(s.size))
    q = p.copy()
    q[:, 2] -= np.clip(p[:, 2], -s.size[1], s.size[1])
    if s.kind == "cylinder":
        mask = np.abs(p[:, 2]) >= s.size[1] - 1e-8
        q[mask, :2] = 0
        q[mask, 2] = np.sign(p[mask, 2])
    return unit(q)
