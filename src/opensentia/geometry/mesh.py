"""Tessellate exposed solids for raster and offline transport, never for physics."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .materials import tangent_frame
from .scene import IDENTITY
from .vectors import dot, unit


@dataclass(frozen=True)
class Mesh:
    positions: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    tangent: np.ndarray
    triangles: np.ndarray
    handedness: np.ndarray | None = None

    def world(self, solid):
        r = np.asarray(solid.axes).reshape(3, 3)
        return Mesh(
            self.positions @ r.T + solid.position,
            self.normals @ r.T,
            self.uv,
            self.tangent @ r.T,
            self.triangles,
            self.handedness,
        )


def geometry_key(s):
    return replace(s, owner=0, position=(0.0, 0.0, 0.0), axes=IDENTITY, rgb=(0, 0, 0), material=0)


def triangles(s, segments=48):
    return _create(geometry_key(s), segments)


def _quads(shape):
    rows, cols = shape
    idx = np.arange(rows * cols).reshape(rows, cols)
    a = idx[:-1, :-1].ravel()
    return np.concatenate(
        [np.column_stack([a, a + 1, a + cols]), np.column_stack([a + 1, a + cols + 1, a + cols])]
    )


def _round(s, segments):
    capsule = s.kind == "capsule"
    h = s.size[1] if capsule else 0
    scale = np.asarray(s.size) if s.kind == "ellipsoid" else np.repeat(s.size[0], 3)
    theta = np.linspace(-np.pi, np.pi, segments + 1)
    angle = np.linspace(-np.pi / 2, np.pi / 2, segments // 2 + 1)
    if capsule:
        angle = np.insert(angle, segments // 4, 0.0)
    t, a = np.meshgrid(theta, angle)
    d = np.column_stack(
        [(np.cos(t) * np.cos(a)).ravel(), (np.sin(t) * np.cos(a)).ravel(), np.sin(a).ravel()]
    )
    p = d * scale
    if capsule:
        p[:, 2] += np.repeat(np.where(np.arange(len(angle)) < len(angle) // 2, -h, h), len(theta))
    n = unit(d / scale)
    uv, tan, _, _ = tangent_frame(s, p, n)
    uv[:, 0] = (t.ravel() / np.pi + 1) * 0.5
    return Mesh(p, n, uv, tan, _quads(t.shape))


def _cylinder(s, segments):
    r, h = s.size[:2]
    angle = np.linspace(-np.pi, np.pi, segments + 1)
    rows = []
    faces = []
    for side in (-1, 1):
        x = np.cos(angle)
        y = np.sin(angle)
        p = np.column_stack([r * x, r * y, np.full_like(x, h * side)])
        n = np.column_stack([x, y, np.zeros_like(x)])
        uv = np.column_stack([angle / (2 * np.pi) + 0.5, np.full_like(x, (side + 1) / 2)])
        t = np.column_stack([-y, x, np.zeros_like(x)])
        rows.append(np.column_stack([p, n, uv, t]))
    faces.extend(_quads((2, segments + 1)))
    for index, side in enumerate((-1, 1)):
        p = np.vstack([[0, 0, h * side], rows[index][:, :3]])
        n = np.broadcast_to([0.0, 0.0, float(side)], p.shape)
        uv, t, _, _ = tangent_frame(s, p, n)
        offset = sum(map(len, rows))
        rows.append(np.column_stack([p, n, uv, t]))
        faces.extend([offset, offset + i + 1, offset + i + 2] for i in range(segments))
    a = np.vstack(rows)
    return Mesh(a[:, :3], a[:, 3:6], a[:, 6:8], a[:, 8:], np.asarray(faces))


def _flat(s):
    if s.kind == "mesh":
        p = np.asarray(s.vertices)[np.asarray(s.faces)]
    else:
        vertices = []
        for axis in [2] if s.kind == "plane" else [0, 1, 2]:
            for sign in [1] if s.kind == "plane" else [-1, 1]:
                size = np.asarray([50.0, 50.0, 0.0] if s.kind == "plane" else s.size)
                center = np.eye(3)[axis] * sign
                u = np.eye(3)[(axis + 1) % 3]
                v = np.cross(center, u)
                a, b, c, d = (
                    size * (center + u * i + v * j) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                )
                vertices.extend([[a, b, c], [a, c, d]])
        p = np.array(vertices)
    n = unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    if s.kind != "plane":
        n *= np.where(dot(p.mean(axis=1) - p.mean(axis=(0, 1)), n) >= 0, 1.0, -1.0)[:, None]
    p = p.reshape(-1, 3)
    n = np.repeat(n, 3, axis=0)
    uv, t, _, _ = tangent_frame(s, p, n)
    return Mesh(p, n, uv, t, np.arange(len(p)).reshape(-1, 3))


@lru_cache(maxsize=96)
def _create(s, segments):
    if s.kind == "triangles":
        index = np.asarray(s.faces)
        p = np.asarray(s.vertices)[index].reshape(-1, 3)
        faces = np.arange(len(p)).reshape(-1, 3)
        a, b, c = p[faces].transpose(1, 0, 2)
        n = (
            np.asarray(s.normals)[index].reshape(-1, 3)
            if s.normals
            else np.repeat(unit(np.cross(b - a, c - a)), 3, axis=0)
        )
        uv = np.asarray(s.uv)[index].reshape(-1, 2) if s.uv else np.zeros((len(p), 2))
        from .triangles import tangent

        if s.tangents:
            raw = np.asarray(s.tangents)[index].reshape(-1, 4)
            directions, sign = raw[:, :3], raw[:, 3]
        else:
            directions, sign, _ = tangent(
                *(np.repeat(arr, 3, axis=0) for arr in (a, b, c)),
                np.repeat(uv[faces], 3, axis=0),
                n,
            )
        sign.flags.writeable = False
        m = Mesh(p, n, uv, directions, faces, sign)
    elif s.kind in ("sphere", "ellipsoid", "capsule"):
        m = _round(s, segments)
    elif s.kind == "cylinder":
        m = _cylinder(s, segments)
    elif s.kind in ("mesh", "box", "plane"):
        m = _flat(s)
    else:
        raise ValueError("No mesh for this solid.")
    faces = m.triangles.copy()
    a, b, c = m.positions[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    reverse = dot(normal, m.normals[faces[:, 0]]) < 0
    faces[reverse] = faces[reverse, ::-1]
    faces = faces[np.linalg.norm(normal, axis=1) > 1e-14].astype(np.int32)
    for x in (m.positions, m.normals, m.uv, m.tangent, faces):
        x.flags.writeable = False
    return replace(m, triangles=faces)
