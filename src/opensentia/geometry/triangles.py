"""Object-local acceleration shared across eyes, exposures and rigid instances."""

from functools import lru_cache

import numpy as np

from .vectors import dot, unit


@lru_cache(maxsize=16)
def _tree(vertices, faces):
    triangles = np.asarray(vertices)[np.asarray(faces)]
    lo = triangles.min(axis=1) - 1e-10
    hi = triangles.max(axis=1) + 1e-10
    centers = (lo + hi) * 0.5
    boxes = []
    children = []
    leaves = []

    def split(index):
        node = len(children)
        lower, upper = lo[index].min(axis=0), hi[index].max(axis=0)
        boxes.append((lower, upper))
        children.append(None)
        if len(index) <= 8:
            children[node] = (-1, len(leaves))
            leaves.append(np.pad(index, (0, 8 - len(index)), constant_values=-1))
        else:
            axis = np.argmax(upper - lower)
            n = len(index) // 2
            order = index[np.argpartition(centers[index, axis], n)]
            children[node] = (split(order[:n]), split(order[n:]))
        return node

    split(np.arange(len(faces)))
    return triangles, np.asarray(boxes), np.asarray(children), np.asarray(leaves)


def _alpha(mat, s, idx, u, v):
    from .textures import sample

    opacity = mat["opacity"]
    tex = mat["maps"].get("alpha")
    if tex is None:
        return np.full(len(idx), opacity)
    coords = np.asarray(s.uv)[np.asarray(s.faces)[idx]]
    uv = (1 - u - v)[:, None] * coords[:, 0] + u[:, None] * coords[:, 1] + v[:, None] * coords[:, 2]
    return opacity * sample(tex, "alpha", uv, mat["filter"], 0)[:, 0]


def hit(s, p, v, mat, minimum):
    tri, boxes, children, leaves = _tree(s.vertices, s.faces)
    count = len(v)
    p = np.broadcast_to(p, v.shape)
    best = np.full(count, np.inf)
    face = np.full(count, -1, np.int32)
    alpha = np.ones(count)
    inv = np.divide(1.0, v, out=np.full_like(v, 1e30), where=np.abs(v) > 1e-30)
    for start in range(0, count, 4096):
        rays = np.arange(start, min(start + 4096, count))
        nodes = np.zeros(len(rays), np.int32)
        while len(rays):
            limits = (boxes[nodes] - p[rays, None, :]) * inv[rays, None, :]
            near = np.maximum(np.minimum(limits[:, 0], limits[:, 1]).max(axis=1), minimum[rays])
            far = np.minimum(np.maximum(limits[:, 0], limits[:, 1]).min(axis=1), best[rays])
            keep = near <= far
            rays = rays[keep]
            branch = children[nodes[keep]]
            leaf = branch[:, 0] < 0
            if leaf.any():
                ids = leaves[branch[leaf, 1]].ravel()
                ok = ids >= 0
                i = np.repeat(rays[leaf], 8)[ok]
                ids = ids[ok]
                a, b, c = tri[ids].transpose(1, 0, 2)
                e, f = b - a, c - a
                h = np.cross(v[i], f)
                det = dot(e, h)
                good = (np.abs(det) if s.double_sided else det) > 1e-16
                det = np.where(good, det, 1.0)
                r = p[i] - a
                q = np.cross(r, e)
                u = dot(h, r) / det
                w = dot(q, v[i]) / det
                t = dot(q, f) / det
                good &= (
                    (u >= -1e-9)
                    & (w >= -1e-9)
                    & (u + w <= 1 + 1e-9)
                    & (t > minimum[i])
                    & (t < best[i])
                )
                if good.any():
                    rid, fi, d = i[good], ids[good], t[good]
                    coverage = None
                    if mat and mat.get("alpha_mode", "OPAQUE") != "OPAQUE":
                        coverage = _alpha(mat, s, fi, u[good], w[good])
                        mask = mat["alpha_mode"] == "MASK"
                        passed = coverage >= mat["cutoff"] if mask else coverage > 0
                        rid, fi, d = rid[passed], fi[passed], d[passed]
                        coverage = None if mask else coverage[passed]
                    np.minimum.at(best, rid, d)
                    take = d == best[rid]
                    face[rid[take]] = fi[take]
                    if coverage is not None:
                        alpha[rid[take]] = coverage[take]
            nodes = branch[~leaf].ravel()
            rays = np.repeat(rays[~leaf], 2)
    return best, face, alpha


def tangent(a, b, c, uv, n):
    du = uv[:, 1] - uv[:, 0]
    dv = uv[:, 2] - uv[:, 0]
    det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
    e, f = b - a, c - a
    t = (e * dv[:, 1, None] - f * du[:, 1, None]) * np.sign(det)[:, None]
    ref = np.where((abs(n[:, 0]) > 0.8)[:, None], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    t = np.where((abs(det) < 1e-14)[:, None], ref, t)
    t = unit(t - dot(t, n)[:, None] * n)
    hand = np.where(dot(np.cross(e, f), n) * det < 0, -1.0, 1.0)
    return t, hand, np.sqrt(np.linalg.norm(np.cross(e, f), axis=1) / np.maximum(abs(det), 1e-12))


def attributes(s, p, indices, view):
    ids = np.asarray(s.faces)[indices]
    a, b, c = np.asarray(s.vertices)[ids].transpose(1, 0, 2)
    e, f = b - a, c - a
    g = np.cross(e, f)
    mag = dot(g, g)
    u = dot(np.cross(p - a, f), g) / mag
    v = dot(np.cross(e, p - a), g) / mag
    weights = np.stack((1 - u - v, u, v), axis=1)

    def mix(values):
        return (np.asarray(values)[ids] * weights[:, :, None]).sum(axis=1)

    n = unit(mix(s.normals)) if s.normals else unit(g)
    frame = None
    if s.uv:
        uv = mix(s.uv)
        t, hand, extent = tangent(a, b, c, np.asarray(s.uv)[ids], n)
        if s.tangents:
            supplied = mix(s.tangents)
            t = unit(supplied[:, :3] - dot(supplied[:, :3], n)[:, None] * n)
            hand = np.sign(supplied[:, 3])
        frame = (uv, t, np.cross(n, t) * hand[:, None], extent)
    if s.double_sided:
        back = dot(n, view) > 0
        n[back] *= -1
        if frame:
            frame[2][back] *= -1
    return n, frame
