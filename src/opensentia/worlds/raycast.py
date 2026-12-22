"""Batched pinhole rays against actual transformed rigid-body solids.

Each convex mesh uses its compiled vertex and face buffers. Shape-local
intersection tests avoid any dependence on a display or GPU.
"""

import numpy as np


def _ray_box(offset, directions, half):
    near = np.zeros(len(directions))
    far = np.full(len(directions), np.inf)
    for dx, component, h in zip(offset, directions.T, half, strict=True):
        zero = component == 0
        safe = np.where(zero, 1, component)
        t0, t1 = (dx - h) / safe, (dx + h) / safe
        near = np.maximum(near, np.where(zero, 0, np.minimum(t0, t1)))
        far = np.minimum(
            far, np.where(zero, np.inf if abs(dx) <= h else -np.inf, np.maximum(t0, t1))
        )
    return np.where(near > far, np.inf, np.where(near == 0, far, near))


def _ray_sphere(delta, directions, r):
    projection = directions @ delta
    disc = projection**2 + r * r - delta @ delta
    span = np.sqrt(np.maximum(0, disc))
    hit = np.where(projection > span, projection - span, projection + span)
    return np.where((disc >= 0) & (hit > 0), hit, np.inf)


def reference_hits(engine, origin, vectors, isolate=None):
    depth = np.full(len(vectors), np.inf)
    ids = np.zeros(len(vectors), dtype=np.int32)
    for index, key in enumerate(engine.names[2:], 2):
        body = engine.world.objects[key]
        if not body.visible or (isolate is not None and key != isolate):
            continue
        for solid in body.asset.solids:
            offset = engine.positions[key] + solid.center - origin
            distance = (
                _ray_sphere(offset, vectors, solid.size[0])
                if solid.shape == "sphere"
                else _ray_box(offset, vectors, solid.size)
            )
            nearer = distance < depth
            depth[nearer] = distance[nearer]
            ids[nearer] = index
    return depth, ids


def _ellipsoid(origin, rays, axes):
    scaled = rays / axes
    norm = np.linalg.norm(scaled, axis=1)
    return _ray_sphere(-origin / axes, scaled / norm[:, None], 1) / norm


def _axial(origin, rays, r, half, rounded):
    vx, vy, vz = rays.T
    x, y, z = origin
    a = vx**2 + vy**2
    b = vx * x + vy * y
    disc = b * b - a * (x * x + y * y - r * r)
    span = np.sqrt(np.maximum(0, disc))
    side = np.full(len(rays), np.inf)
    for sign in (-1, 1):
        t = (-b + sign * span) / np.where(a == 0, 1, a)
        valid = (a > 0) & (disc >= 0) & (t > 0) & (np.abs(z + t * vz) <= half)
        side = np.where(valid, np.minimum(t, side), side)
    for sign in (-1, 1):
        if rounded:
            cap = _ray_sphere(np.array([0.0, 0.0, sign * half]) - origin, rays, r)
        else:
            t = (sign * half - z) / np.where(vz == 0, 1, vz)
            cap = np.where(
                (vz != 0) & (t > 0) & ((x + t * vx) ** 2 + (y + t * vy) ** 2 <= r * r), t, np.inf
            )
        side = np.minimum(side, cap)
    return side


def mesh_planes(model, index):
    start, n = model.mesh_vertadr[index], model.mesh_vertnum[index]
    vertices = model.mesh_vert[start : start + n].astype(np.float64)
    start, n = model.mesh_faceadr[index], model.mesh_facenum[index]
    faces = vertices[model.mesh_face[start : start + n]]
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    signs = np.sign(((faces[:, 0] - vertices.mean(axis=0)) * normals).sum(axis=1))
    normals *= signs[:, None]
    # Planes span all compiled vertices even after single precision rounding.
    offsets = (vertices @ normals.T).max(axis=0)
    return normals, offsets


def _convex(origin, rays, normals, offsets):
    remaining = offsets - normals @ origin
    d = rays @ normals.T
    distances = remaining / np.where(d == 0, 1, d)
    entry = np.where(d < 0, distances, -np.inf).max(axis=1)
    exit_ = np.where(d > 0, distances, np.inf).min(axis=1)
    valid = (entry <= exit_) & (exit_ > 0) & ~((d == 0) & (remaining < 0)).any(axis=1)
    return np.where(valid, np.where(entry > 0, entry, exit_), np.inf)


def cast(mj, model, data, origin, vectors, meshes, selection=None, *, include_hidden=False):
    geom = mj.mjtGeom
    depth = np.full(len(vectors), np.inf)
    ids = np.full(len(vectors), -1, dtype=np.int32)
    for i in range(model.ngeom):
        if (model.geom_group[i] == 5 and not include_hidden) or (
            selection is not None and not selection[i]
        ):
            continue
        kind = model.geom_type[i]
        center = data.geom_xpos[i]
        axes = data.geom_xmat[i].reshape(3, 3)
        delta = center - origin
        if kind == geom.mjGEOM_PLANE:
            divisor = vectors @ axes[:, 2]
            level = delta @ axes[:, 2]
            distances = np.divide(
                level, divisor, out=np.full_like(divisor, np.inf), where=divisor < 0
            )
            nearer = (distances > 0) & (distances < depth)
            depth[nearer] = distances[nearer]
            ids[nearer] = i
            continue
        bound = model.geom_rbound[i] + 1e-7
        min_dist = delta @ delta - bound * bound
        if min_dist > 0:
            candidates = np.flatnonzero(vectors @ delta >= np.sqrt(min_dist))
        else:
            candidates = np.arange(len(vectors))
        if not len(candidates):
            continue
        local = -delta @ axes
        rays = vectors[candidates] @ axes
        size = model.geom_size[i]
        if kind == geom.mjGEOM_BOX:
            distances = _ray_box(-local, rays, size)
        elif kind == geom.mjGEOM_SPHERE:
            distances = _ray_sphere(-local, rays, size[0])
        elif kind == geom.mjGEOM_ELLIPSOID:
            distances = _ellipsoid(local, rays, size)
        elif kind in (geom.mjGEOM_CYLINDER, geom.mjGEOM_CAPSULE):
            distances = _axial(local, rays, size[0], size[1], kind == geom.mjGEOM_CAPSULE)
        elif kind == geom.mjGEOM_MESH:
            index = int(model.geom_dataid[i])
            if index not in meshes:
                meshes[index] = mesh_planes(model, index)
            distances = _convex(local, rays, *meshes[index])
        else:
            raise ValueError("Unhandled procedural solid.")
        nearer = distances < depth[candidates]
        visible = candidates[nearer]
        depth[visible] = distances[nearer]
        ids[visible] = i
    return ids, depth
