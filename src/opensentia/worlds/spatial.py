"""Metric geometry for author-side constraints and initial penetration checks."""

import itertools
import math

import numpy as np

from ..errors import require
from ..geometry.rotation import matrix, rotation


def _parts(engine, key):
    for solid in engine.world.objects[key].asset.solids:
        if solid.internal:
            continue
        state = engine.state(key, link=solid.link)
        basis = matrix(state.orientation)
        center = state.position + basis @ solid.center
        yield solid, center, basis @ rotation(solid.angles)


def bounds(engine, key):
    """World axis-aligned enclosing box, using each part's exact support function."""
    extremes = []
    for solid, center, rot in _parts(engine, key):
        if solid.shape == "mesh":
            points = center + np.asarray(solid.vertices) @ rot.T
            extremes.extend([points.min(axis=0), points.max(axis=0)])
            continue
        if solid.shape == "sphere":
            extent = solid.size[0]
        elif solid.shape == "box":
            extent = abs(rot) @ solid.size
        elif solid.shape == "ellipsoid":
            extent = np.linalg.norm(rot * solid.size, axis=1)
        else:
            radius, half = solid.size
            radial = np.linalg.norm(rot[:, :2], axis=1) if solid.shape == "cylinder" else 1.0
            extent = radius * radial + half * abs(rot[:, 2])
        extremes.extend([center - extent, center + extent])
    return np.min(extremes, axis=0), np.max(extremes, axis=0)


def _orthogonal(a, pa, b, pb):
    """Signed distance between axis-aligned boxes and/or spheres."""
    residual = abs(pa - pb)
    radius = 0.0
    for solid in (a, b):
        if solid.shape == "sphere":
            radius += solid.size[0]
        elif solid.shape == "box":
            residual = residual - solid.size
        else:
            raise ValueError("Reference distance requires axis-aligned primitives.")
    return np.linalg.norm(np.maximum(residual, 0)) + min(0, residual.max()) - radius


def clearance(engine, a, b):
    require(
        a in engine.world.objects
        and a != b
        and (b in engine.world.objects or (b == "floor" and engine.world.floor_z_m is not None)),
        "pair",
        "Select distinct bodies or an existing floor.",
        "UNKNOWN_OBJECT",
    )
    if b == "floor":
        return float(bounds(engine, a)[0][2] - engine.world.floor_z_m)
    if engine.world.backend == "reference":
        return float(
            min(
                _orthogonal(x, p, y, q)
                for x, p, _ in _parts(engine, a)
                for y, q, _ in _parts(engine, b)
            )
        )
    return engine.surface_distance(a, b)


def inside(engine, a, b):
    """Full sphere inside an actual cavity, including the virtual open rim."""
    body, container = engine.world.objects[a], engine.world.objects[b]
    require(
        body.kind == "sphere"
        and container.kind in ("cup", "bowl", "bottle", "lidded-box", "drawer"),
        "inside",
        "Choose a sphere and a supported cavity.",
        "UNSUPPORTED_RELATION",
    )
    state = engine.state(b, link="moving" if container.kind == "drawer" else "base")
    local = matrix(state.orientation).T @ np.subtract(engine.state(a).position, state.position)
    radius = body.parameters["radius_m"]
    asset = container.asset
    z0 = asset.sites["interior"][2]
    z1 = asset.sites["rim"][2]
    margin = [local[2] - z0 - radius, z1 - local[2] - radius, clearance(engine, a, b)]
    p = container.parameters
    if "interior_width" in asset.apertures:
        margin.extend(
            [
                asset.apertures["interior_width"] / 2 - abs(local[0]) - radius,
                asset.apertures["interior_depth"] / 2 - abs(local[1]) - radius,
            ]
        )
    else:
        # Reject the exterior even when the nearest wall distance is positive.
        base = asset.apertures["base_diameter"] / 2
        top = asset.apertures["clear_diameter"] / 2
        levels = [z0, 0.57 * z1, 0.76 * z1, z1] if container.kind == "bottle" else [z0, z1]
        widths = [base, base, top, top] if container.kind == "bottle" else [base, top]
        limit = np.interp(local[2], levels, widths)
        normals = np.arange(p["segments"]) * 2 * math.pi / p["segments"]
        radial = local[0] * np.cos(normals) + local[1] * np.sin(normals)
        margin.append(limit - radial.max() - radius)
    return float(min(margin))


def support(engine, a, b, site="top", *, tolerance=0.001, edge=0.0):
    """Geometric horizontal support. The force detector is a separate check."""
    low, high = bounds(engine, a)
    if b == "floor":
        require(engine.world.floor_z_m is not None, "floor", "Enable a ground plane.")
        return float(tolerance - abs(low[2] - engine.world.floor_z_m))
    obj = engine.world.objects[b]
    state = engine.state(b)
    require(
        np.allclose(matrix(state.orientation), np.eye(3), atol=1e-8)
        and (site == "top" or site in obj.asset.sites),
        "site",
        "Use an axis-aligned horizontal support site.",
        "UNSUPPORTED_RELATION",
    )
    point = np.asarray(state.position) + obj.asset.sites[site] if site in obj.asset.sites else None
    candidates = []
    for solid, center, rot in _parts(engine, b):
        if solid.shape != "box" or not np.allclose(rot, np.eye(3)):
            continue
        level = center[2] + solid.size[2]
        if point is not None and abs(level - point[2]) > 1e-7:
            continue
        half = np.array(solid.size[:2])
        gap = tolerance - abs(low[2] - level)
        lateral = (
            min(np.min(low[:2] - (center[:2] - half)), np.min((center[:2] + half) - high[:2]))
            - edge
        )
        candidates.append(min(gap, lateral))
    require(candidates, "site", "Select an actual horizontal box surface.", "UNSUPPORTED_RELATION")
    return float(max(candidates))


def penetrations(engine, *, tolerance=0.001, include_fixed=False):
    keys = [key for key, obj in engine.world.objects.items() if obj.contact]
    if engine.world.floor_z_m is not None:
        keys.append("floor")
    pairs = []

    def fixed(key):
        return key == "floor" or engine.world.objects[key].mobility == "fixed"

    for a, b in itertools.combinations(keys, 2):
        if not include_fixed and fixed(a) and fixed(b):
            continue
        gap = clearance(engine, a, b)
        if gap < -tolerance:
            pairs.append(dict(pair=[a, b], gap_m=gap))
    return pairs
