"""Explicit body-local collision geometry. All lengths are metres."""

import math
from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..specs import normalize_fields, number, vector
from .parts import ZERO, Asset


@dataclass(frozen=True, slots=True)
class Collider:
    """Full box dimensions, sphere radius, or radius and axial length for capsules."""

    kind: str
    size: tuple = ()
    center: tuple = ZERO
    angles_rad: tuple = ZERO
    vertices: tuple = ()

    def __post_init__(self):
        normalize_fields(self)
        dims = {
            "sphere": 1,
            "box": 3,
            "capsule": 2,
            "cylinder": 2,
            "ellipsoid": 3,
            "hull": 0,
            "prism": 0,
        }
        require(self.kind in dims, "collider", "Select a supported collision primitive.")
        for key in ("center", "angles_rad"):
            object.__setattr__(self, key, vector(getattr(self, key), key))
        object.__setattr__(self, "size", vector(self.size, "size", dims[self.kind], 1e-7, 1e4))
        if self.kind in ("hull", "prism"):
            require(4 <= len(self.vertices) <= 65536, "hull", "Use 4 to 65536 hull points.")
            points = tuple(vector(p, "vertex") for p in self.vertices)
            require(
                np.linalg.matrix_rank(np.asarray(points) - points[0]) == 3,
                "hull",
                "Provide a three-dimensional solid.",
            )
            object.__setattr__(self, "vertices", points)
        else:
            require(not self.vertices, "vertices", "Use vertices only on hulls.")

    def append(self, asset):
        """Append this local shape and pose to a compound collision asset in place."""
        options = dict(angles=self.angles_rad)
        if self.kind in ("hull", "prism"):
            # MuJoCo integrates the compiled convex mesh. Do not infer mass from its box.
            asset.add("mesh", self.center, (), None, vertices=self.vertices, **options)
        elif self.kind in ("box", "ellipsoid"):
            getattr(asset, self.kind)(self.center, self.size, **options)
        else:
            getattr(asset, self.kind)(self.center, *self.size, **options)

    @classmethod
    def capsule(cls, start, end, radius):
        """Create a capsule from two distinct end-cap centers and a radius, in body-local metres."""
        a, b = np.asarray(vector(start, "start")), np.asarray(vector(end, "end"))
        axis = b - a
        length = float(np.linalg.norm(axis))
        require(length > 1e-7, "capsule", "Select two distinct endpoint centers.")
        x, y, z = axis
        angles = (0.0, math.atan2(math.hypot(x, y), z), math.atan2(y, x))
        return cls("capsule", (radius, length), tuple(((a + b) * 0.5).tolist()), angles)


def compound(body):
    parts = Asset("compound", {}, body.density_kg_m3, body.rgb)
    for collider in body.colliders:
        collider.append(parts)
    return parts


def _support(points):
    """Keep extreme points in a deterministic set of directions for a compact hull."""
    points = np.unique(points, axis=0)
    if len(points) > 200:
        t = np.arange(192)
        z = (t + 0.5) / 96 - 1
        r = np.sqrt(1 - z * z)
        angle = t * math.pi * (3 - math.sqrt(5))
        directions = np.vstack(
            [np.eye(3), -np.eye(3), np.column_stack((r * np.cos(angle), r * np.sin(angle), z))]
        )
        selected = set()
        for chunk in np.array_split(directions, 12):
            selected.update((points @ chunk.T).argmax(axis=0).tolist())
        points = points[sorted(selected)]
    return Collider("hull", vertices=points.tolist())


def fit_hulls(asset, segments=1, *, adaptive=True) -> tuple[Collider, ...]:
    """Approximate a static rest mesh with adjacent convex sections along its major axis."""
    number(segments, "segments", 1, 64, integer=True)
    require(not asset.animated, "collision", "Author a fixed collision model for animation.")
    p = asset.vertices
    if segments == 1:
        return (_support(p),)
    centered = p - p.mean(axis=0)
    axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
    axis *= np.sign(axis[np.argmax(np.abs(axis))])
    x = p @ axis
    require(type(adaptive) is bool, "adaptive", "Use a boolean.")
    cuts = (
        _adaptive_cuts(p, x, segments) if adaptive else np.linspace(x.min(), x.max(), segments + 1)
    )
    sections = [p[(x >= lo) & (x <= hi)] for lo, hi in zip(cuts, cuts[1:], strict=False)]
    # Clip crossing edges to avoid gaps at internal section boundaries.
    for surface, _ in asset._parts_at(0):
        v = np.asarray(surface.vertices)
        f = np.asarray(surface.faces)
        a, b = v[f.ravel()], v[np.roll(f, -1, axis=1).ravel()]
        u, w = a @ axis, b @ axis
        for i, cut in enumerate(cuts[1:-1]):
            inside = (np.minimum(u, w) <= cut) & (np.maximum(u, w) >= cut) & (u != w)
            alpha = ((cut - u[inside]) / (w[inside] - u[inside]))[:, None]
            edge = a[inside] + alpha * (b[inside] - a[inside])
            for j in (i, i + 1):
                sections[j] = np.concatenate((sections[j], edge))
    return tuple(_support(s) for s in sections)


def static_surface(asset, *, thickness_m) -> tuple[Collider, ...]:
    """A one-sided, finite backing for small static triangle surfaces."""
    number(thickness_m, "thickness_m", 1e-5, 10.0)
    require(
        not asset.animated and asset.manifest["triangles"] <= 2048,
        "surface",
        "Use a static collision mesh with at most 2048 triangles.",
    )
    parts = []
    for s, _ in asset._parts_at(0):
        for t in np.asarray(s.vertices)[np.asarray(s.faces)]:
            normal = np.cross(t[1] - t[0], t[2] - t[0])
            other = t - normal * thickness_m / np.linalg.norm(normal)
            parts.append(Collider("prism", vertices=np.vstack((t, other)).tolist()))
    return tuple(parts)


def validate_mass(body):
    number(body.density_kg_m3, "density_kg_m3", 1e-8, 1e8)
    if body.mass_kg is not None:
        number(body.mass_kg, "mass_kg", 1e-10, 1e9)
    if body.center_of_mass_m is not None:
        object.__setattr__(
            body, "center_of_mass_m", vector(body.center_of_mass_m, "center_of_mass_m")
        )
    if body.inertia_kg_m2 is not None:
        tensor = tuple(vector(row, "inertia_kg_m2", 3, -1e10, 1e10) for row in body.inertia_kg_m2)
        a = np.asarray(tensor)
        require(
            a.shape == (3, 3) and np.allclose(a, a.T, rtol=1e-8, atol=1e-14),
            "inertia_kg_m2",
            "Supply a symmetric 3 by 3 tensor about the center of mass.",
        )
        x, y, z = np.linalg.eigvalsh(a)
        require(
            x > 0 and x + y >= z * (1 - 1e-10),
            "inertia_kg_m2",
            "Principal moments must be positive and obey the triangle inequalities.",
        )
        object.__setattr__(body, "inertia_kg_m2", tensor)
    if body.mobility != "free":
        require(
            not body.has_inertial_override,
            "mass",
            "Specify inertial overrides for a free body only.",
        )


def _adaptive_cuts(points, x, count):
    """Place more sections where the sampled cross-section bends or changes radius."""
    u = np.linspace(float(x.min()), float(x.max()), max(32, count * 6) + 1)
    index = np.clip(np.searchsorted(u, x, side="right") - 1, 0, len(u) - 2)
    centers = []
    for i in np.unique(index):
        section = points[index == i]
        centers.append(
            [
                x[index == i].mean(),
                *((section.min(0) + section.max(0)) * 0.5),
                0.5 * np.linalg.norm(np.ptp(section, axis=0)),
            ]
        )
    if len(centers) < 5:
        return np.linspace(u[0], u[-1], count + 1)
    samples = np.asarray(centers).T
    center = np.array([np.interp(u, samples[0], row) for row in samples[1:]])
    center = (center[:, 2:] + 2 * center[:, 1:-1] + center[:, :-2]) * 0.25
    bend = np.linalg.norm(np.diff(center, 2, axis=1), axis=0)
    weights = 1 + np.minimum(2.0, np.pad(bend, (1, 2), mode="edge") / (u[1] - u[0]))
    arc = np.r_[0.0, np.cumsum(weights)]
    return np.interp(np.linspace(0, arc[-1], count + 1), arc, u)


def _closed(triangles):
    _, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    f = index.reshape(-1, 3)
    edges = np.stack([f.ravel(), np.roll(f, -1, axis=1).ravel()], axis=1)
    unique, n = np.unique(edges, axis=0, return_counts=True)
    return (
        np.all(n == 1)
        and np.all(unique[:, 0] != unique[:, 1])
        and np.array_equal(np.unique(edges[:, ::-1], axis=0), unique)
    )


def mass_properties(asset, *, mass_kg=None, density_kg_m3=600.0):
    """Signed tetrahedron moments for consistently wound closed homogeneous solids."""
    require(not asset.animated, "mesh", "Measure a static rest mesh.", "INVALID_VOLUME")
    number(density_kg_m3, "density_kg_m3", 1e-8, 1e8)
    parts = [np.asarray(s.vertices, float)[np.asarray(s.faces)] for s, _ in asset._parts_at(0)]
    triangles = np.concatenate(parts)
    separate = all(_closed(part) for part in parts)
    require(
        separate or _closed(triangles),
        "mesh",
        "Supply a closed, consistently wound triangle surface or explicit inertia.",
        "INVALID_VOLUME",
    )
    ref = triangles.mean((0, 1))
    a = triangles - ref
    volume = np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])) / 6
    if separate and len(parts) > 1:
        sums = np.add.reduceat(volume, np.cumsum([0] + [len(q) for q in parts[:-1]]))
        require(
            (sums > 0).all() or (sums < 0).all(),
            "mesh",
            "Orient all shells consistently.",
            "INVALID_VOLUME",
        )
    total = float(volume.sum())
    require(abs(total) > 1e-14, "volume", "Supply nonzero volume.", "INVALID_VOLUME")
    weights = volume / total
    b = a.sum(1)
    center = weights @ b / 4
    second = (b.T @ (weights[:, None] * b) + np.einsum("n,nki,nkj->ij", weights, a, a)) / 20
    cov = second - np.outer(center, center)
    require(
        np.min(np.linalg.eigvalsh(cov)) > 0,
        "mesh",
        "Supply a nondegenerate solid.",
        "INVALID_VOLUME",
    )
    mass = abs(total) * density_kg_m3 if mass_kg is None else number(mass_kg, "mass_kg", 1e-10, 1e9)
    inertia = mass * (np.eye(3) * np.trace(cov) - cov)
    return dict(
        volume_m3=abs(total),
        density_kg_m3=mass / abs(total),
        mass_kg=mass,
        center_of_mass_m=(center + ref).tolist(),
        inertia_kg_m2=inertia.tolist(),
        assumption="Uniform solid without self-intersections or overlapping shells.",
    )
