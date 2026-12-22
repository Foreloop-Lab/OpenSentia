"""One import per source. Instances share object-space meshes and decoded image resources."""

import struct
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image

from ..errors import SentiaError
from ..specs import number, vector
from ..storage import canonical, decode, sha
from ..version import SCHEMAS
from . import gltf, wavefront
from .materials import DEFAULT
from .resources import ImportLimits, Resources, check
from .rotation import matrix
from .scene import Solid
from .textures import _metadata
from .vectors import unit

Y_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


@dataclass(frozen=True, slots=True)
class Surface(Solid):
    uv: tuple = ()
    normals: tuple = ()
    tangents: tuple = ()
    double_sided: bool = True
    part: int = 0


def _rows(values):
    return tuple(map(tuple, values.tolist()))


def _value(track, t):
    times = track["times"]
    j = int(np.searchsorted(times, t, side="right"))
    a = np.asarray(track["values"][max(0, j - 1)], float)
    if j in (0, len(times)) or track["mode"] == "STEP":
        return a
    b = np.asarray(track["values"][j], float)
    f = (t - times[j - 1]) / (times[j] - times[j - 1])
    if track["path"] != "rotation":
        return a + (b - a) * f
    a, b = unit(a), unit(b)
    if a @ b < 0:
        b = -b
    angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
    if angle < 1e-6:
        return unit(a + (b - a) * f)
    return (np.sin(angle * (1 - f)) * a + np.sin(angle * f) * b) / np.sin(angle)


def _graph(data, limits):
    nodes = data["nodes"]
    check(0 < len(nodes) <= 512 and data["roots"] and data["meshes"])
    seen = set()
    triangles = 0

    def walk(index):
        nonlocal triangles
        n = gltf.at(nodes, index)
        check(index not in seen, "Use a forest without repeated or cyclic nodes.")
        seen.add(index)
        vector(n["translation"], "translation", 3, -1e6, 1e6)
        scale = vector(n["scale"], "scale", 3, -1e6, 1e6)
        check(all(abs(x) > 1e-9 for x in scale))
        check(abs(np.linalg.norm(vector(n["rotation"], "rotation", 4)) - 1) < 1e-4)
        if n["matrix"] is not None:
            a = np.array(vector(n["matrix"], "matrix", 16, -1e6, 1e6)).reshape(4, 4).T
            check(np.allclose(a[3], [0, 0, 0, 1]) and abs(np.linalg.det(a[:3, :3])) > 1e-12)
        if n["mesh"] is not None:
            parts = gltf.at(data["meshes"], n["mesh"])
            check(parts)
            triangles += sum(len(item["faces"]) for item in parts)
        for child in n["children"]:
            walk(child)

    for root in data["roots"]:
        walk(root)
    check(0 < triangles <= limits.triangles, "Check the selected scene and triangle budget.")
    channels = set()
    for track in data["tracks"]:
        key = track["node"], track["path"]
        check(
            key not in channels
            and key[0] in seen
            and key[1] in ("translation", "rotation", "scale")
            and nodes[key[0]]["matrix"] is None
            and track["mode"] in ("STEP", "LINEAR")
        )
        channels.add(key)
        times = track["times"]
        check(
            len(times) == len(track["values"]) > 0 and times[0] >= 0 and np.all(np.diff(times) > 0)
        )
        if key[1] == "rotation":
            check(np.all(np.abs(np.linalg.norm(track["values"], axis=1) - 1) < 1e-4))
        if key[1] == "scale":
            check(np.all(np.asarray(track["values"]) > 0), "Use positive animated scales.")
    return triangles


def _part(item, linear, offset, index):
    points = np.asarray(item["p"], float)
    faces = np.asarray(item["faces"])
    check(
        points.ndim == 2
        and points.shape[1] == 3
        and len(points) >= 3
        and np.isfinite(points).all()
        and faces.ndim == 2
        and faces.shape[1] == 3
        and faces.dtype.kind in "iu"
        and faces.min() >= 0
        and faces.max() < len(points)
    )
    vertices = points @ linear.T + offset
    check(np.isfinite(vertices).all() and np.max(np.abs(vertices)) <= 1e6)
    sign = np.sign(np.linalg.det(linear))
    check(sign != 0, "Use a nonsingular node transform.")
    if sign < 0:
        faces = faces[:, ::-1]
    a, b, c = vertices[faces].transpose(1, 0, 2)
    check(
        np.all(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-17),
        "Remove degenerate triangles.",
    )
    uv, normals, tangents = (), (), ()
    for key, n in (("normals", 3), ("uv", 2), ("tangents", 4)):
        if not len(item[key]):
            continue
        values = np.asarray(item[key], float)
        check(values.shape == (len(points), n) and np.isfinite(values).all())
        if key == "normals":
            check(np.min(np.linalg.norm(values, axis=1)) > 1e-10)
            normals = _rows(unit(values @ np.linalg.inv(linear)))
        elif key == "uv":
            uv = _rows(values)
        else:
            check(np.all(abs(values[:, 3]) == 1))
            tangents = _rows(np.column_stack((unit(values[:, :3] @ linear.T), sign * values[:, 3])))
    mat = dict(deepcopy(DEFAULT), alpha_mode="OPAQUE", cutoff=0.5, double_sided=True)
    mat.update(item["material"])
    for key in ("roughness", "metallic", "cutoff", "opacity"):
        number(mat[key], key, 0, 1)
    vector(mat["emissive"], "emissive", 3, 0, 1e4)
    number(mat["normal_scale"], "normal_scale", 0, 100)
    check(uv or not mat["maps"], "Textured geometry needs UV coordinates.")
    return Surface(
        "triangles",
        0,
        (0.0, 0.0, 0.0),
        tuple(np.eye(3).flat),
        tuple(np.max(np.abs(vertices), axis=0).tolist()),
        tuple(mat["base_color"]),
        _rows(vertices),
        _rows(faces),
        uv=uv,
        normals=normals,
        tangents=tangents,
        double_sided=mat["double_sided"],
        part=index,
    ), mat


def _compose(data, basis, offset, time_s):
    nodes = [dict(n) for n in data["nodes"]]
    for t in data["tracks"]:
        nodes[t["node"]][t["path"]] = _value(t, time_s)
    result = []

    def walk(i, axes, origin):
        node = nodes[i]
        if node["matrix"] is None:
            center = origin + axes @ node["translation"]
            linear = (
                axes
                @ matrix(np.roll(unit(np.asarray(node["rotation"], float)), 1))
                @ np.diag(node["scale"])
            )
        else:
            transform = np.asarray(node["matrix"]).reshape(4, 4).T
            center = origin + axes @ transform[:3, 3]
            linear = axes @ transform[:3, :3]
        if node["mesh"] is not None:
            for part in data["meshes"][node["mesh"]]:
                result.append(_part(part, linear, center, len(result)))
        for child in node["children"]:
            walk(child, linear, center)

    for root in data["roots"]:
        walk(root, basis, offset)
    return tuple(result)


class MeshAsset:
    """Normalized Z-up visual object with immutable geometry and an origin in metres."""

    def __init__(self, data, manifest, limits):
        total = _graph(data, limits)
        self._basis = (Y_UP if manifest["up"] == "Y" else np.eye(3)) * manifest["scale"]
        first = _compose(data, self._basis, np.zeros(3), 0.0)
        v = np.concatenate([s.vertices for s, _ in first])
        lo, hi = v.min(axis=0), v.max(axis=0)
        origin = manifest["origin"]
        if origin in ("center", "base"):
            offset = (lo + hi) / 2
            if origin == "base":
                offset[2] = lo[2]
        elif origin == "source":
            offset = np.zeros(3)
        else:
            offset = np.asarray(vector(origin, "origin", 3, -1e6, 1e6))
        self._offset = -offset
        self._data = data if data["tracks"] else None
        self._static = _compose(data, self._basis, -offset, 0.0) if np.any(offset) else first
        self._manifest = dict(
            deepcopy(manifest),
            triangles=total,
            primitives=len(first),
            animated=bool(data["tracks"]),
            bounds_m=[(lo - offset).tolist(), (hi - offset).tolist()],
            origin_m=offset.tolist(),
            channels=sorted({k for _, m in first for k in m["maps"]}),
        )
        self._digest = sha(canonical(self._manifest))

    @property
    def digest(self):
        """Content identity of the normalized asset and its import settings."""
        return self._digest

    @property
    def manifest(self):
        """Return an independent copy of the source, license, import metadata and digest."""
        return decode(canonical(dict(self._manifest, sha256=self.digest)))

    @property
    def vertices(self):
        """Return concatenated rest vertices in local metres."""
        return np.concatenate([s.vertices for s, m in self._static])

    @property
    def animated(self):
        """Whether the asset has a time-dependent scene representation."""
        return self._data is not None

    def parts_at(self, time_s):
        """Share immutable meshes and pixel storage, detach editable material metadata."""
        return tuple((s, deepcopy(m)) for s, m in self._parts_at(time_s))

    def _parts_at(self, time_s):
        return (
            _compose(self._data, self._basis, self._offset, time_s)
            if self.animated and time_s
            else self._static
        )

    def mass_properties(self, *, mass_kg=None, density_kg_m3=600.0):
        """Return volume (m³), density (kg/m³), mass (kg), local center (m) and central inertia (kg·m²).

        The static mesh must be closed and consistently wound. Integration assumes
        uniform density and disjoint solids without self-intersections. An explicit
        mass sets the density. This query leaves the dynamics unchanged.
        """
        from .collision import mass_properties

        return mass_properties(self, mass_kg=mass_kg, density_kg_m3=density_kg_m3)

    @cached_property
    def _uniform_centroid(self):
        """Cache both a rest-space volume centroid and an unavailable measurement."""
        if self.animated:
            return None, "animated_mesh"
        try:
            return tuple(self.mass_properties()["center_of_mass_m"]), None
        except SentiaError as exc:
            if exc.details["code"] != "INVALID_VOLUME":
                raise
            return None, exc.details["remedy"]

    def surfaces(self, anchor, time_s):
        """Yield mesh and detached material pairs at time_s in seconds, placed at the anchor pose."""
        for surface, material in self._bound_surfaces(anchor, time_s):
            yield surface, deepcopy(material)

    def _bound_surfaces(self, anchor, time_s):
        for s, material in self._parts_at(time_s):
            yield (
                replace(s, owner=anchor.owner, position=anchor.position, axes=anchor.axes),
                material,
            )

    @classmethod
    def load(
        cls,
        path,
        *,
        source="Local file",
        license_name="Unspecified - local use",
        scale=1.0,
        up=None,
        origin="center",
        limits=None,
        filter_override=None,
    ):
        """Read local files once. OBJ defaults to Z up. glTF defaults to Y up."""
        path = Path(path)
        kind = path.suffix.lower().lstrip(".")
        check(kind in ("gltf", "glb", "obj"), "Choose glTF, GLB or Wavefront OBJ.")
        check(
            _metadata(source) and _metadata(license_name),
            "Supply short source and license labels without paths.",
        )
        number(scale, "scale", 1e-9, 1e6)
        up = up or ("Z" if kind == "obj" else "Y")
        check(up in ("Y", "Z"), "Choose Y or Z as the up axis.")
        limits = limits or ImportLimits()
        try:
            resources = Resources(path, limits)
            data = (
                wavefront.convert(resources) if kind == "obj" else gltf.Reader(resources).convert()
            )
            if filter_override is not None:
                check(
                    filter_override in ("bilinear", "nearest", "trilinear"),
                    "Choose a supported filter override.",
                )
                for mesh in data["meshes"]:
                    for part in mesh:
                        for tex in part["material"]["maps"].values():
                            tex.mode = filter_override
                            tex.mag = "nearest" if filter_override == "nearest" else "bilinear"
            manifest = dict(
                filter_override=filter_override,
                schema=SCHEMAS["mesh"],
                format=kind,
                source=source,
                license=license_name,
                resources=resources.digests,
                source_bytes=resources.bytes,
                image_sizes=[[a.shape[1], a.shape[0]] for _, a in resources.images.values()],
                notes=sorted(resources.notes),
                up=up,
                scale=float(scale),
                origin=origin,
            )
            result = cls(data, manifest, limits)
            result._file = path.absolute()
            result._import_limits = limits
            return result
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RecursionError,
            OverflowError,
            AttributeError,
            Image.DecompressionBombError,
            struct.error,
            np.linalg.LinAlgError,
        ) as exc:
            raise SentiaError(
                "ASSET_INVALID",
                "asset",
                "Check the local resource files, geometry and material fields.",
                error=type(exc).__name__,
            ) from exc
