"""Wavefront faces with independent position, UV and normal indices."""

from collections import defaultdict

import numpy as np

from .color import to_srgb
from .resources import check
from .textures import Bitmap


def _lines(raw):
    for line in raw.decode("utf-8-sig").splitlines():
        tokens = line.partition("#")[0].strip().split(maxsplit=1)
        if tokens:
            yield tokens[0], tokens[1] if len(tokens) > 1 else ""


def _color(text):
    a = np.asarray([float(x) for x in text.split()])
    check(a.shape == (3,) and (a >= 0).all() and (a <= 1).all())
    return a


def _materials(resources, filename):
    result = {}
    current = None
    prefix = filename.replace("\\", "/").rpartition("/")[0]
    for key, value in _lines(resources.resource(filename, "mtl")):
        if key == "newmtl":
            check(value and value not in result)
            result[value] = current = dict(base_color=[255, 255, 255], double_sided=True, maps={})
            continue
        check(current is not None, "Start each material with newmtl.")
        if key == "Kd":
            current["base_color"] = to_srgb(_color(value)).tolist()
        elif key == "Ke":
            current["emissive"] = _color(value).tolist()
        elif key in ("Pr", "Pm"):
            current["roughness" if key == "Pr" else "metallic"] = float(value)
        elif key == "Ns":
            check(float(value) >= 0)
            current["roughness"] = (2 / (2 + float(value))) ** 0.5
        elif key in ("d", "Tr"):
            current["opacity"] = float(value) if key == "d" else 1 - float(value)
            current["alpha_mode"] = "BLEND" if current["opacity"] < 1 else "OPAQUE"
        elif key in ("map_Kd", "map_Ke", "norm", "map_Pr", "map_Pm", "map_d"):
            check(not value.startswith("-"), "Bake texture options before OBJ import.")
            uri = prefix + "/" + value if prefix else value
            data = resources.image(resources.resource(uri, "image"))
            role = {
                "map_Kd": "color",
                "map_Ke": "emissive",
                "norm": "normal",
                "map_Pr": "roughness",
                "map_Pm": "metallic",
                "map_d": "alpha",
            }[key]
            if role == "alpha":
                current["alpha_mode"] = "BLEND"
            current["maps"][role] = Bitmap(
                data[:, :, : 3 if role in ("normal", "color", "emissive") else 1], role
            )
        elif key in ("Ka", "Ks", "Ni", "illum", "Tf"):
            resources.notes.add(f"MTL {key} is not used by the metallic workflow.")
        else:
            check(False, "Unsupported MTL directive. Bake complex materials to glTF first.")
    return result


def _index(value, seq):
    n = int(value)
    check(n != 0 and -len(seq) <= n <= len(seq), "OBJ index outside its declared array.")
    return n - 1 if n > 0 else len(seq) + n


def _triangles(poly, positions):
    # A fan is valid for convex planar polygons. A concave fan can fill holes.
    if len(poly) > 3:
        points = np.asarray([positions[k[0]] for k in poly])
        edges = np.roll(points, -1, axis=0) - points
        normals = np.cross(edges, np.roll(edges, -1, axis=0))
        normal = normals.sum(axis=0)
        check(
            np.linalg.norm(normal) > 0
            and (normals @ normal >= 0).all()
            and np.max(np.abs((points - points[0]) @ normal)) < 1e-6 * np.linalg.norm(normal),
            "Triangulate concave or nonplanar faces before import.",
        )
    for i in range(1, len(poly) - 1):
        yield (poly[0], poly[i], poly[i + 1])


def convert(resources):
    points, uv, normals = [], [], []
    groups = defaultdict(list)
    library = {None: dict(base_color=[220, 220, 220], double_sided=True, maps={})}
    slot = None
    count = 0
    for key, value in _lines(resources.raw):
        if key in ("v", "vt", "vn"):
            data = tuple(float(x) for x in value.split())
            check(
                len(data) == (2 if key == "vt" else 3),
                "Use XYZ positions, UV texture coordinates and XYZ normals.",
            )
            {"v": points, "vt": uv, "vn": normals}[key].append(data)
        elif key == "mtllib":
            items = _materials(resources, value)
            check(library.keys().isdisjoint(items))
            library.update(items)
        elif key == "usemtl":
            slot = value
        elif key == "f":
            polygon = []
            for ref in value.split():
                parts = ref.split("/")
                check(len(parts) <= 3)
                a, b, c = (parts + ["", ""])[:3]
                polygon.append(
                    (
                        _index(a, points),
                        _index(b, uv) if b else None,
                        _index(c, normals) if c else None,
                    )
                )
            count += len(polygon) - 2
            check(
                len(polygon) >= 3 and count <= resources.limit.triangles,
                "Check OBJ faces and triangle budget.",
            )
            groups[slot].extend(_triangles(polygon, points))
        else:
            check(key in ("o", "g", "s"), "Only OBJ polygon surfaces are supported.")
    meshes = []
    for slot, faces in groups.items():
        check(slot in library, "Restore the referenced material library.")
        ids = {}
        indices = [[ids.setdefault(k, len(ids)) for k in tri] for tri in faces]
        pos, tex, norm = zip(*ids, strict=True)
        for seq in (tex, norm):
            check(
                all(k is None for k in seq) or all(k is not None for k in seq),
                "Use consistent attributes within a material.",
            )
        meshes.append(
            dict(
                p=[points[j] for j in pos],
                faces=indices,
                uv=[uv[j] for j in tex] if tex[0] is not None else [],
                normals=[normals[j] for j in norm] if norm[0] is not None else [],
                tangents=[],
                material=library[slot],
            )
        )
    node = dict(
        children=[],
        mesh=0,
        translation=[0, 0, 0],
        rotation=[0, 0, 0, 1],
        scale=[1, 1, 1],
        matrix=None,
    )
    return dict(roots=[0], nodes=[node], meshes=[meshes], tracks=[])
