"""Data-only glTF and GLB for local triangle assets."""

import struct

import numpy as np

from ..storage import decode
from .color import to_srgb
from .resources import check
from .textures import Bitmap

DTYPE = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def allowed(item, keys):
    check(
        type(item) is dict and item.keys() <= set(keys.split()) | {"name", "extras"},
        "Remove unsupported glTF features or bake them into triangles.",
    )


def at(seq, key):
    check(type(key) is int and 0 <= key < len(seq))
    return seq[key]


def _unpack(data):
    if not data.startswith(b"glTF"):
        return decode(data), None
    _, ver, total = struct.unpack_from("<4sII", data)
    check(ver == 2 and total == len(data))
    chunks = []
    i = 12
    while i < total:
        size, kind = struct.unpack_from("<I4s", data, i)
        i += 8
        check(size % 4 == 0 and i + size <= total)
        chunks.append((kind, data[i : i + size]))
        i += size
    check([k for k, _ in chunks] in ([b"JSON"], [b"JSON", b"BIN\x00"]))
    return decode(chunks[0][1]), chunks[1][1] if len(chunks) == 2 else None


class Reader:
    def __init__(self, resources):
        self.resources = resources
        self.d, blob = _unpack(resources.raw)
        d = self.d
        allowed(
            d,
            "asset scene scenes nodes meshes buffers bufferViews accessors materials textures images samplers animations",
        )
        check(d["asset"]["version"] == "2.0")
        self.materials = {}
        self.buffers = []
        for i, item in enumerate(d["buffers"]):
            allowed(item, "uri byteLength")
            data = (
                resources.resource(item["uri"], "bin")
                if "uri" in item
                else blob
                if i == 0
                else None
            )
            length = item["byteLength"]
            check(
                data is not None and type(length) is int and 0 < length <= len(data) <= length + 3
            )
            self.buffers.append(data[:length])

    def view(self, index):
        v = at(self.d["bufferViews"], index)
        allowed(v, "buffer byteOffset byteLength byteStride target")
        data = at(self.buffers, v["buffer"])
        start = v.get("byteOffset", 0)
        size = v["byteLength"]
        check(
            type(start) is int
            and type(size) is int
            and start >= 0
            and size > 0
            and start + size <= len(data)
        )
        return memoryview(data)[start : start + size], v.get("byteStride")

    def accessor(self, index, kind, *, indices=False):
        a = at(self.d["accessors"], index)
        allowed(a, "bufferView byteOffset count componentType type min max normalized")
        check(a["type"] == kind)
        normalized = a.get("normalized", False)
        code = a["componentType"]
        check(
            (not normalized and code in ((5121, 5123, 5125) if indices else (5126,)))
            or (not indices and normalized and kind == "VEC2" and code in (5121, 5123))
        )
        view, stride = self.view(a["bufferView"])
        count, width, dtype = a["count"], WIDTH[kind], np.dtype(DTYPE[code])
        off = a.get("byteOffset", 0)
        size = width * dtype.itemsize
        if stride is None:
            stride = size
        check(
            type(count) is int
            and 0 < count <= self.resources.limit.triangles * 3
            and type(off) is int
            and off >= 0
            and off % dtype.itemsize == 0
            and type(stride) is int
            and size <= stride <= 252
            and stride % dtype.itemsize == 0
            and off + (count - 1) * stride + size <= len(view)
        )
        array = np.ndarray((count, width), dtype, view, off, (stride, dtype.itemsize))
        check(np.isfinite(array).all())
        return array.astype(float) / np.iinfo(dtype).max if normalized else array.copy()

    def texture(self, entry):
        allowed(entry, "index texCoord scale strength")
        check(entry.get("texCoord", 0) == 0, "Only UV set zero is supported.")
        tex = at(self.d["textures"], entry["index"])
        allowed(tex, "sampler source")
        s = at(self.d["samplers"], tex["sampler"]) if "sampler" in tex else {}
        allowed(s, "wrapS wrapT magFilter minFilter")
        wraps = {10497: "repeat", 33071: "clamp", 33648: "mirror"}
        modes = {
            9728: "nearest",
            9729: "bilinear",
            9984: "nearest-mip",
            9985: "linear-mip",
            9986: "nearest-linear",
            9987: "trilinear",
        }
        check(s.get("magFilter", 9729) in (9728, 9729))
        options = dict(
            mode=modes[s.get("minFilter", 9987)],
            mag=modes[s.get("magFilter", 9729)],
            wrap=tuple(wraps[s.get(k, 10497)] for k in ("wrapS", "wrapT")),
        )
        spec = at(self.d["images"], tex["source"])
        allowed(spec, "mimeType uri bufferView")
        check(("uri" in spec) != ("bufferView" in spec))
        raw = (
            self.resources.resource(spec["uri"], "image")
            if "uri" in spec
            else self.view(spec["bufferView"])[0]
        )
        return self.resources.image(raw, spec.get("mimeType")), options

    def material(self, key):
        if key in self.materials:
            return self.materials[key]
        mat = at(self.d["materials"], key) if key is not None else {}
        allowed(
            mat,
            "pbrMetallicRoughness emissiveFactor emissiveTexture normalTexture occlusionTexture alphaMode alphaCutoff doubleSided",
        )
        props = mat.get("pbrMetallicRoughness", {})
        allowed(
            props,
            "baseColorFactor baseColorTexture metallicRoughnessTexture roughnessFactor metallicFactor",
        )
        rgba = np.asarray(props.get("baseColorFactor", [1, 1, 1, 1]), float)
        check(rgba.shape == (4,) and (rgba >= 0).all() and (rgba <= 1).all())
        mode = mat.get("alphaMode", "OPAQUE")
        check(mode in ("OPAQUE", "MASK", "BLEND") and type(mat.get("doubleSided", False)) is bool)
        maps = {}
        surface = dict(
            base_color=to_srgb(rgba[:3]).tolist(),
            metallic=props.get("metallicFactor", 1.0),
            roughness=props.get("roughnessFactor", 1.0),
            emissive=mat.get("emissiveFactor", [0.0, 0.0, 0.0]),
            double_sided=mat.get("doubleSided", False),
            alpha_mode=mode,
            cutoff=mat.get("alphaCutoff", 0.5),
            opacity=1.0 if mode == "OPAQUE" else float(rgba[3]),
            maps=maps,
        )
        for part, field, role in (
            (props, "baseColorTexture", "color"),
            (mat, "emissiveTexture", "emissive"),
            (mat, "normalTexture", "normal"),
            (mat, "occlusionTexture", "occlusion"),
            (props, "metallicRoughnessTexture", "roughness"),
        ):
            if field not in part:
                continue
            entry = part[field]
            pixels, options = self.texture(entry)
            if role == "color" and mode != "OPAQUE" and pixels.shape[2] == 4:
                maps["alpha"] = Bitmap(pixels[:, :, 3:4], "alpha", **options)
            if role == "roughness":
                maps["metallic"] = Bitmap(pixels[:, :, 2:3], "metallic", **options)
                pixels = pixels[:, :, 1:2]
            if role == "normal":
                surface["normal_scale"] = entry.get("scale", 1.0)
            if role == "occlusion":
                strength = entry.get("strength", 1.0)
                check(0 <= strength <= 1)
                pixels = np.rint(255 - strength * (255 - pixels[:, :, :1])).astype(np.uint8)
            maps[role] = Bitmap(pixels[:, :, :3], role, **options)
        self.materials[key] = surface
        return surface

    def primitive(self, item):
        allowed(item, "attributes indices mode material")
        check(item.get("mode", 4) == 4, "Export glTF TRIANGLES without morph targets or skins.")
        attr = item["attributes"]
        allowed(attr, "POSITION NORMAL TEXCOORD_0 TANGENT")
        p = self.accessor(attr["POSITION"], "VEC3")
        idx = (
            self.accessor(item["indices"], "SCALAR", indices=True).ravel()
            if "indices" in item
            else np.arange(len(p))
        )
        check(len(idx) % 3 == 0 and idx.max() < len(p))
        uv = self.accessor(attr["TEXCOORD_0"], "VEC2") if "TEXCOORD_0" in attr else None
        n = self.accessor(attr["NORMAL"], "VEC3") if "NORMAL" in attr else None
        surface = self.material(item.get("material"))
        check(uv is not None or not surface["maps"], "Textured primitives require UV coordinates.")
        if uv is not None:
            uv[:, 1] = 1 - uv[:, 1]
        tangent = self.accessor(attr["TANGENT"], "VEC4") if "TANGENT" in attr else []
        return dict(
            p=p,
            faces=idx.reshape(-1, 3),
            uv=uv if uv is not None else [],
            normals=n if n is not None else [],
            tangents=tangent,
            material=surface,
        )

    def convert(self):
        d = self.d
        scene = at(d["scenes"], d.get("scene", 0))
        allowed(scene, "nodes")
        nodes = []
        for item in d["nodes"]:
            allowed(item, "children mesh translation scale rotation matrix")
            check(
                "matrix" not in item
                or not set(item).intersection(("translation", "scale", "rotation"))
            )
            nodes.append(
                dict(
                    matrix=item.get("matrix"),
                    children=item.get("children", []),
                    mesh=item.get("mesh"),
                    translation=item.get("translation", [0, 0, 0]),
                    scale=item.get("scale", [1, 1, 1]),
                    rotation=item.get("rotation", [0, 0, 0, 1]),
                )
            )
        tracks = []
        check(len(d.get("animations", [])) <= 1, "Export at most one animation clip.")
        for clip in d.get("animations", []):
            allowed(clip, "channels samplers")
            for ch in clip["channels"]:
                allowed(ch, "sampler target")
                target = ch["target"]
                allowed(target, "node path")
                s = at(clip["samplers"], ch["sampler"])
                allowed(s, "input interpolation output")
                tracks.append(
                    dict(
                        node=target["node"],
                        path=target["path"],
                        mode=s.get("interpolation", "LINEAR"),
                        times=self.accessor(s["input"], "SCALAR").ravel().tolist(),
                        values=self.accessor(
                            s["output"], "VEC4" if target["path"] == "rotation" else "VEC3"
                        ).tolist(),
                    )
                )
        meshes = []
        for item in d["meshes"]:
            allowed(item, "primitives")
            meshes.append([self.primitive(a) for a in item["primitives"]])
        return dict(roots=scene["nodes"], nodes=nodes, meshes=meshes, tracks=tracks)
