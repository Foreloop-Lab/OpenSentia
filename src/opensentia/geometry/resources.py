"""Local asset boundary. No network, parent references or link traversal."""

import base64
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image

from ..errors import require
from ..storage import sha


@dataclass(frozen=True)
class ImportLimits:
    """Per-import bounds on source bytes, texture edge length in pixels, total pixels and triangles."""

    bytes: int = 128 * 1024**2
    texture_edge: int = 8192
    pixels: int = 64 * 1024**2
    triangles: int = 250000

    def __post_init__(self):
        require(
            all(type(v) is int and v > 0 for v in vars(self).values()),
            "limits",
            "Use positive integer import limits.",
        )


def check(ok, hint="Check geometry, indices and the supported asset subset."):
    require(ok, "asset", hint, "ASSET_INVALID")


class Resources:
    def __init__(self, path, limits):
        self.root = path.parent.resolve(strict=True)
        self.limit = limits
        self.bytes = self.pixels = 0
        self.digests = []
        self.cache = {}
        self.images = {}
        self.notes = set()
        self.raw = self._read(path)

    def _read(self, path):
        check(
            path.is_file()
            and not path.is_symlink()
            and path.resolve(strict=True).is_relative_to(self.root),
            "Restore a regular file inside the selected asset directory.",
        )
        check(
            path.stat().st_size <= self.limit.bytes - self.bytes,
            "Asset exceeds the configured byte budget.",
        )
        data = path.read_bytes()
        self.bytes += len(data)
        check(self.bytes <= self.limit.bytes, "Asset exceeds the configured byte budget.")
        self.digests.append(sha(data))
        return data

    def resource(self, uri, kind):
        check(isinstance(uri, str))
        if uri.startswith("data:"):
            header, content = uri.split(",", 1)
            check(
                header
                in (
                    {"data:application/octet-stream;base64", "data:application/gltf-buffer;base64"}
                    if kind == "bin"
                    else {"data:image/jpeg;base64", "data:image/png;base64"}
                )
            )
            return base64.b64decode(content, validate=True)
        uri = unquote(uri, errors="strict").replace("\\", "/")
        extensions = {"bin": {".bin"}, "image": {".jpg", ".jpeg", ".png"}, "mtl": {".mtl"}}
        parts = uri.split("/")
        check(
            all(
                p
                and p not in (".", "..")
                and p.isprintable()
                and p == p.strip()
                and not p.endswith(".")
                and not re.search(r'[:?#*<>"|]', p)
                and not re.fullmatch(r"(?i)(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", p)
                for p in parts
            )
            and Path(parts[-1]).suffix.lower() in extensions[kind],
            "Use an ordinary relative resource path within the asset directory.",
        )
        path = self.root
        for part in parts:
            path = path / part
            check(
                not path.is_symlink()
                and not getattr(path, "is_junction", lambda: False)()
                and path.resolve().is_relative_to(self.root),
                "Links and directory escapes are not supported.",
            )
        if path not in self.cache:
            self.cache[path] = self._read(path)
        return self.cache[path]

    def image(self, raw, mime=None):
        digest = sha(raw)
        if digest not in self.images:
            with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as im:
                check(
                    max(im.size) <= self.limit.texture_edge
                    and not getattr(im, "is_animated", False),
                    "Use a single image inside the texture resolution limit.",
                )
                self.pixels += im.width * im.height
                check(
                    self.pixels <= self.limit.pixels,
                    "Decoded textures exceed the configured pixel budget.",
                )
                check(im.mode in ("L", "LA", "RGB", "RGBA", "P"), "Use an 8-bit image.")
                mode = "RGBA" if "A" in im.mode or "transparency" in im.info else "RGB"
                pixels = np.asarray(im.convert(mode))
                self.images[digest] = (im.get_format_mimetype(), pixels)
        actual, pixels = self.images[digest]
        check(mime in (None, actual), "The declared image type does not match the bytes.")
        return pixels
