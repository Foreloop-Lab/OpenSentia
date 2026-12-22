"""Offline original procedural surfaces and portable, self-contained local RGB maps."""

import base64
import binascii
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from ..errors import SentiaError, require
from ..specs import fields, number
from ..storage import canonical, sha
from ..version import PROCEDURAL_VERSION, SCHEMAS, check_version
from .vectors import unit

BUILTINS = {
    "marker": "color",
    "spot": "color",
    "weave": "color",
    "oak": "color",
    "slate": "color",
    "bands": "color",
    "brushed": "normal",
    "pits": "normal",
    "ribbed": "normal",
    "grain": "occlusion",
}
CHANNELS = ("color", "normal", "occlusion", "roughness", "metallic", "emissive")
SCHEMA = SCHEMAS["surface-rgb"]


def _identity(name, kind, data, source, license_name):
    return dict(
        schema=SCHEMA,
        name=name,
        role=kind,
        width=data.shape[1],
        height=data.shape[0],
        encoding="srgb" if kind in ("color", "emissive") else "linear-rgb",
        sha256=sha(data.tobytes()),
        source=source,
        license=license_name,
    )


def imported(path, role, source, license_name):
    """Decode locally, remove metadata and bind decoded pixels, not a mutable file path."""
    path = Path(path)
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size < 128 * 1024**2,
        "texture",
        "Select a regular local PNG or JPEG under 128 MiB.",
        "ASSET_INVALID",
    )
    try:
        with Image.open(path, formats=["PNG", "JPEG"]) as image:
            require(
                1 <= image.width <= 8192
                and 1 <= image.height <= 8192
                and image.mode in ("L", "RGB")
                and "transparency" not in image.info
                and not getattr(image, "is_animated", False),
                "texture",
                "Use a single 8-bit grayscale or RGB PNG up to 8192 pixels per side.",
                "ASSET_INVALID",
            )
            data = np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise SentiaError("ASSET_INVALID", "texture", "Supply a readable PNG.") from exc
    entry = dict(
        _identity("imported", role, data, source, license_name),
        rgb_base64=base64.b64encode(data.tobytes()).decode("ascii"),
    )
    validate(entry, role)
    return entry


def _metadata(text):
    return (
        isinstance(text, str)
        and text.isascii()
        and text.isprintable()
        and 0 < len(text.strip()) <= 160
        and not any(symbol in text for symbol in ("\\", "/", ":", "@"))
    )


def validate(value, role):
    require(
        role in CHANNELS, "texture.role", "Choose a supported texture channel.", "ASSET_INVALID"
    )
    if isinstance(value, str):
        require(
            BUILTINS.get(value) == role,
            "texture",
            "Match a built-in map to its channel.",
            "ASSET_INVALID",
            role=role,
        )
        data = procedural(value)
        return _identity(
            value,
            role,
            data,
            f"OpenSentia procedural version {PROCEDURAL_VERSION}",
            "Original local asset - distribution review pending",
        )
    if isinstance(value, dict):
        check_version(value.get("schema"), SCHEMA, "texture.schema", "ASSET_INVALID")
    fields(
        value,
        (
            "schema",
            "name",
            "role",
            "width",
            "height",
            "encoding",
            "source",
            "license",
            "sha256",
            "rgb_base64",
        ),
        "texture",
    )
    require(
        value["name"] == "imported"
        and value["role"] == role
        and value["encoding"] == ("srgb" if role in ("color", "emissive") else "linear-rgb")
        and _metadata(value["source"])
        and _metadata(value["license"]),
        "texture",
        "Declare the correct channel, short source and license labels without file paths.",
        "ASSET_INVALID",
    )
    size = 3
    for key in ("width", "height"):
        size *= number(value[key], "texture." + key, 1, 8192, integer=True)
    raw = value["rgb_base64"]
    require(
        isinstance(raw, str) and len(raw) == ((size + 2) // 3) * 4,
        "texture",
        "Restore the encoded RGB buffer.",
        "ASSET_INVALID",
    )
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SentiaError("ASSET_INVALID", "texture", "Restore the encoded RGB buffer.") from exc
    require(
        len(data) == size and sha(data) == value["sha256"],
        "texture.sha256",
        "Restore original pixels or register the new map.",
        "ASSET_MISMATCH",
    )
    return {k: v for k, v in value.items() if k != "rgb_base64"}


@lru_cache(maxsize=16)
def procedural(name):
    v, u = np.mgrid[0:128, 0:128]
    u = (u + 0.5) / 128
    v = 1 - (v + 0.5) / 128
    x, y = u * 2 * np.pi, v * 2 * np.pi
    rng = np.random.default_rng(527)
    noise = rng.normal(0, 1, u.shape)
    if name == "spot":
        # A spherical cap centered at local -Y. The two faint bands give a second rotation cue.
        m = np.zeros((*x.shape, 3)) + [74, 156, 183]
        m[(abs(v - 0.35) < 0.02) | (abs(v - 0.65) < 0.02)] = [191, 222, 209]
        m[np.cos((u - 0.25) * 2 * np.pi) * np.cos((v - 0.5) * np.pi) > np.cos(0.14)] = [244, 48, 25]
    elif name == "marker":
        m = np.zeros((*x.shape, 3)) + [249, 219, 137]
        m[(u < 0.15) | (abs(v - 0.5) < 0.055)] = [18, 45, 69]
        m[((u - 0.36) ** 2 + (v - 0.59) ** 2) < 0.015] = [214, 54, 29]
        m[(abs(v - 0.5) < 0.12) & (u > 0.54) & (u < 0.72)] = [23, 159, 135]
    elif name == "bands":
        m = np.where((((u + v) * 5) % 1 < 0.45)[..., None], [57, 62, 72], [236, 169, 33])
    elif name in ("pits", "brushed", "ribbed"):
        if name == "pits":
            a, b = 0.28 * noise, 0.28 * rng.normal(0, 1, x.shape)
        elif name == "ribbed":
            a, b = 0.44 * np.sin(10 * x), 0.18 * np.sin(8 * y)
        else:
            a, b = 0.04 * np.cos(24 * x), 0.40 * np.cos(22 * y + 0.4 * np.sin(x))
        m = (unit(np.stack([a, b, np.ones_like(x)], axis=-1)) * 0.5 + 0.5) * 255
    else:
        if name == "oak":
            tone = (
                0.87
                + 0.10 * np.cos(20 * y + 3 * np.sin(x) + np.cos(4 * x - 2 * y))
                + 0.04 * np.sin(3 * y + np.sin(x))
                + 0.022 * noise
            )
        elif name == "weave":
            tone = 0.82 + 0.12 * np.sin(12 * x) * np.cos(12 * y) + 0.04 * np.cos(28 * y)
        elif name == "grain":
            tone = 0.86 + 0.12 * np.sin(9 * x) * np.cos(12 * y) + 0.05 * noise
        else:
            tone = (
                0.78
                + 0.08 * np.sin(2 * x + np.sin(3 * y))
                + 0.065 * noise
                - 0.18 * ((v * 4 % 1 < 0.035) | (u * 3 % 1 < 0.035))
            )
        m = tone[..., None] * ([255, 214, 160] if name == "oak" else [255] * 3)
    out = np.clip(np.rint(m), 0, 255).astype(np.uint8)
    out.flags.writeable = False
    return out


def pixels(value):
    if isinstance(value, str):
        return procedural(value)
    return np.frombuffer(base64.b64decode(value["rgb_base64"], validate=True), np.uint8).reshape(
        value["height"], value["width"], 3
    )


class Bitmap:
    """Decoded local image, shared across instances and material slots."""

    def __init__(
        self, pixels, role, *, mode="trilinear", wrap=("repeat", "repeat"), mag="bilinear"
    ):
        data = pixels.tobytes()
        self.pixels = np.ndarray(pixels.shape, pixels.dtype, buffer=data)
        self.role = role
        self.wrap = tuple(wrap)
        self.mode, self.mag = mode, mag
        self.digest = sha(data)

    def __deepcopy__(self, memo):
        # Give queries independent metadata and lazy mip levels, never a cache reference.
        other = type(self).__new__(type(self))
        other.pixels = np.ndarray(self.pixels.shape, self.pixels.dtype, buffer=self.pixels.base)
        other.role, other.wrap = self.role, self.wrap
        other.mode, other.mag, other.digest = self.mode, self.mag, self.digest
        return other

    @cached_property
    def levels(self):
        return _levels(self.pixels, self.role)


def _levels(src, role):
    from .color import to_linear

    codes = np.arange(256, dtype=np.uint8)
    lut = (to_linear(codes) if role in ("color", "emissive") else codes / 255).astype("f4")
    im = lut[src]
    levels = [im]
    while max(im.shape[:2]) > 1:
        h, w = im.shape[:2]
        if h % 2 or w % 2:
            im = np.pad(im, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
        im = (im[::2, ::2] + im[::2, 1::2] + im[1::2, ::2] + im[1::2, 1::2]) * 0.25
        levels.append(im)
    for level in levels:
        level.flags.writeable = False
    return tuple(levels)


@lru_cache(maxsize=16)
def pyramid(encoded, role):
    from ..storage import decode

    return _levels(pixels(decode(encoded)), role)


def levels(value, role):
    return value.levels if isinstance(value, Bitmap) else pyramid(canonical(value), role)


def _address(indices, size, wrap):
    if wrap == "clamp":
        return np.clip(indices, 0, size - 1)
    if wrap == "mirror":
        index = indices % (size * 2)
        return np.minimum(index, 2 * size - 1 - index)
    return indices % size


def _lookup(level, uv, linear=True, wrap=("repeat", "repeat")):
    h, w = level.shape[:2]
    xy = (uv * [1, -1] + [0, 1]) * [w, h]
    if linear:
        xy -= 0.5
    base = np.floor(xy).astype(np.int64)
    x, y = base.T
    x0, y0 = _address(x, w, wrap[0]), _address(y, h, wrap[1])
    if not linear:
        return level[y0, x0]
    x1, y1 = _address(x + 1, w, wrap[0]), _address(y + 1, h, wrap[1])
    a, b = (xy - base).T
    left = (1 - a[:, None]) * level[y0, x0] + a[:, None] * level[y0, x1]
    right = (1 - a[:, None]) * level[y1, x0] + a[:, None] * level[y1, x1]
    return (1 - b[:, None]) * left + b[:, None] * right


def sample(value, role, uv, mode, footprint):
    images = levels(value, role)
    wrap = getattr(value, "wrap", ("repeat", "repeat"))
    mode = getattr(value, "mode", mode)
    mag = getattr(value, "mag", mode)
    scale = max(images[0].shape[:2]) * np.broadcast_to(footprint, (len(uv),))
    if mode in ("nearest", "bilinear") and mag == mode:
        return _lookup(images[0], uv, mode != "nearest", wrap)
    lod = np.clip(np.log2(np.maximum(1, scale)), 0, len(images) - 1)
    if mode in ("nearest", "bilinear"):
        lod[:] = 0
    elif mode.endswith("-mip"):
        lod = np.rint(lod)
    result = np.zeros((len(uv), images[0].shape[2]))
    zoom = scale <= 1
    result[zoom] = _lookup(images[0], uv[zoom], mag != "nearest", wrap)
    for i, level in enumerate(images):
        weights = np.maximum(0, 1 - abs(lod - i))
        mask = (weights > 0) & ~zoom
        if mask.any():
            result[mask] += weights[mask, None] * _lookup(
                level, uv[mask], not mode.startswith("nearest"), wrap
            )
    return result
