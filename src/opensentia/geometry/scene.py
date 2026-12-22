"""Immutable visible geometry in metric coordinates."""

from dataclasses import dataclass

import numpy as np

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def floats(values):
    return tuple(map(float, np.asarray(values).flat))


@dataclass(frozen=True, slots=True)
class Solid:
    kind: str
    owner: int
    position: tuple
    axes: tuple
    size: tuple
    rgb: tuple
    vertices: tuple = ()
    faces: tuple = ()
    material: int = 0


@dataclass(frozen=True, slots=True)
class Snapshot:
    solids: tuple[Solid, ...]
    sky: tuple
    gain: float


@dataclass(frozen=True, slots=True)
class GeometryIndex:
    """Map solver geometry to object names, stable object indices and RGB codes."""

    names: tuple[str, ...]
    owners: np.ndarray
    colors: np.ndarray

    @classmethod
    def compile(cls, names, objects, colors, background):
        owners = np.array([objects.index(key) for key in names] + [0], dtype=np.int32)
        rgb = np.vstack([np.rint(colors[:, :3] * 255), background]).astype(np.uint8)
        owners.flags.writeable = rgb.flags.writeable = False
        return cls(names, owners, rgb)
