"""Right-handed active rotations, scalar-first unit quaternions and SI radians."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Pose:
    position: np.ndarray
    orientation: np.ndarray

    def to_dict(self):
        return dict(position=self.position.tolist(), orientation=self.orientation.tolist())


def quaternion(angles):
    x, y, z = (v * 0.5 for v in angles)
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    return (
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    )


def matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation(angles):
    return matrix(quaternion(angles))
