"""Shared metric vectors and calibrated unit ray tables."""

from functools import lru_cache

import numpy as np


def as_tuple(values):
    return tuple(map(float, values))


def unit(a):
    return a / np.maximum(1e-14, np.linalg.norm(a, axis=-1, keepdims=True))


def dot(a, b):
    return np.sum(a * b, axis=-1)


@lru_cache(maxsize=16)
def local_rays(width, height, focal, fy=None, cx=None, cy=None):
    u = (np.arange(width) + 0.5 - (width / 2 if cx is None else cx)) / focal
    v = ((height / 2 if cy is None else cy) - np.arange(height) - 0.5) / (fy or focal)
    a, b = np.meshgrid(u, v)
    rays = np.stack([a, np.ones_like(a), b], axis=-1).reshape(-1, 3)
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    unit.flags.writeable = False
    return unit
