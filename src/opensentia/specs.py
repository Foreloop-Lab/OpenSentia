"""Strict scalar and mapping validation."""

import math
from dataclasses import fields as dataclass_fields

import numpy as np

from .errors import require


def fields(value, expected, field):
    require(isinstance(value, dict), field, "Supply an object.")
    require(
        set(value) == set(expected),
        field,
        "Use exactly the supported fields.",
        missing=sorted(set(expected) - value.keys()),
        extra=sorted(value.keys() - set(expected)),
    )


def native(value, key):
    """Convert numeric NumPy input only. Never ask a device tensor for its array."""
    if isinstance(value, (np.ndarray, np.generic)):
        require(
            value.dtype.kind in "iuf" and not np.ma.isMaskedArray(value),
            key,
            "Supply unmasked real numbers in a numeric array.",
        )
        return value.tolist()
    return value


def numeric_tree(value, key):
    """Normalize small nested settings without traversing asset or plugin objects."""
    if isinstance(value, dict):
        return {k: numeric_tree(x, f"{key}.{k}") for k, x in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(numeric_tree(x, key) for x in value)
    return native(value, key)


def normalize_fields(spec):
    """Keep declarative fields serializable before validation and identity binding."""
    for field in dataclass_fields(spec):
        value = getattr(spec, field.name)
        if isinstance(value, (np.ndarray, np.generic)):
            object.__setattr__(spec, field.name, native(value, field.name))


def number(x, key, lower, upper, *, integer=False):
    if isinstance(x, np.generic) or (isinstance(x, np.ndarray) and x.ndim == 0):
        x = native(x, key)
    valid = type(x) is int or (not integer and type(x) is float and math.isfinite(x))
    require(
        valid and lower <= x <= upper,
        key,
        f"Use a {'whole ' if integer else ''}number in [{lower}, {upper}].",
    )
    return x


def vector(value, key, size=3, lower=-1000, upper=1000, integer=False):
    value = native(value, key)
    require(
        isinstance(value, (list, tuple)) and len(value) == size, key, f"Supply {size} coordinates."
    )
    return tuple(number(v, key, lower, upper, integer=integer) for v in value)
