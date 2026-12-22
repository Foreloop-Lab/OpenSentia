"""Piecewise linear local translations and unwrapped rotations."""

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from ..core.clock import CLOCK_HZ
from ..errors import require
from ..geometry.parts import ZERO
from ..specs import normalize_fields, number, vector


@dataclass(frozen=True)
class Trajectory:
    """Host-prescribed parent-frame keyframes. Angles interpolate without wrapping."""

    ticks: tuple
    positions_m: tuple
    yaw_pitch_roll_rad: tuple = ()

    def __post_init__(self):
        normalize_fields(self)
        times = tuple(number(t, "tick", 0, 10**14, integer=True) for t in self.ticks)
        points = tuple(vector(v, "position_m") for v in self.positions_m)
        angles = tuple(vector(v, "yaw_pitch_roll_rad") for v in self.yaw_pitch_roll_rad) or (
            ZERO,
        ) * len(times)
        require(
            len(times) == len(points) == len(angles) > 0
            and times[0] == 0
            and all(a < b for a, b in zip(times, times[1:], strict=False)),
            "trajectory",
            "Provide matching ordered keyframes starting at zero.",
            "TIMING_ERROR",
        )
        object.__setattr__(self, "ticks", times)
        object.__setattr__(self, "positions_m", points)
        object.__setattr__(self, "yaw_pitch_roll_rad", angles)

    def sample(self, tick):
        """Return pose and incoming rates. No motion has elapsed at tick zero."""
        number(tick, "tick", 0, 10**14, integer=True)
        end = bisect_left(self.ticks, tick)
        if end == 0 or end == len(self.ticks):
            i = 0 if end == 0 else -1
            return np.array(self.positions_m[i] + self.yaw_pitch_roll_rad[i], float), np.zeros(6)
        start = end - 1
        a = np.array(self.positions_m[start] + self.yaw_pitch_roll_rad[start], float)
        b = np.array(self.positions_m[end] + self.yaw_pitch_roll_rad[end], float)
        slope = (b - a) / (self.ticks[end] - self.ticks[start])
        # Preserve the exact keyed pose even if interpolation would round differently.
        pose = b if tick == self.ticks[end] else a + (tick - self.ticks[start]) * slope
        return pose, slope * CLOCK_HZ
