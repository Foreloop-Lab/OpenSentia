"""Integer simulation time. Scheduler deadlines and local exposure ticks are distinct."""

import re
from fractions import Fraction

import numpy as np

from ..errors import require
from ..specs import number

CLOCK_HZ = 48_000


def frame_steps(physics_hz: int, frame_hz: int) -> int:
    require(
        physics_hz > 0 and frame_hz > 0 and physics_hz % frame_hz == 0,
        "clock",
        "Use a positive integer number of physics steps per world frame.",
    )
    return physics_hz // frame_hz


def period_ticks(hz: int) -> int:
    require(
        type(hz) is int and hz > 0 and CLOCK_HZ % hz == 0,
        "hz",
        "Use a divisor of the simulation clock.",
        "TIMING_ERROR",
    )
    return CLOCK_HZ // hz


def to_tick(steps: int, hz: int) -> int:
    return steps * period_ticks(hz)


def next_delta(tick, period, phase):
    """Strictly positive distance to a sample, scalar or vector."""
    return (phase - tick - 1) % period + 1


def exposure_start(end: int, span: int) -> int:
    return max(0, end - span)


def ticks(value: int) -> str:
    """Express an exact nonnegative count of 48 kHz ticks as a duration literal."""
    number(value, "ticks", 0, 2**63 - 1, integer=True)
    return f"{value}ticks"


def duration_ticks(value: str, field: str = "duration") -> int:
    match = (
        re.fullmatch(r"([0-9]{1,20}(?:\.[0-9]{1,20})?)(ms|s|ticks)", value)
        if isinstance(value, str)
        else None
    )
    require(
        match is not None,
        field,
        "Use a duration such as 5ms, 0.1s or 240ticks.",
        "TIMING_ERROR",
        actual=value,
    )
    assert match is not None
    raw, unit = match.groups()
    result = Fraction(raw) * {"ms": CLOCK_HZ // 1000, "s": CLOCK_HZ, "ticks": 1}[unit]
    require(
        result.denominator == 1 and result <= 2**63 - 1,
        field,
        "Use a whole number of 48000 Hz ticks.",
        "TIMING_ERROR",
        actual=value,
    )
    return int(result)


def duration_text(span: int) -> str:
    """Canonical literal for a previously validated clock interval."""
    per_ms = CLOCK_HZ // 1000
    return f"{span // per_ms}ms" if span % per_ms == 0 else ticks(span)


def advance_steps(
    step_ticks: int, frame_step: int, *, ms=None, seconds=None, frames=None, steps=None, ticks=None
) -> int:
    """Resolve a single exact interval, without rounding across a physics boundary."""
    require(
        sum(v is not None for v in (ms, seconds, frames, steps, ticks)) == 1,
        "advance",
        "Specify exactly one of ms, seconds, frames, steps or ticks.",
        "TIMING_ERROR",
    )
    if steps is not None:
        return number(steps, "steps", 0, 10**9, integer=True)
    if frames is not None:
        count = number(frames, "frames", 0, 10**9, integer=True) * frame_step
    else:
        if ticks is not None:
            span = number(ticks, "ticks", 0, 2**63 - 1, integer=True)
        else:
            key, value, scale = (
                ("ms", ms, CLOCK_HZ // 1000) if ms is not None else ("seconds", seconds, CLOCK_HZ)
            )
            number(value, key, 0, 10**12)
            span = Fraction(str(value)) * scale
        require(
            span % step_ticks == 0,
            "advance",
            "Align the duration to a whole physics step or use steps.",
            "TIMING_ERROR",
            step_ticks=step_ticks,
            requested_ticks=str(span),
        )
        count = int(span // step_ticks)
    return number(count, "steps", 0, 10**9, integer=True)


def sampling_window(ticks, schedule, limit: int) -> int:
    """Stop at the next local sampling boundary, including independently reset rows."""
    vector = isinstance(ticks, np.ndarray)
    for period, phase in schedule.values():
        delta = next_delta(ticks, period, phase)
        limit = min(limit, int(delta.min()) if vector else delta)
    return limit


def deadline(tick: int, clock) -> int:
    if isinstance(clock, dict):
        return tick + clock["processing_ticks"] + clock["delay_ticks"]
    return tick + clock.processing_ticks + clock.delay_ticks


def timing_columns(sensor, ends, start=None):
    if isinstance(sensor, dict):
        processing, delay = sensor["processing_ticks"], sensor["delay_ticks"]
    else:
        processing, delay = sensor.processing_ticks, sensor.delay_ticks
    done = ends + processing
    starts = ends if start is None else np.broadcast_to(start, ends.shape)
    return np.column_stack((starts, ends, done, done + delay))
