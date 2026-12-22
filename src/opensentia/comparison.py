"""Host comparisons of definitions and already delivered signals."""

import json
import re
from collections.abc import Iterable, Mapping

import numpy as np

from .devices import DeviceArray, host
from .errors import require
from .recording import Recording
from .sensing.streams import Stream
from .specs import number

_ABSENT = object()


def _changes(left, right, path):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]*", key):
                child = f"{path}.{key}" if path else key
            else:
                child = f"{path}[{json.dumps(key)}]"
            yield from _changes(left.get(key, _ABSENT), right.get(key, _ABSENT), child)
    elif isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        for i in range(max(len(left), len(right))):
            yield from _changes(
                left[i] if i < len(left) else _ABSENT,
                right[i] if i < len(right) else _ABSENT,
                f"{path}[{i}]",
            )
    elif left != right or isinstance(left, bool) != isinstance(right, bool):
        yield (
            path,
            {
                side: value
                for side, value in (("left", left), ("right", right))
                if value is not _ABSENT
            },
        )


class SceneDiff(dict[str, dict]):
    """Changed definition paths. An absent side means an added or removed field."""

    def __init__(self, left: dict, right: dict):
        super().__init__(_changes(left, right, ""))

    def require_only(self, *paths: str) -> None:
        """Require every listed subtree to change and reject changes outside them."""
        require(
            all(isinstance(p, str) and p for p in paths), "paths", "Use nonempty definition paths."
        )
        remaining = set(self)
        unchanged = []
        for path in paths:
            matched = {k for k in self if k == path or k.startswith((path + ".", path + "["))}
            if not matched:
                unchanged.append(path)
            remaining -= matched
        require(
            not remaining and not unchanged,
            "paths",
            "Check changed scene fields.",
            "CONDITION_MISMATCH",
            unexpected=sorted(remaining),
            unchanged=unchanged,
        )


def _blocks(data, selected):
    if isinstance(data, Stream):
        data = {data.stream: data}
    if isinstance(data, Recording):
        blocks = iter(data)
    else:
        require(
            isinstance(data, Mapping), "signals", "Supply a Stream, delivered mapping or Recording."
        )
        blocks = iter([(0, data)])
    for tick, streams in blocks:
        rows = {k: v for k, v in streams.items() if selected is None or k in selected}
        require(
            all(isinstance(s, Stream) and k == s.stream for k, s in rows.items()),
            "signals",
            "Use delivered streams under their original names.",
        )
        if rows:
            yield tick, rows


def _pairs(left, right):
    """Merge ordered release blocks without retaining the signal history."""
    a, b = next(left, None), next(right, None)
    while a or b:
        if not b or (a and a[0] < b[0]):
            yield a[1], {}
            a = next(left, None)
        elif not a or b[0] < a[0]:
            yield {}, b[1]
            b = next(right, None)
        else:
            yield a[1], b[1]
            a, b = next(left, None), next(right, None)


def _first(report, stream, index, reason):
    tick = int(stream.timestamps[index])
    if report["first_difference"] is None or tick < report["first_difference"]["exposure_end"]:
        report["first_difference"] = dict(
            exposure_end=tick, arrival=int(stream.timing[index, 3]), reason=reason
        )


def _compare(report, a, b, atol, rtol, readback):
    for side, row in (("left", a), ("right", b)):
        if row is not None:
            report[side] += len(row)
    if a is None or b is None:
        row = b if a is None else a
        side = "missing_left" if a is None else "missing_right"
        report[side] += len(row)
        _first(report, row, 0, side)
        return
    report["calibration_equal"] &= a.binding.calibration_id == b.binding.calibration_id
    report["read_time_equal"] &= a.read_tick == b.read_tick

    def layout(row):
        return row.eyes, row.shape[1:], row.values.dtype, row.frequency

    if layout(a) != layout(b):
        report["layout_equal"] = False
        _first(report, a, 0, "layout")
        return

    require(
        readback or not any(isinstance(x.values, DeviceArray) for x in (a, b)),
        "readback",
        "Set readback=True to compare device payloads on the host.",
        "DEVICE_TRANSFER_REQUIRED",
    )
    x, y = host(a.values), host(b.values)
    if np.array_equal(a.timestamps, b.timestamps):
        ids = other = slice(None)
    else:
        # Align by exposure, so one missed sample does not shift all later rows.
        _, ids, other = np.intersect1d(a.timestamps, b.timestamps, return_indices=True)
        for row, indices, side in ((a, ids, "missing_right"), (b, other, "missing_left")):
            missing = np.setdiff1d(np.arange(len(row)), indices, assume_unique=True)
            if missing.size:
                report[side] += len(missing)
                _first(report, row, missing[0], side)
        if not len(ids):
            return

    def original(index):
        return index if isinstance(ids, slice) else ids[index]

    timing = np.any(a.timing[ids] != b.timing[other], axis=1)
    if timing.any():
        report["timing_changed"] += int(timing.sum())
        _first(report, a, original(int(timing.argmax())), "timing")
    left, right = x[ids], y[other]
    if np.array_equal(left.view("u1"), right.view("u1")):
        return
    # Bound temporary floating point arrays to one exposure for large image sequences.
    for i, (u, v) in enumerate(zip(left, right, strict=True)):
        if np.array_equal(u.view("u1"), v.view("u1")):
            continue
        delta = np.abs(u.astype("f8") - v)
        report["max_abs_error"] = max(report["max_abs_error"], float(delta.max()))
        if u.dtype == np.float32 and (atol or rtol):
            if np.all(delta <= atol + rtol * np.maximum(np.abs(u), np.abs(v))):
                continue
        report["changed"] += 1
        _first(report, a, original(i), "values")


def compare_signals(
    left,
    right,
    *,
    streams: Iterable[str] | None = None,
    atol: float = 0.0,
    rtol: float = 0.0,
    readback: bool = False,
) -> dict:
    """Compare delivered reads, streams or recordings with optional float tolerances.

    Recording blocks pair by release tick, then rows by exposure end. Different
    release ticks count as missing blocks even for identical pixels. For common
    image exposures, Recording.rgb_ticks and rgb_at expose the exposure index.
    Timing, values, layout, calibration and read receipts are distinct checks.
    Device payload comparison requires readback=True.
    """
    atol = number(atol, "atol", 0, 1e38)
    rtol = number(rtol, "rtol", 0, 1e38)
    require(type(readback) is bool, "readback", "Use an explicit boolean.")
    require(not isinstance(streams, str), "streams", "Use a sequence of channel names.")
    selected = None if streams is None else set(streams)
    require(
        selected is None or (selected and all(isinstance(k, str) for k in selected)),
        "streams",
        "Choose one or more stream names.",
    )
    recorded = isinstance(left, Recording)
    require(
        recorded == isinstance(right, Recording), "signals", "Compare two recordings or two reads."
    )
    result = {}
    order = True
    for a, b in _pairs(_blocks(left, selected), _blocks(right, selected)):
        order &= tuple(a) == tuple(b)
        for key in dict.fromkeys((*a, *b)):
            if key not in result:
                result[key] = dict(
                    left=0,
                    right=0,
                    missing_left=0,
                    missing_right=0,
                    changed=0,
                    timing_changed=0,
                    layout_equal=True,
                    calibration_equal=True,
                    read_time_equal=True,
                    first_difference=None,
                    max_abs_error=0.0,
                )
            _compare(result[key], a.get(key), b.get(key), atol, rtol, readback)
    require(
        selected is None or selected <= result.keys(),
        "streams",
        "Check stream names and captured samples.",
        available=list(result),
    )
    receipts = left.read_receipts == right.read_receipts if recorded else None
    equal = (
        bool(result)
        and order
        and receipts is not False
        and all(
            r["first_difference"] is None and r["calibration_equal"] and r["read_time_equal"]
            for r in result.values()
        )
    )
    return dict(equal=equal, order_equal=order, read_receipts_equal=receipts, streams=result)
