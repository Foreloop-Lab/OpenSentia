"""Append-only, portable captures of delivered signals. No simulator or asset state."""

import hashlib
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, Literal

import numpy as np

from .core.signals import Calibration, valid_image
from .devices import host
from .errors import require
from .sensing.preview import RGBFrame
from .sensing.streams import Stream
from .specs import number
from .storage import canonical, decode, sha
from .version import SCHEMAS, check_version

_MAX_LINE = 1 << 20


def _encode_line(value):
    line = canonical(value)
    require(
        len(line) <= _MAX_LINE,
        "record",
        "Keep each recording metadata line within 1 MiB. Move large resources out of calibration.",
        "RECORD_LIMIT",
        bytes=len(line),
        limit=_MAX_LINE,
    )
    return line


class _Writer:
    file: BinaryIO

    def __init__(self, calibration, delivery, render_reference):
        self.first = delivery.ack
        self.header = _encode_line(
            dict(
                schema=SCHEMAS["recording"],
                calibration=calibration,
                branch_id=delivery.branch_id,
                render_reference=render_reference,
            )
        )
        self.digest = sha(self.header)
        self.count = 0

    def append(self, tick, streams):
        header = _encode_line(
            dict(
                tick=tick,
                order=list(streams),
                index=self.count,
                streams={key: list(s.values.shape) for key, s in streams.items()},
            )
        )
        h = hashlib.sha256(self.digest.encode() + header)
        self.file.write(header)
        for s in streams.values():
            for a in (s.timing, host(s.values)):
                data = memoryview(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))).cast(
                    "B"
                )
                h.update(data)
                self.file.write(data)
        self.digest = h.hexdigest()
        self.file.write(self.digest.encode() + b"\n")
        self.count += 1

    def receipt(self, begin, tick):
        # A buffered lookback may include rows from before recording began.
        first = max(0, begin - self.first)
        if first < self.count:
            line = _encode_line(dict(read=[first, self.count], tick=tick))
            self.file.write(line)
            self.digest = sha(self.digest.encode() + line)

    def finish(self):
        self.file.write(_encode_line(dict(end=self.count, sha256=self.digest)))


@contextmanager
def record(delivery, path, calibration, render_reference):
    """Start at the next unread delivery. A truncated recording cannot verify."""
    path = Path(path)
    require(delivery.writer is None, "record", "Close the current recording first.")
    require(
        delivery.ack >= delivery.first,
        "record",
        "Acknowledge expired batches before recording.",
        "CURSOR_EXPIRED",
    )
    writer = _Writer(calibration, delivery, render_reference)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        writer.file = file
        file.write(writer.header)
        try:
            for i in range(delivery.ack, delivery.next):
                writer.append(*delivery.blocks[i])
            delivery.writer = writer
            yield
            writer.finish()
        finally:
            delivery.writer = None


def _line(f):
    raw = f.readline(_MAX_LINE)
    require(raw.endswith(b"\n"), "record", "Use a complete recording.", "RECORD_DAMAGED")
    data = decode(raw)
    require(isinstance(data, dict), "record", "Use a recording header.", "RECORD_DAMAGED")
    return raw, data


def _array(f, h, shape, dtype):
    size = int(np.prod(shape, dtype=object)) * np.dtype(dtype).itemsize
    require(0 < size <= 2**31, "shape", "Check sample dimensions.", "RECORD_DAMAGED")
    payload = f.read(size)
    require(len(payload) == size, "record", "Restore the missing data.", "RECORD_DAMAGED")
    h.update(payload)
    return np.frombuffer(payload, dtype).reshape(shape)


@dataclass(frozen=True, slots=True)
class ReadReceipt:
    """One nonempty application read, clipped to recorded delivery blocks [first, stop)."""

    first: int
    stop: int
    tick: int


@dataclass(slots=True)
class _Location:
    block: int
    release_tick: int
    offset: int
    shape: tuple
    timing: tuple
    digest: bytes
    read_tick: int | None = None


class Recording:
    """Iterate over released batches in order. Exhaust the iterator to check the footer."""

    def __init__(self, path, *, stream=None) -> None:
        """Open an .osr recording. Stream selects the image index only. Call verify to validate every channel."""
        self.path = Path(path)
        with self.path.open("rb") as f:
            header, meta = _line(f)
        self.schema = meta.get("schema")
        check_version(self.schema, SCHEMAS["recording"], "record.schema")
        self._branch_id = meta.get("branch_id")
        require(
            isinstance(self.branch_id, str) and re.fullmatch("[0-9a-f]{24}", self.branch_id),
            "branch_id",
            "Use the recorded branch identity.",
            "RECORD_DAMAGED",
        )
        self._header = header
        cal = meta.get("calibration")
        require(isinstance(cal, dict), "record", "Supply a calibration.", "RECORD_DAMAGED")
        check_version(
            cal.get("schema"), SCHEMAS["observer"], "calibration.schema", "RECORD_DAMAGED"
        )
        require(
            isinstance(cal.get("streams"), dict),
            "record",
            "Supply an intact calibration.",
            "RECORD_DAMAGED",
        )
        require(
            "observer" in cal
            and "default_camera" in cal
            and all(
                isinstance(x, dict)
                and isinstance(x.get("provenance"), dict)
                and "plan_id" in x["provenance"]
                for x in cal["streams"].values()
            ),
            "record",
            "Require bound signal metadata.",
            "RECORD_DAMAGED",
        )
        self._render_reference = meta.get("render_reference")
        cameras = {}
        for key, item in cal["streams"].items():
            require(
                isinstance(item, dict)
                and item.get("dtype") in ("uint8", "float32")
                and isinstance(item.get("shape"), list)
                and 1 <= len(item["shape"]) <= 4
                and all(type(n) is int and n > 0 for n in item["shape"]),
                "shape",
                "Supply valid channel layouts.",
                "RECORD_DAMAGED",
            )
            if item.get("kind") == "camera":
                require(
                    valid_image(item),
                    "camera",
                    "Match the recorded camera layout and calibration.",
                    "RECORD_DAMAGED",
                )
                cameras[key] = tuple(item["views"])
        self._calibration = Calibration(cal, self.branch_id)
        require(
            isinstance(self._render_reference, dict)
            and self._render_reference.keys() == cameras.keys(),
            "render_reference",
            "Provide one recorded render reference per camera.",
            "RECORD_DAMAGED",
        )
        default = cal["default_camera"]
        require(
            (not cameras and default is None) or (isinstance(default, str) and default in cameras),
            "default_camera",
            "Use a recorded camera as the default.",
            "RECORD_DAMAGED",
        )
        self._stream = stream if stream is not None else default
        require(stream is None or stream in cameras, "stream", "Select a recorded camera.")
        self._eyes = cameras.get(self.stream, ())
        self._index: dict[int, _Location] | None = None
        self._reads: tuple[ReadReceipt, ...] | None = None

    @property
    def calibration(self) -> Calibration:
        """Copy the public calibration bound to the recorded branch."""
        return deepcopy(self._calibration)

    @property
    def render_reference(self) -> dict:
        """Copy the selected image source's recorded rendering reference."""
        return deepcopy(self._render_reference)

    @property
    def stream(self) -> str | None:
        """Return the selected image stream if available."""
        return self._stream

    @property
    def branch_id(self) -> str:
        """Identify the recorded delivery branch."""
        return self._branch_id

    @property
    def observer(self) -> str:
        """Return the recorded observer name."""
        return self._calibration.source.observer

    def __iter__(self):
        reads = []
        for event in self._scan():
            if isinstance(event, ReadReceipt):
                reads.append(event)
            else:
                yield event
        self._reads = tuple(reads)

    def until(
        self, tick: int, *, by: Literal["read", "release"] = "read"
    ) -> Iterator[tuple[int, Mapping[str, Stream]]]:
        """Yield original blocks once, by first application read or queue release through tick."""
        tick = number(tick, "tick", 0, 2**63 - 1, integer=True)
        require(by in ("read", "release"), "by", "Choose read or release.")
        reads = self.read_receipts if by == "read" else ()
        pos = 0
        for index, (released, batch) in enumerate(self):
            if released > tick:
                break
            if by == "release":
                yield released, batch
                continue
            while pos < len(reads) and reads[pos].stop <= index:
                pos += 1
            if pos == len(reads) or reads[pos].tick > tick:
                break
            if reads[pos].first <= index:
                when = reads[pos].tick
                yield (
                    when,
                    MappingProxyType({k: replace(s, read_tick=when) for k, s in batch.items()}),
                )

    def _scan(self, index=None):
        with self.path.open("rb") as f:
            header, meta = _line(f)
            require(header == self._header, "header", "Use the original capture.", "RECORD_DAMAGED")
            digest = sha(header)
            channels = meta["calibration"]["streams"]
            previous = 0
            arrivals: dict[str, int] = {}
            count = 0
            last_end: dict[str, int] = {}
            while True:
                line, info = _line(f)
                if "end" in info:
                    require(
                        info == dict(end=count, sha256=digest) and not f.read(1),
                        "record",
                        "Restore the original recording footer.",
                        "RECORD_DAMAGED",
                    )
                    return
                tick = info.get("tick")
                if "read" in info:
                    bounds = info["read"]
                    require(
                        set(info) == {"read", "tick"}
                        and type(tick) is int
                        and tick >= previous
                        and isinstance(bounds, list)
                        and len(bounds) == 2
                        and all(type(x) is int for x in bounds)
                        and 0 <= bounds[0] < bounds[1] == count,
                        "read",
                        "Match a read to earlier delivery blocks.",
                        "RECORD_DAMAGED",
                    )
                    digest = sha(digest.encode() + line)
                    previous = tick
                    yield ReadReceipt(bounds[0], bounds[1], tick)
                    continue
                specs = info.get("streams")
                order = info.get("order")
                require(
                    info.get("index") == count
                    and type(tick) is int
                    and tick >= previous
                    and isinstance(specs, dict)
                    and specs
                    and isinstance(order, list)
                    and all(isinstance(k, str) for k in order)
                    and len(order) == len(specs)
                    and set(order) == specs.keys(),
                    "record",
                    "Restore the original block order.",
                    "RECORD_DAMAGED",
                )
                h = hashlib.sha256(digest.encode() + line)
                result = {}
                for key in order:
                    shape = specs[key]
                    require(
                        key in channels
                        and isinstance(shape, list)
                        and shape
                        and type(shape[0]) is int
                        and shape[0] > 0
                        and shape[1:] == channels[key]["shape"],
                        "record",
                        "Use authorized sensor shapes.",
                        "RECORD_DAMAGED",
                    )
                    timing = _array(f, h, (shape[0], 4), "<i8")
                    values = _array(
                        f, h, tuple(shape), "u1" if channels[key]["dtype"] == "uint8" else "<f4"
                    )
                    require(
                        timing[0, 0] >= 0
                        and timing[0, 3] >= arrivals.get(key, 0)
                        and timing[-1, 3] <= tick,
                        "timing",
                        "Do not expose pending signals.",
                        "TIMING_ERROR",
                    )
                    arrivals[key] = timing[-1, 3]
                    eyes = tuple(channels[key].get("views", ()))
                    result[key] = Stream(
                        values,
                        timing,
                        eyes=eyes,
                        branch_id=self.branch_id,
                        observer=self.observer,
                        stream=key,
                        release_tick=tick,
                        frequency=channels[key].get("hz"),
                        binding=self._calibration.source,
                    )
                    # Verify all periodic streams, even when only one camera is indexed.
                    # Event signals such as command echoes have no sampling period.
                    if channels[key].get("kind") == "camera" or channels[key].get("hz") is not None:
                        ends = timing[:, 1]
                        require(
                            ends[0] > last_end.get(key, -1)
                            and (len(ends) == 1 or np.all(ends[1:] > ends[:-1])),
                            "timing",
                            "Use strictly increasing periodic sample ends in each stream.",
                            "RECORD_DAMAGED",
                            stream=key,
                        )
                        last_end[key] = int(ends[-1])
                    if key == self.stream and index is not None:
                        offset = f.tell() - values.nbytes
                        for row, stamps in zip(values, timing, strict=True):
                            end = int(stamps[1])
                            index[end] = _Location(
                                count,
                                tick,
                                offset,
                                row.shape,
                                tuple(map(int, stamps)),
                                hashlib.sha256(row).digest(),
                            )
                            offset += row.nbytes
                digest = h.hexdigest()
                require(
                    f.read(65) == digest.encode() + b"\n",
                    "record",
                    "Restore the original samples.",
                    "RECORD_DAMAGED",
                )
                previous = tick
                count += 1
                yield tick, MappingProxyType(result)

    def verify(self, *, index_rgb=False) -> dict:
        """Optionally build a checked, seekable RGB index without retaining pixel arrays."""
        self._index = self._reads = None
        reads = []
        index: dict[int, _Location] | None = {} if index_rgb else None
        samples: dict[str, int] = {}
        count = read_events = 0
        for event in self._scan(index):
            if isinstance(event, ReadReceipt):
                read_events += 1
                if index_rgb:
                    reads.append(event)
                continue
            _, batch = event
            count += 1
            for key, s in batch.items():
                samples[key] = samples.get(key, 0) + len(s.values)
        if index is not None:
            # Stops are monotone even for cursor rereads. Retain the first matching read.
            pos = 0
            for entry in index.values():
                while pos < len(reads) and reads[pos].stop <= entry.block:
                    pos += 1
                if pos < len(reads) and reads[pos].first <= entry.block:
                    entry.read_tick = reads[pos].tick
            self._index = index
            self._reads = tuple(reads)
        return dict(
            batches=count,
            samples=samples,
            integrity=True,
            read_events=read_events,
        )

    @property
    def read_receipts(self) -> tuple[ReadReceipt, ...]:
        """All recorded reads, including lookbacks."""
        if self._reads is None:
            self._reads = tuple(e for e in self._scan() if isinstance(e, ReadReceipt))
        return self._reads

    @property
    def rgb_ticks(self) -> tuple[int, ...]:
        """Ordered exposure ends in local clock ticks, never inferred from frame rate."""
        return tuple(self._locations())

    def _locations(self) -> dict[int, _Location]:
        if self._index is None:
            self.verify(index_rgb=True)
        assert self._index is not None
        return self._index

    def rgb_at(self, end_tick: int) -> RGBFrame:
        """Read exactly one checked exposure. Never substitute a nearby frame."""
        index = self._locations()
        require(
            type(end_tick) in (int, np.int64) and end_tick in index,
            "end_tick",
            "Choose an exact RGB exposure end.",
            "EXPOSURE_UNAVAILABLE",
        )
        with self.path.open("rb") as f:
            return self._frame(f, index[end_tick])

    def rgb_frames(self) -> Iterator[RGBFrame]:
        """Use one open file for sequential playback after full verification."""
        index = self._locations()
        with self.path.open("rb") as f:
            for entry in index.values():
                yield self._frame(f, entry)

    def _frame(self, f, entry):
        assert self.stream is not None
        f.seek(entry.offset)
        raw = f.read(int(np.prod(entry.shape)))
        require(
            hashlib.sha256(raw).digest() == entry.digest,
            "rgb",
            "Use the verified recording.",
            "RECORD_DAMAGED",
        )
        values = np.frombuffer(raw, np.uint8).reshape((1, len(self._eyes), *entry.shape[-3:]))
        return RGBFrame(
            self.branch_id,
            0,
            0,
            self._eyes,
            entry.timing,
            entry.read_tick,
            values,
            0,
            entry.release_tick,
            self.observer,
            self.stream,
            self._calibration.source,
        )
