"""Incremental delivery on a common sensor clock. Only released rows reach a reader."""

from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, Self

import numpy as np

from ..core.clock import CLOCK_HZ, duration_ticks
from ..core.identity import new_branch_id
from ..core.signals import Source
from ..core.state import readonly
from ..devices import DeviceArray, concatenate, pick
from ..errors import require
from ..specs import number


@dataclass(frozen=True, slots=True)
class _Samples:
    """Internal signal storage, including rows that have not arrived."""

    values: np.ndarray | DeviceArray
    timing: np.ndarray

    def __post_init__(self):
        require(
            self.timing.dtype == np.int64
            and self.values.dtype in (np.uint8, np.float32)
            and 2 <= self.values.ndim <= 5
            and self.timing.shape == (len(self.values), 4)
            and len(self.values) > 0
            and np.all(self.timing[:, 1:] >= self.timing[:, :-1])
            and np.all(self.timing[1:, 3] >= self.timing[:-1, 3]),
            "stream",
            "Use ordered signal samples and four causal time columns.",
            "TIMING_ERROR",
        )

    @property
    def nbytes(self):
        """Combined byte count of the values and four timing columns."""
        return self.timing.nbytes + self.values.nbytes

    def part(self, rows):
        # A slice backed by a pending audio block would expose future rows through .base.
        part = (
            pick(self.values, list(range(len(self.values)))[rows])
            if isinstance(self.values, DeviceArray)
            else self.values[rows]
        )
        return replace(self, values=readonly(part), timing=readonly(self.timing[rows]))


def _row(values, index):
    if isinstance(values, DeviceArray):
        data = values if len(values) == 1 else pick(values, [index])
        return data.reshape(values.shape[1:]).readonly()
    return values[index]


@dataclass(frozen=True, slots=True)
class Sample:
    """One delivered row on the original device. Times are integer simulation ticks."""

    values: np.ndarray | DeviceArray
    eyes: tuple[str, ...]
    exposure_start: int
    exposure_end: int
    processing_done: int
    arrival: int
    read_time: int | None
    _grouped: bool = field(repr=False)

    def eye(self, name: str) -> np.ndarray | DeviceArray:
        """Select one delivered view without implicit host transfer."""
        require(name in self.eyes, "eye", "Choose a delivered view.", available=self.eyes)
        return _row(self.values, self.eyes.index(name)) if self._grouped else self.values


@dataclass(frozen=True, slots=True)
class Stream(_Samples):
    """Delivered samples with their source and four causal time columns."""

    eyes: tuple
    branch_id: str = field(repr=False)
    observer: str
    stream: str
    binding: Source
    read_tick: int | None = None
    release_tick: int | None = None
    frequency: int | None = None

    def __post_init__(self):
        _Samples.__post_init__(self)
        require(
            isinstance(self.binding, Source)
            and self.binding.matches(self.branch_id, self.observer, 0, 0)
            and (self.read_tick is not None or self.release_tick is not None),
            "binding",
            "Use a delivered sample with its original source.",
            "CALIBRATION_MISMATCH",
        )

    def __len__(self) -> int:
        return len(self.values)

    @property
    def shape(self) -> tuple[int, ...]:
        """Delivered shape, with time first."""
        return self.values.shape

    @property
    def timestamps(self) -> np.ndarray:
        """Exposure end ticks in delivery order."""
        return self.timing[:, 1]

    @property
    def missing(self) -> int | None:
        """Count skipped periodic samples between rows. Event streams have no expected rate."""
        if not self.frequency:
            return None
        period = CLOCK_HZ // self.frequency
        return int(np.maximum(0, np.diff(self.timestamps) // period - 1).sum())

    def _clock(self, by):
        require(by in ("exposure", "arrival"), "by", "Choose exposure end or arrival.")
        return self.timing[:, 1 if by == "exposure" else 3]

    def between(
        self, start: int, end: int, *, by: Literal["exposure", "arrival"] = "exposure"
    ) -> Self | None:
        """Select delivered rows in the inclusive tick range. Empty selections return None."""
        start = number(start, "start", 0, 2**63 - 1, integer=True)
        end = number(end, "end", start, 2**63 - 1, integer=True)
        clock = self._clock(by)
        first = int(clock.searchsorted(start))
        stop = int(clock.searchsorted(end, side="right"))
        if first == stop:
            return None
        if first == 0 and stop == len(self):
            return self
        if isinstance(self.values, DeviceArray):
            values = pick(self.values, range(first, stop)).readonly()
        else:
            values = self.values[first:stop]
        return replace(self, values=values, timing=self.timing[first:stop])

    def window(
        self,
        duration: str,
        *,
        end: int | None = None,
        by: Literal["exposure", "arrival"] = "exposure",
    ) -> Self | None:
        """Take (end - duration, end] ending at the last selected clock value by default."""
        span = duration_ticks(duration)
        require(span > 0, "duration", "Choose a positive duration.", "TIMING_ERROR")
        stop = (
            int(self._clock(by)[-1])
            if end is None
            else number(end, "end", 0, 2**63 - 1, integer=True)
        )
        return self.between(max(0, stop - span + 1), stop, by=by)

    def latest(self) -> Sample:
        """Return the most recent row of this read without consuming another sample."""
        start, end, done, arrival = map(int, self.timing[-1])
        return Sample(
            _row(self.values, len(self) - 1),
            self.eyes,
            start,
            end,
            done,
            arrival,
            self.read_tick,
            len(self.eyes) > 1 or (self.stream in self.binding.images and self.values.ndim == 5),
        )


def combine(items):
    if len(items) == 1:
        return items[0]
    return _Samples(
        concatenate([v.values for v in items]).readonly()
        if isinstance(items[0].values, DeviceArray)
        else readonly(np.concatenate([v.values for v in items])),
        readonly(np.concatenate([v.timing for v in items])),
    )


def batch_row(data, world):
    """Validate the selected row of a current, delivered batch."""
    require(
        isinstance(data, Mapping)
        and {
            "values",
            "timing",
            "eyes",
            "worlds",
            "generations",
            "branch_id",
            "read_ticks",
            "release_tick",
            "observer",
            "stream",
            "bindings",
        }
        <= data.keys()
        and type(world) is int
        and world in data["worlds"]
        and isinstance(data["bindings"], tuple)
        and len(data["bindings"]) == len(data["worlds"]) == len(data["generations"]),
        "world",
        "Select a world in a delivered Batch.read block with its source bindings.",
    )
    index = data["worlds"].index(world)
    binding = data["bindings"][index]
    require(
        isinstance(binding, Source)
        and binding.matches(data["branch_id"], data["observer"], world, data["generations"][index]),
        "binding",
        "Match the selected batch row to its original source.",
        "CALIBRATION_MISMATCH",
    )
    return index, binding


@dataclass(frozen=True, slots=True)
class Cursor:
    """Local read position. Never accepted by a different or restored session."""

    _session: object
    offset: int


@dataclass(frozen=True, slots=True)
class Observation(Mapping[str, Stream]):
    """Newly delivered streams, possibly empty, with the cursor after this read."""

    _streams: Mapping[str, Stream]
    cursor: Cursor

    def __getitem__(self, name: str) -> Stream:
        return self._streams[name]

    def __len__(self) -> int:
        return len(self._streams)

    def __iter__(self):
        return iter(self._streams)

    def until(self, tick: int, *, by: Literal["arrival", "read"] = "arrival") -> Self:
        """Filter this read up to a cutoff. Never read or acknowledge the live queue again."""
        tick = number(tick, "tick", 0, 2**63 - 1, integer=True)
        require(by in ("arrival", "read"), "by", "Choose arrival or read.")
        rows = {}
        for key, stream in self.items():
            if by == "read":
                if stream.read_tick is not None and stream.read_tick <= tick:
                    rows[key] = stream
            elif (part := stream.between(0, tick, by="arrival")) is not None:
                rows[key] = part
        return type(self)(MappingProxyType(rows), self.cursor)


class Delivery:
    """One reader. Stream acknowledges on read. Buffer also permits bounded lookback."""

    def __init__(self, mode, capacity, overflow):
        require(mode in ("stream", "buffer"), "mode", "Use stream or buffer.")
        require(overflow in ("pause", "drop"), "overflow", "Use pause or drop.")
        self.mode = mode
        self.capacity = number(capacity, "capacity", 1, 10**8, integer=True)
        self.overflow = overflow
        self._owner = object()
        # Never seed the simulation or serialize routing identity into a snapshot.
        self.branch_id = new_branch_id()
        self.pending = defaultdict(deque)
        self.blocks = {}
        self.first = self.next = self.ack = 0
        self.dropped = 0
        self.retained_bytes = 0
        self.writer = None

    def enqueue(self, key, values, timing):
        self.pending[key].append(_Samples(readonly(values), readonly(timing)))

    def before_step(self):
        if self.overflow == "pause":
            require(
                self.next - self.ack < self.capacity,
                "capacity",
                "Read the pending deliveries before advancing again.",
                "BACKPRESSURE",
            )

    def _discard(self):
        _, streams = self.blocks.pop(self.first)
        self.retained_bytes -= sum(s.nbytes for s in streams.values())
        self.first += 1

    def release(self, tick, *, validate=None):
        if self.next - self.ack >= self.capacity and any(
            q and q[0].timing[0, 3] <= tick for q in self.pending.values()
        ):
            self.before_step()
        arrived = {}
        for key, q in self.pending.items():
            parts = []
            while q and q[0].timing[0, 3] <= tick:
                sample = q.popleft()
                if sample.timing[-1, 3] > tick:
                    n = int(np.searchsorted(sample.timing[:, 3], tick, side="right"))
                    q.appendleft(sample.part(slice(n, None)))
                    sample = sample.part(slice(n))
                parts.append(sample)
            if parts:
                arrived[key] = combine(parts)
        if not arrived:
            return
        if validate is not None:
            validate()
        if len(self.blocks) == self.capacity:
            if self.first >= self.ack:
                self.dropped += 1
            self._discard()
        self.blocks[self.next] = (tick, arrived)
        self.next += 1
        self.retained_bytes += sum(s.nbytes for s in arrived.values())
        if self.writer is not None:
            self.writer.append(tick, arrived)

    def take(self, cursor=None, *, tick, views, binding, specs):
        begin = self.ack
        if cursor is not None:
            require(
                isinstance(cursor, Cursor)
                and cursor._session is self._owner
                and type(cursor.offset) is int
                and 0 <= cursor.offset <= self.ack,
                "cursor",
                "Use a cursor issued by this live session.",
                "INVALID_CURSOR",
            )
            begin = cursor.offset
        require(
            begin >= self.first,
            "cursor",
            "Samples expired. Resume explicitly at oldest_cursor.",
            "CURSOR_EXPIRED",
            missing_batches=self.first - begin,
        )
        output = defaultdict(list)
        for index in range(begin, self.next):
            for key, s in self.blocks[index][1].items():
                output[key].append(s)
        streams = {}
        for key, parts in output.items():
            s = combine(parts)
            # Only a single block can still alias stored history. Concatenation owns new arrays.
            shared = len(parts) == 1
            streams[key] = Stream(
                readonly(s.values, independent=True) if shared else s.values,
                readonly(s.timing, independent=True) if shared else s.timing,
                eyes=views.get(key, ()),
                branch_id=self.branch_id,
                observer=binding.observer,
                stream=key,
                binding=binding,
                read_tick=tick,
                frequency=specs[key]["hz"],
            )
        if self.writer is not None and begin < self.next:
            self.writer.receipt(begin, tick)
        self.ack = self.next
        if self.mode == "stream":
            while self.blocks:
                self._discard()
        return MappingProxyType(streams), Cursor(self._owner, self.next)

    def oldest_cursor(self):
        self.ack = max(self.ack, self.first)
        return Cursor(self._owner, self.first)

    def stats(self):
        return {
            "delivered_batches": self.next,
            "unread_batches": self.next - max(self.ack, self.first),
            "retained_bytes": self.retained_bytes,
            "dropped_batches": self.dropped,
            "pending_samples": {
                k: sum(len(s.timing) for s in q) for k, q in self.pending.items() if q
            },
            "pending_bytes": sum(s.nbytes for q in self.pending.values() for s in q),
        }

    def state(self, arrays):
        def save(stream):
            i = str(len(arrays))
            arrays["v" + i], arrays["t" + i] = stream.values, stream.timing
            return i

        return dict(
            mode=self.mode,
            capacity=self.capacity,
            overflow=self.overflow,
            next=self.next,
            first=self.first,
            ack=self.ack,
            dropped=self.dropped,
            # Insertion order survives an empty queue and determines simultaneous releases.
            order=list(self.pending),
            pending={k: [save(s) for s in q] for k, q in self.pending.items() if q},
            blocks=[
                [tick, {k: save(s) for k, s in block.items()}]
                for tick, block in self.blocks.values()
            ],
        )

    @classmethod
    def restore(cls, state, arrays, tick):
        def load(i):
            return _Samples(arrays["v" + i], arrays["t" + i])

        d = cls(state["mode"], state["capacity"], state["overflow"])
        d.next, d.first, d.ack, d.dropped = (state[k] for k in ("next", "first", "ack", "dropped"))
        require(
            0 <= d.ack <= d.next
            and 0 <= d.first <= d.next
            and d.next - d.first == len(state["blocks"]) <= d.capacity,
            "stream",
            "Restore a consistent delivery queue.",
            "SNAPSHOT_MISMATCH",
        )
        order = state["order"]
        require(
            isinstance(order, list)
            and all(isinstance(k, str) for k in order)
            and len(order) == len(set(order))
            and state["pending"].keys() <= set(order),
            "order",
            "Restore the ordered channel list.",
            "SNAPSHOT_MISMATCH",
        )
        for k in order:
            queue = d.pending[k]
            for i in state["pending"].get(k, ()):
                sample = load(i)
                require(
                    sample.timing[0, 3] > tick,
                    "stream",
                    "Keep only future arrivals in the delay queue.",
                )
                queue.append(sample)
        for i, (t, refs) in enumerate(state["blocks"], start=d.first):
            streams = {k: load(refs[k]) for k in order if k in refs}
            require(
                len(streams) == len(refs),
                "blocks",
                "Restore only known channels.",
                "SNAPSHOT_MISMATCH",
            )
            require(
                all(s.timing[-1, 3] <= t <= tick for s in streams.values()),
                "stream",
                "Check arrival times.",
                "TIMING_ERROR",
            )
            d.blocks[i] = (t, streams)
            d.retained_bytes += sum(v.nbytes for v in streams.values())
        return d
