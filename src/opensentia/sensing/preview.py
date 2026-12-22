"""Host-side selection and nonblocking handoff of already delivered RGB."""

from dataclasses import dataclass, field, replace
from threading import Lock

import numpy as np

from ..core.identity import FrameKey
from ..core.signals import Source
from ..core.state import readonly
from ..devices import DeviceArray, pick
from ..errors import require
from ..specs import number
from .streams import Stream, batch_row


@dataclass(frozen=True, slots=True)
class RGBFrame:
    """One exposure. Keep its allocation leased until the consumer materializes the row."""

    source = "delivered"
    branch_id: str
    world: int
    generation: int
    eyes: tuple
    timing: tuple[int, int, int, int]
    read_tick: int | None
    _values: np.ndarray | DeviceArray = field(repr=False, compare=False)
    _index: int = field(repr=False, compare=False)
    release_tick: int | None
    observer: str
    stream: str
    binding: Source

    def __post_init__(self):
        require(
            isinstance(self.binding, Source)
            and self.stream in self.binding.images
            and self.binding.matches(self.branch_id, self.observer, self.world, self.generation),
            "binding",
            "Use the delivered exposure with its original source.",
            "CALIBRATION_MISMATCH",
        )

    @property
    def key(self):
        """There is exactly one RGB exposure per local end tick on a given track."""
        return FrameKey(
            self.branch_id,
            self.world,
            self.generation,
            self.timing[1],
            self.eyes,
            self.observer,
            self.stream,
            self.source,
            self.timing[0],
        )

    @property
    def retained_bytes(self):
        """The lease holds the entire source batch, even when only one row is selected."""
        return self._values.nbytes

    def select(self, *names):
        """Select named delivered eyes, in the requested display order, without resampling."""
        require(
            names and len(set(names)) == len(names) and all(k in self.eyes for k in names),
            "views",
            "Select distinct views belonging to this exposure.",
        )
        if names == self.eyes:
            return self
        indices = [self.eyes.index(k) for k in names]
        if isinstance(self._values, DeviceArray):
            data = self._values.reshape(
                (len(self._values) * len(self.eyes), *self._values.shape[2:])
            )
            selected = pick(data, [self._index * len(self.eyes) + i for i in indices])
            pixels = selected.reshape((1, *selected.shape)).readonly()
        else:
            pixels = readonly(self._values[self._index, indices][None])
        return replace(self, eyes=names, _values=pixels, _index=0)

    def numpy(self):
        """Materialize only this exposure as immutable [eye, height, width, RGB] bytes."""
        if isinstance(self._values, DeviceArray):
            return self._values.read_row(self._index)
        return readonly(self._values[self._index])


def rgb_frame(data, *, index: int = -1, world: int | None = None) -> RGBFrame:
    """Select a sample from a read Stream or a world from Batch.read. Never read a port."""
    if isinstance(data, Stream):
        require(world is None, "world", "Use index to select a stream sample.")
        release = data.release_tick
        binding = data.binding
        observer, stream = data.observer, data.stream
        values, timing, eyes = data.values, data.timing, data.eyes
        branch, world, generation, tick = data.branch_id, 0, 0, data.read_tick
    else:
        require(index == -1, "index", "Select batch rows by world.")
        index, binding = batch_row(data, world)
        world = data["worlds"][index]
        observer, stream = data["observer"], data["stream"]
        values, timing, eyes = data["values"], data["timing"], data["eyes"]
        branch, generation = data["branch_id"], data["generations"][index]
        tick = int(data["read_ticks"][index])
        release = data["release_tick"]
    require(
        stream in binding.images
        and values.ndim in (4, 5)
        and values.dtype == np.uint8
        and values.shape[-1] in (1, 3)
        and bool(eyes)
        and (values.shape[1] if values.ndim == 5 else 1) == len(eyes)
        and type(index) is int
        and -len(values) <= index < len(values),
        "rgb",
        "Select a delivered RGB sample with known eye order.",
    )
    if values.ndim == 4:
        values = values.reshape((len(values), 1, *values.shape[1:]))
    start, end, done, arrival = map(int, timing[index])
    times = (start, end, done, arrival)
    require(
        0 <= times[0] <= times[1] <= times[2] <= times[3] and (tick is None or times[3] <= tick),
        "timing",
        "Use an exposure that has arrived.",
        "TIMING_ERROR",
    )
    return RGBFrame(
        branch,
        world,
        generation,
        eyes,
        times,
        tick,
        values,
        index % len(values),
        release,
        observer,
        stream,
        binding,
    )


class RGBMailbox:
    """One producer, one consumer, one pending exposure. No callbacks on the producer."""

    def __init__(self, *, max_bytes=128 << 20):
        self.max_bytes = number(max_bytes, "max_bytes", 1, 2**63 - 1, integer=True)
        self._lock = Lock()
        self._pending = None
        self._closed = False
        self.replaced = self.rejected = 0

    def offer(self, frame):
        """Never wait for a consumer, device readback, encoder or network."""
        require(isinstance(frame, RGBFrame), "frame", "Select one RGB exposure.")
        if frame.retained_bytes > self.max_bytes or not self._lock.acquire(blocking=False):
            self.rejected += 1
            return False
        try:
            if self._closed:
                self.rejected += 1
                return False
            if self._pending is not None:
                self.replaced += 1
            self._pending = frame
            return True
        finally:
            self._lock.release()

    def take(self):
        """Transfer the pending lease to the consumer, or return None."""
        with self._lock:
            frame, self._pending = self._pending, None
            return frame

    def close(self):
        """Drop the pending lease. Previously taken frames remain valid."""
        with self._lock:
            self._closed = True
            self._pending = None
