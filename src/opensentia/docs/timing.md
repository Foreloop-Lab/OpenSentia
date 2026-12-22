# Timing and delivery

[Index](INDEX.md)

The simulation clock runs at 48,000 integer ticks per second. Sampling frequency in Hz sets the period. Phase determines the first exposure end. Four columns in `Stream.timing` record exposure start, exposure end, processing completion and arrival. Queue release and application read are recorded separately. Processing and transmission can leave a captured sample in flight.

At 60 Hz with zero phase, instantaneous processing and 5 ms delay, an exposure ending at tick 9,600 arrives at 9,840. A port polled once every 800 ticks can first read that exposure at 10,400. The same clock values describe different boundaries.

| Interface | Meaning of time |
| --- | --- |
| [Observation.until](data.md#observationuntil) | Arrival by default, or application read within that observation |
| [Stream.between](data.md#streambetween) | Inclusive exposure-end or arrival range |
| [Stream.window](data.md#streamwindow) | Half-open interval ending at the selected cutoff |
| [Recording.until](recording.md#recordinguntil) | First application read by default, or queue release |
| [Recording.rgb_at](recording.md#recordingrgb_at) | Exact exposure end in ticks |

In Batch the four columns are local to each world. `release_tick` uses the global schedule. `read_ticks` records per-row reads. [Time example](../examples/stereo.py)

## ticks

Convert nonnegative integer ticks to a precise duration literal. `delay=ticks(240)` and `delay="5ms"` are equivalent.

<!-- signature -->

```text
ticks(value: int) -> str
```

[`core/clock.py`](../core/clock.py)

## ReadReceipt

A nonempty read in `Recording.read_receipts` covers batch indices `[first, stop)` at `tick`.

<!-- signature -->

```text
ReadReceipt(first: int, stop: int, tick: int) -> None
```

[`recording.py`](../recording.py)
