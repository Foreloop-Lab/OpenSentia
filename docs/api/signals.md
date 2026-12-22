# Ports and signals

[Python API](../API.md)

## Port

Get a port from `Session.port()`. Read authorized arrivals and submit actions in axis order. `calibration` and `actions` are public descriptions. See [read and write rules](../REFERENCE.md).

<!-- signature -->

[`src/opensentia/sensing/session.py`](../../src/opensentia/sensing/session.py)

### `Port.read`

Return an `Observation` with `signals.cursor`. By default read and acknowledge unread arrivals. An empty read returns an empty mapping. `signals[name].timing` columns are exposure start, exposure end, processing completion and arrival. Buffer mode supports valid cursors within this branch.

<!-- signature -->

```text
Port.read(*, since: Cursor | None = None) -> Observation
```

### `Port.act`

Use action names as keywords with values in `port.actions` order or complete axis maps. Submit simultaneous requests together. Translation and rotation velocities use m/s and rad/s. On `BACKPRESSURE` drain arrived streams and check `retriable` before retrying.

<!-- signature -->

```text
Port.act(
    **commands: float | dict[str, float | numpy.generic] | list[float] |
        tuple[float, ...] | numpy.ndarray | numpy.generic,
) -> None
```

### `Port.oldest_cursor`

Return the earliest retained position. Eviction may invalidate older cursors.

<!-- signature -->

```text
Port.oldest_cursor() -> Cursor
```

## Observation

Authorized channels in one read. Access images through `rows["rgb"]` and the updated local cursor through `rows.cursor`.

<!-- signature -->

[`src/opensentia/sensing/streams.py`](../../src/opensentia/sensing/streams.py)

### `Observation.until`

Filter this read through an inclusive cutoff by arrival or `by="read"` for application time. Omit empty channels. Preserve the cursor and original data.

<!-- signature -->

```text
Observation.until(
    tick: int,
    *,
    by: Literal['arrival', 'read'] = 'arrival',
) -> Self
```

## Sample

A row's `values`, `eyes`, `exposure_start`, `exposure_end`, `processing_done`, `arrival` and `read_time`. Times are integer ticks. An unrecorded read time is absent.

<!-- signature -->

[`src/opensentia/sensing/streams.py`](../../src/opensentia/sensing/streams.py)

### `Sample.eye`

Select a named view without moving device data. Use `rgb_frame` to check recording or rerender identity.

<!-- signature -->

```text
Sample.eye(name: str) -> numpy.ndarray | DeviceArray
```

## Cursor

Get a queue-local batch `offset` from `read` or `oldest_cursor`. Reacquire after restore.

<!-- signature -->

[`src/opensentia/sensing/streams.py`](../../src/opensentia/sensing/streams.py)

## Stream

Read-only NumPy or device `values` with `[T,4]` timing. `eyes` names views, `stream` names the export and `read_tick` is the simulated application read time.

<!-- signature -->

`Stream.shape` · `Stream.timestamps` · `Stream.missing`

[`src/opensentia/sensing/streams.py`](../../src/opensentia/sensing/streams.py)

### `Stream.between`

Select an inclusive integer tick range `[start, end]` by exposure end or `by="arrival"`. Empty selections return `None`. CPU slices share delivered data. Device slices stay on device.

<!-- signature -->

```text
Stream.between(
    start: int,
    end: int,
    *,
    by: Literal['exposure', 'arrival'] = 'exposure',
) -> Optional[Self]
```

### `Stream.window`

Take `(end - duration, end]`, e.g. `audio.window("100ms")`. Default to the last selected timestamp. Empty windows return `None`. `missing` estimates periodic gaps between exposure ends, excluding window boundaries, and returns `None` for events.

<!-- signature -->

```text
Stream.window(
    duration: str,
    *,
    end: int | None = None,
    by: Literal['exposure', 'arrival'] = 'exposure',
) -> Optional[Self]
```

### `Stream.latest`

Get the last `Sample` of this read without reading again. `shape` starts with time and `timestamps` gives exposure ends.

<!-- signature -->

```text
Stream.latest() -> Sample
```

## RGBFrame

One delivered image with provenance, eye names, timing and identity. `select` preserves requested order. `numpy()` reads back if needed.

<!-- signature -->

`RGBFrame.key` · `RGBFrame.retained_bytes`

[`src/opensentia/sensing/preview.py`](../../src/opensentia/sensing/preview.py)

### `RGBFrame.select`

Select by name in the requested order, preserving exposure identity and origin.

<!-- signature -->

```text
RGBFrame.select(*names)
```

### `RGBFrame.numpy`

Return image data as an array. Device sources incur host readback.

<!-- signature -->

```text
RGBFrame.numpy()
```

## rgb_frame

Get a row by time index or a world from a batch block. Shape alone cannot make a non-display signal an image.

<!-- signature -->

```text
rgb_frame(data, *, index: int = -1, world: int | None = None) -> RGBFrame
```

[`src/opensentia/sensing/preview.py`](../../src/opensentia/sensing/preview.py)

## DeviceArray

Fixed-size device array. Inspect `shape`, `dtype` and `nbytes`. Use `numpy()` for explicit host access. Keep delivered views read-only. See [DLPack lifetimes](../MODELS.md).

<!-- signature -->

`DeviceArray.buffer`

[`src/opensentia/devices.py`](../../src/opensentia/devices.py)

### `DeviceArray.reshape`

<!-- signature -->

```text
DeviceArray.reshape(shape)
```

### `DeviceArray.readonly`

Obtain a read-only view sharing the allocation. External consumers must honor that contract.

<!-- signature -->

```text
DeviceArray.readonly(*, independent: bool = False) -> 'DeviceArray'
```

### `DeviceArray.copy`

<!-- signature -->

```text
DeviceArray.copy() -> 'DeviceArray'
```

### `DeviceArray.write`

<!-- signature -->

```text
DeviceArray.write(values)
```

### `DeviceArray.numpy`

Copy to the host explicitly. Measure readback costs separately.

<!-- signature -->

```text
DeviceArray.numpy() -> numpy.ndarray
```

### `DeviceArray.read_row`

<!-- signature -->

```text
DeviceArray.read_row(index)
```

### `DeviceArray.tobytes`

<!-- signature -->

```text
DeviceArray.tobytes()
```

### `DeviceArray.warp_view`

<!-- signature -->

```text
DeviceArray.warp_view()
```

### `DeviceArray.export_row`

<!-- signature -->

```text
DeviceArray.export_row(index, *, views=None, copy=None, dl_device=None)
```
