# Ports, arrays and calibration

[Index](INDEX.md)

A port exposes authorized arrivals and public command and calibration descriptions. Session groups rows by sample time. Batch groups rows by world. Grouped images use `[row, view, height, width, channel]`. A single ungrouped image omits the view axis. Width comes first in resolution options.

NumPy storage is host-resident. `DeviceArray.numpy()` reads back to host. Shared DLPack uses compatible Vulkan/CUDA memory. A live lease prevents reuse but cannot enforce read-only access by external consumers. Asynchronous consumers own completion before release.

[Time columns](timing.md) · [Calibration binding](interfaces.md#returned-objects) · [Stereo example](../examples/stereo.py)

## Port

Get a port from `Session.port()`. Read authorized arrivals and submit actions in axis order. `calibration` and `actions` are public descriptions.

<!-- signature -->

[`sensing/session.py`](../sensing/session.py)

### `Port.read`

Return an `Observation` with `Observation.cursor`. By default read and acknowledge unread arrivals. An empty read returns an empty mapping. `signals[name].timing` columns are exposure start, exposure end, processing completion and arrival. Buffer mode supports valid cursors within this branch.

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

[`sensing/streams.py`](../sensing/streams.py)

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

## Stream

Read-only NumPy or device `values` with `[T,4]` timing. `eyes` names views, `stream` names the export and `read_tick` is the simulated application read time.

<!-- signature -->

- `Stream.shape` — Delivered shape, with time first.
- `Stream.timestamps` — Exposure end ticks in delivery order.
- `Stream.missing` — Count skipped periodic samples between rows. Event streams have no expected rate.
- `Stream.nbytes` — Combined byte count of the values and four timing columns.

[`sensing/streams.py`](../sensing/streams.py)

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

## Sample

A row's `values`, `eyes`, `exposure_start`, `exposure_end`, `processing_done`, `arrival` and `read_time`. Times are integer ticks. An unrecorded read time is absent.

<!-- signature -->

[`sensing/streams.py`](../sensing/streams.py)

### `Sample.eye`

Select a named view without moving device data. Use `rgb_frame` to check recording or rerender identity.

<!-- signature -->

```text
Sample.eye(name: str) -> numpy.ndarray | DeviceArray
```

## Cursor

Get a queue-local batch `offset` from `read` or `oldest_cursor`. Reacquire after restore.

<!-- signature -->

[`sensing/streams.py`](../sensing/streams.py)

## RGBFrame

One delivered image with provenance, eye names, timing and identity. `select` preserves requested order. `numpy()` reads back if needed.

<!-- signature -->

- `RGBFrame.key` — There is exactly one RGB exposure per local end tick on a given track.
- `RGBFrame.retained_bytes` — The lease holds the entire source batch, even when only one row is selected.

[`sensing/preview.py`](../sensing/preview.py)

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

[`sensing/preview.py`](../sensing/preview.py)

## DeviceArray

Fixed-size device array. Inspect `shape`, `dtype` and `nbytes`. Use `numpy()` for explicit host access. Keep delivered views read-only.

<!-- signature -->

- `DeviceArray.buffer` — Native buffer handle for writable allocations. Delivered read-only views reject access.

[`devices.py`](../devices.py)

### `DeviceArray.reshape`

<!-- signature -->

Shape-only view retaining the original allocation lease.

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

Return an independent writable copy on the same device.

```text
DeviceArray.copy() -> 'DeviceArray'
```

### `DeviceArray.write`

<!-- signature -->

Upload host values of matching shape and dtype in place. Delivered views reject writes.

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

Copy one delivered row without exporting other samples or worlds.

```text
DeviceArray.read_row(index)
```

### `DeviceArray.tobytes`

<!-- signature -->

Read the entire contiguous allocation back to host bytes.

```text
DeviceArray.tobytes()
```

### `DeviceArray.warp_view`

<!-- signature -->

Return a flat Warp view of a writable CUDA-shared allocation, retaining its owner.

Requires the batch dependencies and shared Vulkan/CUDA memory. Read-only
deliveries reject this writable view. A consumer must finish device work
before dropping the view.

```text
DeviceArray.warp_view()
```

### `DeviceArray.__dlpack_device__`

<!-- signature -->

Return the CUDA device kind and ordinal for a shared array. Other buffers raise CUDA_INTEROP.

```text
DeviceArray.__dlpack_device__()
```

### `DeviceArray.__dlpack__`

<!-- signature -->

Lease the full shared allocation to a same-device consumer without host transfer or copying.

```text
DeviceArray.__dlpack__(
    stream=None,
    *,
    copy=None,
    dl_device=None,
    max_version=None,
)
```

### `DeviceArray.export_row`

<!-- signature -->

Export an ordered contiguous slab with a lease on its parent device buffer.

```text
DeviceArray.export_row(index, *, views=None, copy=None, dl_device=None)
```
