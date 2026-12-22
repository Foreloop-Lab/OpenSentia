# Recording and connections

[Python API](../API.md)

## Recording

Open an ordinary recording and verify every stream. Select exposure ends with `rgb_at`. Build the index with `verify(index_rgb=True)`. See [tutorials](../TUTORIALS.md).

<!-- signature -->

```text
Recording(path, *, stream=None) -> None
```

`Recording.calibration` · `Recording.render_reference` · `Recording.stream` · `Recording.branch_id` · `Recording.observer` · `Recording.read_receipts` · `Recording.rgb_ticks`

[`src/opensentia/recording.py`](../../src/opensentia/recording.py)

### `Recording.until`

Yield `(tick, streams)` blocks through the cutoff. Default to the first application read, omit unread blocks and count repeated reads once. `by="release"` includes unread blocks by actual queue release time. Verify the full file before slicing. Only authorized signals, necessary metadata and receipts are recorded. Log model inputs, state and inference separately.

<!-- signature -->

```text
Recording.until(
    tick: int,
    *,
    by: Literal['read', 'release'] = 'read',
) -> collections.abc.Iterator[tuple[int, collections.abc.Mapping[str, Stream]]]
```

### `Recording.verify`

Validate clocks, digest chain and read receipts across streams. Return integrity and counts. `index_rgb=True` enables random access without caching every pixel. Damage raises `RECORD_DAMAGED`.

<!-- signature -->

```text
Recording.verify(*, index_rgb=False) -> dict
```

### `Recording.rgb_at`

Use an exact exposure end from `rgb_ticks`. Arrival and read times are different keys. A missing exposure raises an error.

<!-- signature -->

```text
Recording.rgb_at(end_tick: int) -> RGBFrame
```

### `Recording.rgb_frames`

After verification, iterate the chosen camera stream in exposure order for continuous replay.

<!-- signature -->

```text
Recording.rgb_frames() -> collections.abc.Iterator[RGBFrame]
```

## ReadReceipt

A nonempty read in `Recording.read_receipts` covers batch indices `[first, stop)` at `tick`.

<!-- signature -->

```text
ReadReceipt(first: int, stop: int, tick: int) -> None
```

[`src/opensentia/recording.py`](../../src/opensentia/recording.py)

## RGBMailbox

Byte-limited handoff for display. Slow consumers may miss frames. Use a recording for full provenance. See [live handoff](../OBSERVATION.md).

<!-- signature -->

```text
RGBMailbox(*, max_bytes=134217728)
```

[`src/opensentia/sensing/preview.py`](../../src/opensentia/sensing/preview.py)

### `RGBMailbox.offer`

<!-- signature -->

```text
RGBMailbox.offer(frame)
```

### `RGBMailbox.take`

<!-- signature -->

```text
RGBMailbox.take()
```

### `RGBMailbox.close`

<!-- signature -->

```text
RGBMailbox.close()
```

## Connector

Host connector base class. Implement open, send and cleanup with declared privileges. See [connectors](../CONNECTORS.md).

<!-- signature -->

```text
Connector()
```

[`src/opensentia/connectors/connection.py`](../../src/opensentia/connectors/connection.py)

### `Connector.open`

<!-- signature -->

```text
Connector.open(context)
```

### `Connector.send`

<!-- signature -->

```text
Connector.send(packet)
```

### `Connector.close`

<!-- signature -->

```text
Connector.close()
```

## connect

Bind a trusted connector to a mode, stream and source. Validate actual viewpoints and eye order.

<!-- signature -->

```text
connect(plugin, **options) -> Connection
```

[`src/opensentia/connectors/connection.py`](../../src/opensentia/connectors/connection.py)
