# Recording, replay and recovery

[Index](INDEX.md)

[Session.record](execution.md#sessionrecord) writes one observer's authorized deliveries and read receipts to a new `.osr` file. Integrity covers the recording. Model inputs and internal model state are outside this file. A recording can be read without the original plugins. GPU recording can transfer data to the host.

[Snapshots](execution.md#sessionsnapshot) capture privileged state including in-flight signals and plugin history. Restoration requires matching resources and plugin implementations. [Forking](execution.md#sessionfork) creates an independent live branch. A new branch has its own identity and cursors. Batch additionally supports row reset and copy.

[Time boundaries](timing.md) · [Replay command](cli.md#replay) · [Branch example](../examples/fork.py)

## Recording

Open an ordinary recording and verify every stream. Select exposure ends with `rgb_at`. Build the index with `verify(index_rgb=True)`.

<!-- signature -->

```text
Recording(path, *, stream=None) -> None
```

- `Recording.calibration` — Copy the public calibration bound to the recorded branch.
- `Recording.render_reference` — Copy the selected image source's recorded rendering reference.
- `Recording.stream` — Return the selected image stream if available.
- `Recording.branch_id` — Identify the recorded delivery branch.
- `Recording.observer` — Return the recorded observer name.
- `Recording.read_receipts` — All recorded reads, including lookbacks.
- `Recording.rgb_ticks` — Ordered exposure ends in local clock ticks, never inferred from frame rate.

[`recording.py`](../recording.py)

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
