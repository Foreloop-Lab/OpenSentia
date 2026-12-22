# Sessions and parallel worlds

[Python API](../API.md)

## Session

Single-world host. Use `with` for cleanup. Advance by duration, intervals, steps or ticks. `inspection_capacity` counts retained exposures. See [tutorials](../TUTORIALS.md).

<!-- signature -->

```text
Session(
    scene,
    *,
    device: str = 'auto',
    devices: Devices | None = None,
    output: str = 'auto',
    stream_seed: int = 0,
    deterministic: bool = True,
    mode: str = 'stream',
    capacity: int = 256,
    overflow: str = 'pause',
    inspection_capacity: int = 0,
) -> None
```

`Session.observer_branches` · `Session.tick` · `Session.time` · `Session.calibration` · `Session.branch_id` · `Session.render`

[`src/opensentia/sensing/session.py`](../../src/opensentia/sensing/session.py)

### `Session.observer_definition`

<!-- signature -->

```text
Session.observer_definition(observer: str | None = None) -> Observer
```

### `Session.camera`

Get a host query handle. Select a named stream when there are multiple cameras.

<!-- signature -->

```text
Session.camera(
    key: str | None = None,
    *,
    observer: str | None = None,
) -> CameraHandle
```

### `Session.port`

Get a named observer's sensory and action port. The host keeps advancement, diagnosis and recovery privileges.

<!-- signature -->

```text
Session.port(observer: str | None = None) -> Port
```

### `Session.read`

Read as the host. Acknowledgment progress is shared with [Port.read](signals.md#portread). Forward the same read to simultaneous viewers.

<!-- signature -->

```text
Session.read(
    *,
    since: Cursor | None = None,
    observer: str | None = None,
) -> Observation
```

### `Session.oldest_cursor`

<!-- signature -->

```text
Session.oldest_cursor(observer=None) -> Cursor
```

### `Session.stats`

Check unread and in-flight bytes, backlog and drops.

<!-- signature -->

```text
Session.stats(observer=None) -> dict
```

### `Session.record`

Write an observer's authorized signals to a new recording with `with`. Verify after closing. See [tutorials](../TUTORIALS.md).

<!-- signature -->

```text
Session.record(
    path,
    *,
    observer=None,
) -> contextlib.AbstractContextManager[None]
```

### `Session.act`

Submit a group of actions on behalf of the sole observer. See [Port.act](signals.md#portact) for axes and limits.

<!-- signature -->

```text
Session.act(
    **commands: float | dict[str, float | numpy.generic] | list[float] |
        tuple[float, ...] | numpy.ndarray | numpy.generic,
) -> None
```

### `Session.plan`

Get one observer's compiled plan. Compare the world, mounts and initial definition separately.

<!-- signature -->

```text
Session.plan(observer: str | None = None) -> Plan
```

### `Session.seed_report`

<!-- signature -->

```text
Session.seed_report(observer=None) -> dict
```

### `Session.manifest`

<!-- signature -->

```text
Session.manifest() -> dict
```

### `Session.advance`

Choose one of `ms`, `seconds`, `frames`, `steps` or `ticks`. Frames count intervals. End exactly on a physics step. Returns the executor.

<!-- signature -->

```text
Session.advance(
    *,
    ms: int | float | None = None,
    seconds: int | float | None = None,
    frames: int | None = None,
    steps: int | None = None,
    ticks: int | None = None,
) -> Self
```

### `Session.snapshot`

Capture privileged physical state, pending signals and plugin history. Keep it away from the agent.

<!-- signature -->

```text
Session.snapshot() -> dict
```

### `Session.restore`

Restore a snapshot. Pass matching `assets` or `plugins` for external resources. Missing or incompatible implementations fail.

<!-- signature -->

```text
Session.restore(
    snapshot,
    *,
    assets=(),
    inspection_capacity=0,
    plugins=(),
) -> Self
```

### `Session.fork`

Branch from the current state to vary actions after a shared past. Manage the returned session with its own `with`.

<!-- signature -->

```text
Session.fork() -> Self
```

## Batch

GPU executor for shared-topology worlds. Read, reset or copy by row. Identify samples by world and generation. See [independent resets](../TUTORIALS.md).

<!-- signature -->

```text
Batch(
    scene,
    count: int,
    *,
    rigs: list[Observer] | tuple[Observer, ...] | None = None,
    output='device',
    stream_seed=0,
    deterministic=True,
    capacity=64,
) -> None
```

`Batch.calibration` · `Batch.tick` · `Batch.world_ticks` · `Batch.generations` · `Batch.actions` · `Batch.time` · `Batch.definition_id`

[`src/opensentia/batch.py`](../../src/opensentia/batch.py)

### `Batch.seed_report`

<!-- signature -->

```text
Batch.seed_report() -> tuple[dict, ...]
```

### `Batch.calibration_for`

Request calibration by row. `batch.calibration` only describes row zero.

<!-- signature -->

```text
Batch.calibration_for(world) -> Calibration
```

### `Batch.act`

<!-- signature -->

```text
Batch.act(*, worlds=None, **commands) -> None
```

### `Batch.advance`

Choose one of `ms`, `seconds`, `frames`, `steps` or `ticks`. Frames count intervals. End exactly on a physics step. Returns the executor.

<!-- signature -->

```text
Batch.advance(
    *,
    ms: int | float | None = None,
    seconds: int | float | None = None,
    frames: int | None = None,
    steps: int | None = None,
    ticks: int | None = None,
) -> Self
```

### `Batch.read`

`worlds` defaults to all rows. Read one ready block with world indices, generations, timing and arrays. An empty mapping means no matching rows. Unselected rows remain queued.

<!-- signature -->

```text
Batch.read(worlds=None) -> collections.abc.Mapping[str, object]
```

### `Batch.drain`

Drain ready blocks without advancing simulation.

<!-- signature -->

```text
Batch.drain() -> collections.abc.Iterator[collections.abc.Mapping[str, object]]
```

### `Batch.reset`

Reset selected rows to local time zero, increasing generations and invalidating previous deliveries. Defaults to the whole batch.

<!-- signature -->

```text
Batch.reset(worlds=None) -> None
```

### `Batch.copy_world`

Copy source state to a target and update its generation. Check `worlds` and `generations` when reading.

<!-- signature -->

```text
Batch.copy_world(source, targets) -> None
```

### `Batch.plan`

<!-- signature -->

```text
Batch.plan(world: int = 0) -> Plan
```

### `Batch.plugin_report`

<!-- signature -->

```text
Batch.plugin_report() -> dict | None
```

### `Batch.snapshot`

<!-- signature -->

```text
Batch.snapshot() -> dict
```

### `Batch.restore`

<!-- signature -->

```text
Batch.restore(snapshot, *, assets=(), plugins=()) -> Self
```

### `Batch.fork`

Create an independent branch of the whole batch, including pending rows and perception history.

<!-- signature -->

```text
Batch.fork() -> Self
```
