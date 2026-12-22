# Execution and devices

[Index](INDEX.md)

[Scene.validate](worlds.md#scenevalidate) resolves resources, layouts and clock constraints without sampling. It may open devices. Session accepts separate physics, rendering and sensor policies. Explicit unavailable requests fail. Automatic selection records effective devices and reasons in `execution`.

The `batch` extra supports 1–128 homogeneous GPU worlds with compatible NVIDIA Vulkan/CUDA sharing. Each row has its own local clock, commands, seeds and delivery generation. Selected reads leave other rows queued. `capacity` bounds arrived unread blocks separately from in-flight results.

[Plans](interfaces.md#returned-objects) · [Signals](data.md) · [Recording and recovery](recording.md) · [Fork example](../examples/fork.py)

## Session

Single-world host. Use `with` for cleanup. Advance by duration, intervals, steps or ticks. `inspection_capacity` counts retained exposures.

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

- `Session.observer_branches` — Read-only host routing identities, without live sampling objects.
- `Session.tick` — Return the local simulation time in 48,000 Hz ticks.
- `Session.time` — Return elapsed simulation time in seconds.
- `Session.calibration` — Return the single observer's public signal and action geometry.
- `Session.branch_id` — Identify the single observer's current delivery branch.
- `Session.render` — Copy the resolved global rendering options, if visual sources exist.
- `Session.execution` — A detached report of selected devices, policies and fallback reasons.

[`sensing/session.py`](../sensing/session.py)

### `Session.observer_definition`

<!-- signature -->

Return an editable copy for constructing another environment.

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

Read as the host. Acknowledgment progress is shared with [Port.read](data.md#portread). Forward the same read to simultaneous viewers.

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

Return the earliest retained cursor for this observer and branch.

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

Write an observer's authorized signals to a new recording with `with`. Verify after closing.

<!-- signature -->

```text
Session.record(
    path,
    *,
    observer=None,
) -> contextlib.AbstractContextManager[None]
```

### `Session.act`

Submit a group of actions on behalf of the sole observer. See [Port.act](data.md#portact) for axes and limits.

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

Inspect effective sensor seeds, including explicit overrides.

```text
Session.seed_report(observer=None) -> dict
```

### `Session.manifest`

<!-- signature -->

Copy the host execution report with definitions, devices and provenance.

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

### `Session.close`

<!-- signature -->

Release environment resources once. Later simulation calls fail. Outstanding leases survive.

```text
Session.close()
```

## Batch

GPU executor for shared-topology worlds. Read, reset or copy by row. Identify samples by world and generation.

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

- `Batch.calibration` — Return public calibration bound to row zero.
- `Batch.tick` — Return the global scheduler tick at 48,000 Hz.
- `Batch.world_ticks` — Return local ticks since each row's origin.
- `Batch.generations` — Identify replacement generations in row order.
- `Batch.actions` — Copy the public command limits and units.
- `Batch.time` — Return global scheduler time in seconds. World ages can differ after reset.
- `Batch.definition_id` — Identify the complete host batch definition.
- `Batch.execution` — A detached report of selected devices, policies and fallback reasons.

[`batch.py`](../batch.py)

### `Batch.seed_report`

<!-- signature -->

Return effective sensor seeds in world row order.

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

Submit commands for all worlds or a distinct subset at the current scheduler tick.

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

Inspect the compiled host plan for one current row.

```text
Batch.plan(world: int = 0) -> Plan
```

### `Batch.plugin_report`

<!-- signature -->

Inspect plugin execution and transfer details if a graph is active.

```text
Batch.plugin_report() -> dict | None
```

### `Batch.snapshot`

<!-- signature -->

Serialize privileged state including pending rows and plugin history.

```text
Batch.snapshot() -> dict
```

### `Batch.restore`

<!-- signature -->

Restore a sealed batch with matching resources on a compatible device.

```text
Batch.restore(snapshot, *, assets=(), plugins=()) -> Self
```

### `Batch.fork`

Create an independent branch of the whole batch, including pending rows and perception history.

<!-- signature -->

```text
Batch.fork() -> Self
```

### `Batch.close`

<!-- signature -->

Release environment resources once. Later simulation calls fail. Outstanding leases survive.

```text
Batch.close()
```

## Devices

`Devices(physics="cpu", rendering="gpu")` combines CPU physics with GPU rendering. Optical sensors must share the rendering device.

<!-- signature -->

```text
Devices(
    physics: str = 'auto',
    rendering: str = 'auto',
    sensors: str = 'auto',
) -> None
```

[`execution.py`](../execution.py)

## SentiaError

`details` contains `code`, `field`, `witness`, `remedy` and `retriable`. Correct the input using the witness. After a fatal runtime error restore a good snapshot.

<!-- signature -->

```text
SentiaError(code, field, remedy, *, retry=False, **witness)
```

[`errors.py`](../errors.py)
