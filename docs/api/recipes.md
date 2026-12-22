# Recipes and errors

[Python API](../API.md)

## Scene

Editable experiment definition binding a world, observers, rendering and actuators. Edit `scene.observer` for one observer or `scene.observers[name]` by name. See the [workflow](../API.md).

<!-- signature -->

```text
Scene(
    world: World,
    observer: Observer | None = None,
    *,
    observers: dict[str, Observer] | None = None,
    render: Render | str | dict | None = None,
    actuators: dict | None = None,
) -> None
```

`Scene.render`

[`src/opensentia/scene.py`](../../src/opensentia/scene.py)

### `Scene.example`

Load the packaged `flight` scene. Use `opensentia init same-now` for two independent recipes.

<!-- signature -->

```text
Scene.example(name: str = 'flight') -> Self
```

### `Scene.load`

Load YAML or JSON. Resolve mesh paths relative to the recipe. Only resolve plugins supplied explicitly by the host.

<!-- signature -->

```text
Scene.load(path: str | pathlib.Path, *, plugins=()) -> Self
```

### `Scene.save`

Write a new file. Rebind assets below the recipe directory by relative path and digest. Preserve plugin declarations and omit code and runtime history.

<!-- signature -->

```text
Scene.save(path: str | pathlib.Path) -> pathlib.Path
```

### `Scene.diff`

Compare definitions with expanded observer presets, eye order, asset digests, actions and rendering. No device starts. Check actual seeds and execution separately with `validate` or `env.manifest()`.

<!-- signature -->

```text
Scene.diff(other: Self) -> SceneDiff
```

### `Scene.validate`

`target="batch"` checks topology and devices across all rows. `plans["default"]` describes row zero and batch resources. Preflight may open devices without starting the solver. See `checks["warnings"]` for speed, thin bodies, mass ratios and queues, and `checks["queues"]` for periodic throughput, in-flight load, transfers and events per observer.

`read_interval` must align to physics steps. `periodic_block_bound` assumes synchronized worlds, an initial read at zero and periodic full drains. Budget separately for events, local resets and selective reads. Measure memory, transfer and throughput on the actual device.

<!-- signature -->

```text
Scene.validate(
    *,
    target: Literal['session', 'batch'] = 'session',
    count: int = 1,
    rigs: list[Observer] | tuple[Observer, ...] | None = None,
    capacity: int | None = None,
    read_interval: str | None = None,
    device: str = 'auto',
    devices: Devices | None = None,
    output: str = 'auto',
    stream_seed: int = 0,
    deterministic: bool = True,
) -> dict
```

### `Scene.run`

Start at time zero. Use `device` globally or `devices` per stage. Select automatic, NumPy, device or DLPack `output`. Set queue `mode`, `capacity` and `overflow` and host `inspection_capacity`. `deterministic` and `stream_seed` control repeatability and sensory randomness. Use `with` for cleanup.

<!-- signature -->

```text
Scene.run(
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
) -> Session
```

### `Scene.batch`

One observer per row with shared topology. Vary initial poses with `rigs`. Requires the `batch` extra and compatible hardware.

<!-- signature -->

```text
Scene.batch(
    count: int,
    *,
    rigs: list[Observer] | tuple[Observer, ...] | None = None,
    output: str = 'device',
    stream_seed: int = 0,
    deterministic: bool = True,
    capacity: int = 64,
) -> Batch
```

## SceneDiff

Path mapping returned by `scene.diff(other)`. A difference has `left` and `right` values, omitting an absent side.

<!-- signature -->

```text
SceneDiff(left: dict, right: dict)
```

[`src/opensentia/comparison.py`](../../src/opensentia/comparison.py)

### `SceneDiff.require_only`

`scene.diff(other).require_only("world.objects.table.friction")` requires change under the given path and equality elsewhere. Supply several paths or none for exact equality.

<!-- signature -->

```text
SceneDiff.require_only(*paths: str) -> None
```

## Render

`Render("realtime", shadows=True, samples=4)` selects quality. Use `options` for camera, lighting and materials. `shadows=False` disables supported shadows. Path tracing requires physical shadows.

<!-- signature -->

```text
Render(
    profile: str = 'flat3d',
    shadows: bool | str | None = None,
    samples: int | None = None,
    options: dict = <factory>,
) -> None
```

[`src/opensentia/execution.py`](../../src/opensentia/execution.py)

### `Render.parse`

<!-- signature -->

```text
Render.parse(value)
```

### `Render.to_dict`

<!-- signature -->

```text
Render.to_dict() -> dict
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

[`src/opensentia/execution.py`](../../src/opensentia/execution.py)

## ticks

Convert nonnegative integer ticks to a precise duration literal. `delay=ticks(240)` and `delay="5ms"` are equivalent.

<!-- signature -->

```text
ticks(value: int) -> str
```

[`src/opensentia/core/clock.py`](../../src/opensentia/core/clock.py)

## scene_schema

Get fields, units, presets, constraints and the ball example. Use `Scene.validate` for cross-field conditions.

<!-- signature -->

```text
scene_schema() -> dict
```

[`src/opensentia/schema.py`](../../src/opensentia/schema.py)

## SentiaError

`details` contains `code`, `field`, `witness`, `remedy` and `retriable`. Correct the input using the witness. After a fatal runtime error restore a good snapshot. See [troubleshooting](../CLI.md).

<!-- signature -->

```text
SentiaError(code, field, remedy, *, retry=False, **witness)
```

[`src/opensentia/errors.py`](../../src/opensentia/errors.py)
