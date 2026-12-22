# Worlds and scenes

[Index](INDEX.md)

An editable Scene binds a World to one observer or a mapping of named observers. The host can load and save JSON or YAML, compare definitions and compile a plan without sampling. World coordinates use metres with X right, Y forward and Z up. Body dimensions are full lengths. Rotations are in radians unless a field explicitly uses degrees.

[Recipe fields and shape names](config.md) · [Physical response](physics.md) · [Execution](execution.md) · [Frame timing](timing.md)

## Scene

Editable experiment definition binding a world, observers, rendering and actuators. Edit `scene.observer` for one observer or `scene.observers[name]` by name.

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

- `Scene.render` — Edit the scene-wide visual profile independently of runtime device selection.

[`scene.py`](../scene.py)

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

## World

Right-handed coordinates with X right, Y forward and Z up. Place bodies with `add` and bind a separate appearance with `add_mesh`.

<!-- signature -->

```text
World(
    preset: str = 'empty',
    backend: str = 'reference',
    gravity: tuple = (0.0, 0.0, -9.81),
    floor_z_m: float | None = 0.0,
    physics_hz: int = 1200,
    frame_hz: int = 60,
    seed: int = 0,
    objects: dict[str, Body] = <factory>,
    background_rgb: tuple = (24, 35, 47),
    light_gain: float = 1.0,
    grid_m: float = 0.25,
    grid_offset_m: tuple = (0.0, 0.0, 0.0),
) -> None
```

- `World.visuals` — Copy the mapping of body names to immutable mesh assets.
- `World.digest` — Identify the canonical world definition including visual asset IDs.

[`worlds/layout.py`](../worlds/layout.py)

### `World.add`

`position_m` is the body origin in world meters. Set dimensions in `parameters` and motion type in `mobility`. Return the updated definition.

<!-- signature -->

```text
World.add(name: str, body: Body) -> Self
```

### `World.add_sphere`

Use center and radius in meters. `color` takes an RGB byte triple or `#RRGGBB`.

<!-- signature -->

```text
World.add_sphere(
    name: str,
    *,
    position: tuple[float, float, float],
    radius: float = 0.04,
    color: str | tuple[int, int, int] = (101, 148, 175),
    **options: Unpack[ShapeOptions],
) -> Self
```

Named options include `angles_rad`, `velocity_m_s`, `angular_rad_s`, `mobility`, `density_kg_m3`, `profile`, `friction`, `contact`, `visible`, `joint_position`, `joint_speed`, `seed`, `roughness`, `mass_kg`, `center_of_mass_m`, `inertia_kg_m2`.

### `World.add_box`

Use center and full X, Y and Z lengths. Fixed by default. Moving boxes require MuJoCo.

<!-- signature -->

```text
World.add_box(
    name: str,
    *,
    position: tuple[float, float, float],
    size: tuple[float, float, float] = (0.12, 0.12, 0.12),
    color: str | tuple[int, int, int] = (101, 148, 175),
    **options: Unpack[ShapeOptions],
) -> Self
```

Named options include `angles_rad`, `velocity_m_s`, `angular_rad_s`, `mobility`, `density_kg_m3`, `profile`, `friction`, `contact`, `visible`, `joint_position`, `joint_speed`, `seed`, `roughness`, `mass_kg`, `center_of_mass_m`, `inertia_kg_m2`.

### `World.add_capsule`

Use center, radius and straight length between the hemispheres. Requires MuJoCo.

<!-- signature -->

```text
World.add_capsule(
    name: str,
    *,
    position: tuple[float, float, float],
    radius: float = 0.03,
    shaft: float = 0.1,
    color: str | tuple[int, int, int] = (101, 148, 175),
    **options: Unpack[ShapeOptions],
) -> Self
```

Named options include `angles_rad`, `velocity_m_s`, `angular_rad_s`, `mobility`, `density_kg_m3`, `profile`, `friction`, `contact`, `visible`, `joint_position`, `joint_speed`, `seed`, `roughness`, `mass_kg`, `center_of_mass_m`, `inertia_kg_m2`.

### `World.add_mesh`

Bind appearance and collision proxies independently. Empty `collision` gives no basis for inferring contact from appearance. Inspect scale and mass sources on the host.

<!-- signature -->

```text
World.add_mesh(
    name: str,
    asset,
    position: tuple[float, float, float],
    *,
    collision=(),
    inertia_from_mesh: bool = False,
    **options: Unpack[ShapeOptions],
) -> Self
```

Named options include `angles_rad`, `velocity_m_s`, `angular_rad_s`, `mobility`, `density_kg_m3`, `profile`, `friction`, `contact`, `visible`, `joint_position`, `joint_speed`, `seed`, `roughness`, `mass_kg`, `center_of_mass_m`, `inertia_kg_m2`.

### `World.change`

<!-- signature -->

Return a modified world with a new definition, retaining visual resources.

```text
World.change(name, **fields) -> Self
```

### `World.load`

<!-- signature -->

Load a versioned world definition with matching external mesh assets.

```text
World.load(path, *, assets=()) -> Self
```

### `World.parse`

<!-- signature -->

Validate a world mapping and bind referenced assets by identity.

```text
World.parse(data, *, assets=()) -> Self
```

### `World.to_dict`

<!-- signature -->

Serialize world definitions and mesh IDs without mutable simulation state.

```text
World.to_dict() -> dict
```

### `World.build`

<!-- signature -->

Compile an independent copy. Mutating a builder cannot alter a running engine.

```text
World.build() -> Engine
```

## Body

Specify position at the body origin. Mass, center of mass, inertia and visual center are distinct.

<!-- signature -->

```text
Body(
    kind: str,
    position_m: tuple,
    parameters: dict = <factory>,
    angles_rad: tuple = (0.0, 0.0, 0.0),
    velocity_m_s: tuple = (0.0, 0.0, 0.0),
    angular_rad_s: tuple = (0.0, 0.0, 0.0),
    mobility: str = '',
    density_kg_m3: float = 600.0,
    rgb: tuple = (101, 148, 175),
    profile: str = 'hard',
    friction: tuple = (0.7, 0.005, 0.0001),
    contact: bool = True,
    visible: bool = True,
    joint_position: float = 0.0,
    joint_speed: float = 0.0,
    seed: int = 0,
    roughness: float | None = None,
    colliders: tuple = (),
    visual_id: str | None = None,
    mass_kg: float | None = None,
    center_of_mass_m: tuple | None = None,
    inertia_kg_m2: tuple | None = None,
    inertia_from_mesh: bool = False,
) -> None
```

- `Body.has_inertial_override` — Whether any of mass, center of mass or inertia was supplied explicitly.

[`worlds/layout.py`](../worlds/layout.py)

## environment

Build a named world. Check backend geometry and contact support first.

<!-- signature -->

```text
environment(name, *, backend=None, seed=0) -> World
```

[`worlds/layout.py`](../worlds/layout.py)

## SceneDiff

Path mapping returned by `scene.diff(other)`. A difference has `left` and `right` values, omitting an absent side.

<!-- signature -->

```text
SceneDiff(left: dict, right: dict)
```

[`comparison.py`](../comparison.py)

### `SceneDiff.require_only`

`scene.diff(other).require_only("world.objects.table.friction")` requires change under the given path and equality elsewhere. Supply several paths or none for exact equality.

<!-- signature -->

```text
SceneDiff.require_only(*paths: str) -> None
```

## scene_schema

Get fields, units, presets, constraints and the ball example. Use `Scene.validate` for cross-field conditions.

<!-- signature -->

```text
scene_schema() -> dict
```

[`schema.py`](../schema.py)
