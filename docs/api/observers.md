# Observers and sensors

[Python API](../API.md)

## Observer

Editable declaration. Start with `mono`, `stereo`, `head_eyes` or `compound`. `describe` compiles without sampling. See [observers](../OBSERVERS.md).

<!-- signature -->

```text
Observer(
    *,
    seed: int = 0,
    frames: dict | None = None,
    sensors: dict | None = None,
) -> None
```

[`src/opensentia/sensing/rig.py`](../../src/opensentia/sensing/rig.py)

### `Observer.to_dict`

<!-- signature -->

```text
Observer.to_dict() -> dict
```

### `Observer.parse`

<!-- signature -->

```text
Observer.parse(config: dict, *, plugins=()) -> Self
```

### `Observer.pipeline`

<!-- signature -->

```text
Observer.pipeline(target='rgb', *, policy=None) -> Pipeline
```

### `Observer.use`

Attach a plugin to a named input and choose an export name. See [perception plugins](../PLUGINS.md).

<!-- signature -->

```text
Observer.use(
    plugin,
    target='rgb',
    *,
    policy=None,
    **options: Unpack[NodeOptions],
) -> Self
```

### `Observer.export`

<!-- signature -->

```text
Observer.export(*names) -> Self
```

### `Observer.copy`

<!-- signature -->

```text
Observer.copy() -> Self
```

### `Observer.add_frame`

<!-- signature -->

```text
Observer.add_frame(name: str, **kwargs: Unpack[Placement]) -> Self
```

### `Observer.add_sensor`

<!-- signature -->

```text
Observer.add_sensor(
    name: str,
    kind: str,
    frame: str | None = None,
    **kwargs: object,
) -> Self
```

### `Observer.configure`

<!-- signature -->

```text
Observer.configure(name: str | None = None, **changes: object) -> Self
```

### `Observer.add_camera`

Append a camera. Choose focal length in pixels or field of view in degrees. Synchronous cameras share layout, phase and latency. See [fields](../CONFIG.md#sensorcamera).

<!-- signature -->

```text
Observer.add_camera(name: str, **kw: Unpack[CameraOptions]) -> Self
```

### `Observer.add_imu`

Sample local acceleration in m/s² and angular velocity in rad/s in the specified mount frame.

<!-- signature -->

```text
Observer.add_imu(name: str, **kw: Unpack[Mounted]) -> Self
```

### `Observer.add_microphone`

<!-- signature -->

```text
Observer.add_microphone(name: str, **kw: Unpack[AudioOptions]) -> Self
```

### `Observer.add_touch`

<!-- signature -->

```text
Observer.add_touch(name: str, body: str, **kw: Unpack[TouchOptions]) -> Self
```

### `Observer.add_vibration`

<!-- signature -->

```text
Observer.add_vibration(
    name: str,
    body: str,
    **kw: Unpack[VibrationOptions],
) -> Self
```

### `Observer.add_joint_sensor`

<!-- signature -->

```text
Observer.add_joint_sensor(
    name: str,
    frame: str,
    **kw: Unpack[TimingOptions],
) -> Self
```

### `Observer.add_echo`

Subscribe to a copy of accepted commands. Use a feedback sensor for actual joint motion.

<!-- signature -->

```text
Observer.add_echo(
    name: str,
    frame: str,
    **kw: Unpack[TimingOptions],
) -> Self
```

### `Observer.add_receptors`

<!-- signature -->

```text
Observer.add_receptors(
    name: str,
    receptors,
    **kw: Unpack[ArrayOptions],
) -> Self
```

### `Observer.mono`

Create one central view. Delivery is `[T,H,W,C]` without a synthetic eye axis.

<!-- signature -->

```text
Observer.mono(
    *,
    name: str = 'rgb',
    position_m: tuple[float, float, float] = (0, 0, 1.1),
    seed: int = 0,
    resolution: tuple[int, int] = (160, 120),
    frequency: int | None = None,
    delay: str = '0ms',
    **kw: Unpack[MonoPreset],
) -> Self
```

### `Observer.stereo`

The default `baseline=0.064` is in meters. Both eyes export as `rgb` in `[T,V,H,W,C]` order. `resolution` is width and height per eye. `frequency` sets sample rate and `delay` sets transmission time, e.g. `"5ms"`.

<!-- signature -->

```text
Observer.stereo(
    *,
    baseline: float = 0.064,
    position_m: tuple[float, float, float] = (0, 0, 1.1),
    seed: int = 0,
    group='rgb',
    eye_joint: Joint | None = None,
    resolution: tuple[int, int] = (160, 120),
    frequency: int | None = None,
    delay: str = '0ms',
    **kw: Unpack[StereoPreset],
) -> Self
```

### `Observer.head_eyes`

Control head and eyes independently by default. Select joints with `head_motion` and `eye_motion`. Read axis order and units from `port.actions`.

<!-- signature -->

```text
Observer.head_eyes(
    *,
    eye_motion: bool = True,
    head_motion: bool = True,
    baseline: float = 0.064,
    resolution: tuple[int, int] = (160, 120),
    frequency: int | None = None,
    delay: str = '0ms',
    **kw: Unpack[StereoOptions],
) -> Self
```

### `Observer.compound`

<!-- signature -->

```text
Observer.compound(
    *,
    receptors=4096,
    coverage_deg=180,
    name='compound',
    position_m: tuple[float, float, float] = (0, 0, 1.1),
    seed: int = 0,
    **kw: Unpack[CompoundPreset],
) -> Self
```

### `Observer.describe`

Compile for a world and device. Inspect layout, calibration and resources without producing samples.

<!-- signature -->

```text
Observer.describe(world, **options: Unpack[CompileOptions]) -> dict
```

## Frame

Mount pose and optional pivot relative to the parent, in meters and radians. A delivered image uses `RGBFrame`.

<!-- signature -->

```text
Frame(
    parent: str | None = None,
    position_m: tuple = (0.0, 0.0, 0.0),
    yaw_pitch_roll_rad: tuple = (0.0, 0.0, 0.0),
    pivot_m: tuple = (0.0, 0.0, 0.0),
    joint: Joint | None = None,
    trajectory: Trajectory | None = None,
    mount: str | None = None,
    link: str = 'base',
) -> None
```

[`src/opensentia/sensing/rig.py`](../../src/opensentia/sensing/rig.py)

## Joint

Translation axes precede rotation axes. Default velocity drives use m/s and rad/s. See [control](../TUTORIALS.md).

<!-- signature -->

```text
Joint(
    axes: tuple,
    translations: int = 0,
    limits: tuple = (),
    drive: Drive = <factory>,
    initial: tuple = (),
    velocity: tuple = (),
) -> None
```

`Joint.axis_names`

[`src/opensentia/sensing/rig.py`](../../src/opensentia/sensing/rig.py)

### `Joint.rotation`

<!-- signature -->

```text
Joint.rotation(axes=('yaw', 'pitch', 'roll'), **kwargs)
```

### `Joint.translation`

<!-- signature -->

```text
Joint.translation(axes=('x', 'y', 'z'), **kwargs)
```

### `Joint.free`

<!-- signature -->

```text
Joint.free(**kwargs)
```

## Drive

Kinematic speed, acceleration, delay and noise. Durations use `ms`, `s` or `ticks` with 1/48000 s precision. Target and velocity control have distinct semantics.

<!-- signature -->

```text
Drive(
    mode: str = 'velocity',
    max_speed: float = 8.0,
    max_acceleration: float = 50.0,
    delay: str = '0ms',
    noise_std: float = 0.0,
) -> None
```

[`src/opensentia/sensing/rig.py`](../../src/opensentia/sensing/rig.py)

## Trajectory

Host-prescribed time and pose sequence for exact camera paths. Leave the same node free of controllable joints.

<!-- signature -->

```text
Trajectory(
    ticks: tuple,
    positions_m: tuple,
    yaw_pitch_roll_rad: tuple = (),
) -> None
```

[`src/opensentia/sensing/trajectory.py`](../../src/opensentia/sensing/trajectory.py)

### `Trajectory.sample`

<!-- signature -->

```text
Trajectory.sample(tick)
```

## Sensor

Sensor declaration. Prefer modality helpers such as `Observer.add_camera`. Check [recipe fields](../CONFIG.md) for timing and constraints.

<!-- signature -->

```text
Sensor(kind=None, *args, **kwargs)
```

`Sensor.device_key`

[`src/opensentia/sensing/modalities.py`](../../src/opensentia/sensing/modalities.py)

## ReceptorArray

Define receptor directions, origins, angles, weights and responses. Index arrays by receptor. See [compound eyes](../OBSERVERS.md).

<!-- signature -->

```text
ReceptorArray(
    directions: tuple,
    origins_m: tuple = (0.0, 0.0, 0.0),
    acceptance_deg: object = 0.0,
    samples: int = 1,
    weights: tuple = (),
    gain: object = 1.0,
    sensitivity: tuple = (1.0, 1.0, 1.0),
    channels: int = 3,
    exposure_ticks: object = 0,
    noise_std: object = 0.0,
    method: str = 'direct',
    face_px: int = 128,
) -> None
```

[`src/opensentia/sensing/arrays.py`](../../src/opensentia/sensing/arrays.py)

### `ReceptorArray.timing`

<!-- signature -->

```text
ReceptorArray.timing()
```

### `ReceptorArray.dome`

<!-- signature -->

```text
ReceptorArray.dome(count, coverage_deg=180, *, radius_m=0.0, **kw)
```

### `ReceptorArray.grid`

<!-- signature -->

```text
ReceptorArray.grid(columns, rows, span_deg=(120, 80), **kw)
```

### `ReceptorArray.layout`

<!-- signature -->

```text
ReceptorArray.layout()
```

### `ReceptorArray.calibration`

<!-- signature -->

```text
ReceptorArray.calibration()
```

### `ReceptorArray.rays`

<!-- signature -->

```text
ReceptorArray.rays()
```

## Actuator

Body actuator. Apply world force in N or torque in N·m through an authorized port. Positive `duration` is required. Optional `delay` and duration must be exact multiples of the physics step.

<!-- signature -->

```text
Actuator(
    body: str,
    kind: str,
    limit: float,
    duration: str,
    delay: str = '0ms',
) -> None
```

[`src/opensentia/sensing/actions.py`](../../src/opensentia/sensing/actions.py)

### `Actuator.validate`

<!-- signature -->

```text
Actuator.validate(world)
```

### `Actuator.prepare`

<!-- signature -->

```text
Actuator.prepare(value)
```
