# Observers and motion

[Index](INDEX.md)

A rig is a tree of parent-relative frames. Each frame may have a prescribed trajectory or a controlled joint. A body mount follows a physical link. Multiple observers in Session share the world clock and have distinct ports. Batch supports one rig per row with shared topology and independent motion. Physical body mounts require Session.

The built-in rigs cover mono, stereo, moving heads and eyes, and compound vision. Independent sensors may be attached to any configured frame. Cameras in one group have a common layout and timing. View order follows declaration or the explicit sensor order.

[Sensor types](sensors.md) · [Port actions](data.md#portact) · [Motion example](../examples/fork.py)

## Observer

Editable declaration. Start with `mono`, `stereo`, `head_eyes` or `compound`. `describe` compiles without sampling.

<!-- signature -->

```text
Observer(
    *,
    seed: int = 0,
    frames: dict | None = None,
    sensors: dict | None = None,
) -> None
```

[`sensing/rig.py`](../sensing/rig.py)

### `Observer.to_dict`

<!-- signature -->

Encode the ordered rig and optional flow without runtime history.

```text
Observer.to_dict() -> dict
```

### `Observer.parse`

<!-- signature -->

Parse a preset or explicit frame graph. Only supplied plugins are trusted.

```text
Observer.parse(config: dict, *, plugins=()) -> Self
```

### `Observer.pipeline`

<!-- signature -->

Begin a graph at a named source. Export permitted outputs explicitly.

```text
Observer.pipeline(target='rgb', *, policy=None) -> Pipeline
```

### `Observer.use`

Attach a plugin to a named input and choose an export name.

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

Named options include `name`, `names`, `joint`, `processing_ticks`, `delay_ticks`, `device`, `origin_radius_m`.

### `Observer.export`

<!-- signature -->

Restrict delivery to the named graph outputs.

```text
Observer.export(*names) -> Self
```

### `Observer.copy`

<!-- signature -->

Make an independent editable definition.

```text
Observer.copy() -> Self
```

### `Observer.add_frame`

<!-- signature -->

Add a local transform in metres and radians. Choose one parent or body mount and at most one controller.

```text
Observer.add_frame(name: str, **kwargs: Unpack[Placement]) -> Self
```

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `position_m`.

### `Observer.add_sensor`

<!-- signature -->

Attach a sensor to an existing frame or define a new placement inline.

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

Replace placement or sensor parameters on a named node.

```text
Observer.configure(name: str | None = None, **changes: object) -> Self
```

### `Observer.add_camera`

Append a camera. Choose focal length in pixels or field of view in degrees. Synchronous cameras share layout, phase and latency.

<!-- signature -->

```text
Observer.add_camera(name: str, **kw: Unpack[CameraOptions]) -> Self
```

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `position_m`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`, `frame`, `vfov_deg`, `hfov_deg`, `focal_px`, `principal_px`, `color`, `render`, `resolution`, `group`.

### `Observer.add_imu`

Sample local acceleration in m/s² and angular velocity in rad/s in the specified mount frame.

<!-- signature -->

```text
Observer.add_imu(name: str, **kw: Unpack[Mounted]) -> Self
```

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `position_m`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`, `frame`.

### `Observer.add_microphone`

<!-- signature -->

Add contact sound samples. Ear spacing is in metres.

```text
Observer.add_microphone(name: str, **kw: Unpack[AudioOptions]) -> Self
```

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `position_m`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`, `frame`, `ear_spacing_m`, `audio_range_m`, `audio_limit`.

### `Observer.add_touch`

<!-- signature -->

Measure pressure in Pa at a body contact mount.

```text
Observer.add_touch(name: str, body: str, **kw: Unpack[TouchOptions]) -> Self
```

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `position_m`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`, `frame`, `pressure_area_m2`, `response_s`, `pressure_limit_pa`.

### `Observer.add_vibration`

<!-- signature -->

Sense contact vibration on the selected body.

```text
Observer.add_vibration(
    name: str,
    body: str,
    **kw: Unpack[VibrationOptions],
) -> Self
```

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `position_m`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`, `frame`, `vibration_limit`.

### `Observer.add_joint_sensor`

<!-- signature -->

Sample joint coordinates and rates on a controlled frame.

```text
Observer.add_joint_sensor(
    name: str,
    frame: str,
    **kw: Unpack[TimingOptions],
) -> Self
```

Named options include `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`.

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

Named options include `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`.

### `Observer.add_receptors`

<!-- signature -->

Attach a calibrated array of directed samples to a frame.

```text
Observer.add_receptors(
    name: str,
    receptors,
    **kw: Unpack[ArrayOptions],
) -> Self
```

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `position_m`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `seed`, `frame`, `render`.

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

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `vfov_deg`, `hfov_deg`, `focal_px`, `principal_px`, `color`, `render`, `group`.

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

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `vfov_deg`, `hfov_deg`, `focal_px`, `principal_px`, `color`, `render`.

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

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `vfov_deg`, `hfov_deg`, `focal_px`, `principal_px`, `color`, `render`, `group`, `position_m`, `seed`, `eye_joint`.

### `Observer.compound`

<!-- signature -->

Sample a receptor array or a dome with the requested count and angular coverage in degrees.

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

Named options include `parent`, `yaw_pitch_roll_rad`, `pivot_m`, `joint`, `trajectory`, `mount`, `link`, `processing_ticks`, `noise_std`, `quantization`, `phase_ticks`, `frequency`, `delay`, `render`.

### `Observer.describe`

Compile for a world and device. Inspect layout, calibration and resources without producing samples.

<!-- signature -->

```text
Observer.describe(world, **options: Unpack[CompileOptions]) -> dict
```

Named options include `render`, `device`, `output`, `actuators`, `devices`, `deterministic`, `name`, `stream_seed`.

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

[`sensing/rig.py`](../sensing/rig.py)

## Joint

Translation axes precede rotation axes. Default velocity drives use m/s and rad/s.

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

- `Joint.axis_names` — Return ordered names for canonical local axes, or an empty tuple for a custom basis.

[`sensing/rig.py`](../sensing/rig.py)

### `Joint.rotation`

<!-- signature -->

Build a rotation joint on ordered local axes. Angles are radians and rates are rad/s.

```text
Joint.rotation(axes=('yaw', 'pitch', 'roll'), **kwargs)
```

### `Joint.translation`

<!-- signature -->

Build a translation joint on ordered local axes. Positions are metres and rates are m/s.

```text
Joint.translation(axes=('x', 'y', 'z'), **kwargs)
```

### `Joint.free`

<!-- signature -->

Build six coordinates in x, y, z (m), yaw, pitch, roll (rad) order with Joint options.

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

[`sensing/rig.py`](../sensing/rig.py)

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

[`sensing/trajectory.py`](../sensing/trajectory.py)

### `Trajectory.sample`

<!-- signature -->

Return pose and incoming rates. No motion has elapsed at tick zero.

```text
Trajectory.sample(tick)
```
