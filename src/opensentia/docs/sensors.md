# Sensing and receptor arrays

[Index](INDEX.md)

[Observer](observers.md#observer) exposes named sensor builders. The [field dictionary](config.md) gives their timing and modality defaults.

| Signal | Builder | Delivered content |
| --- | --- | --- |
| Camera | [add_camera](observers.md#observeradd_camera) | RGB or monochrome image codes |
| Compound vision | [add_receptors](observers.md#observeradd_receptors) | Relative linear responses from directed samples |
| Inertial | [add_imu](observers.md#observeradd_imu) | Local specific force in m/s² and angular rate in rad/s |
| Joint | [add_joint_sensor](observers.md#observeradd_joint_sensor) | Positions followed by rates |
| Echo | [add_echo](observers.md#observeradd_echo) | Accepted command copy |
| Microphone | [add_microphone](observers.md#observeradd_microphone) | Contact sound, central or paired |
| Touch | [add_touch](observers.md#observeradd_touch) | Pressure estimate in Pa at a body mount |
| Vibration | [add_vibration](observers.md#observeradd_vibration) | Contact-derived vibration at a body mount |

Session supports all these modalities with compatible physics. Batch supports instantaneous cameras and receptor arrays, IMU, joint state and echo. Direct receptors use rays. Environment sampling uses a common optical center. Receptor exposure lengths are whole physics steps shorter than the sample interval.

## Sensor

`kind` and `frame` are required. The selected kind determines the remaining fields. [Recipe fields](config.md) list timing and defaults. The modality methods such as `Observer.add_camera` expose typed options.

<!-- signature -->

```text
Sensor(kind=None, *args, **kwargs)
```

- `Sensor.device_key` — Mix adjacent user seeds before addressing consecutive device lanes.

[`sensing/modalities.py`](../sensing/modalities.py)

## ReceptorArray

Define receptor directions, origins, angles, weights and responses. Index arrays by receptor.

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

[`sensing/arrays.py`](../sensing/arrays.py)

### `ReceptorArray.timing`

<!-- signature -->

Return exposure lengths in ticks and noise standard deviations, one value per receptor.

```text
ReceptorArray.timing()
```

### `ReceptorArray.dome`

<!-- signature -->

Build a golden-angle distribution about local +Y over a cone of full width coverage_deg.

360 covers the sphere. Each origin is radius_m metres along its axis (zero at
the sensor center). Other keywords configure ReceptorArray response and sampling.

```text
ReceptorArray.dome(count, coverage_deg=180, *, radius_m=0.0, **kw)
```

### `ReceptorArray.grid`

<!-- signature -->

Place cell centers on a horizontal and vertical angular grid around local +Y.

span_deg gives the two full angles in degrees. The result is row-major, left to
right and top to bottom. Additional keywords are ReceptorArray parameters.

```text
ReceptorArray.grid(columns, rows, span_deg=(120, 80), **kw)
```

### `ReceptorArray.layout`

<!-- signature -->

Return local unit axes, origins (m), RGB gain, half angles (rad) and normalized weights.

The leading axis indexes receptors. Environment sampling requires a common origin.

```text
ReceptorArray.layout()
```

### `ReceptorArray.calibration`

<!-- signature -->

Describe the sampling method, response units, ray counts, longest exposure and layout hash.

```text
ReceptorArray.calibration()
```

### `ReceptorArray.rays`

<!-- signature -->

Return float32 [receptor, sample, 3, 4] rows in sensor coordinates.

The three vectors store origin in metres, unit direction and RGB response.
The fourth component of the origin stores the normalized ray weight.

```text
ReceptorArray.rays()
```
