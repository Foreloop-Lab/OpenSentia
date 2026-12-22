# Scene recipes

[CLI](CLI.md) · [Python](API.md) · [Loader](../src/opensentia/scene.py) · [Schema](../src/opensentia/schema.py)

## Minimal experiment

Save as `ball.yaml` and run `opensentia validate ball.yaml --device cpu`. JSON also works. Match the version from `opensentia schema scene --json`.

```yaml
schema: opensentia.scene/0.0.1alpha0
world:
  backend: reference
  gravity: [0, 0, 0]
objects:
  ball:
    kind: sphere
    position_m: [0, 1, 1.1]
    parameters: {radius_m: 0.08}
observer:
  preset: stereo
  resolution: [96, 64]
  frequency: 60
  delay: 5ms
render: flat3d
```

## Top-level keys

| Key | Usage |
| --- | --- |
| `schema` | Use the exact supported version |
| `world` | `reference` is the default even with optional packages installed. `mujoco` requires the physics extra |
| `objects` | Map names to `kind`, `position_m` and optional parameters. See `shapes` and `reference_shapes` in `schema scene` |
| `assets` | Local `path` below the recipe directory, `limits`, `scale`, `up` and `origin`. Use `asset` in place of `kind` and specify `collision` separately. See [bridge](../examples/bridge.yaml) |
| `observer` | Defaults to stereo. Choose `mono`, `stereo`, `head_eyes` or `compound`. Specify width then height. Default height 1.1 m, stereo baseline 0.064 m |
| `observers` | Named mapping exclusive with `observer`. Graphs have `frames` and `sensors` with optional `order` and `flow`. Synchronous cameras share layout and clock, using explicit or declaration order |
| `actuators` | Map commands to bodies and limits, grouped by observer when needed. Rigid bodies require `duration` with optional `delay`. Joints use `drive.delay`. Use `10ms`, `0.01s` or `480ticks` |
| `render` | Profile name or overrides with `profile`. Check effective sampling and device. Compound receptors cannot use path tracing. See [rendering](ENVIRONMENT.md) |

Align `physics_hz`, `frame_hz` and sensor `frequency` to 48,000 ticks/s. Phase must be below the period. Choose either `focal_px` or field of view. Each dimension is 32–4,096 px per eye, subject to device, layers and samples. Only the host authorizes plugin execution.

## Correct a failed validation

In a fresh directory run `opensentia init flight` and change `observer.delay` from `5ms` to −1. Run `opensentia validate flight.yaml --device cpu --json`. Expect exit 2, `field` naming `observer.delay` and `witness.actual` of −1. Correct it to `1040ticks` and run the following.

```bash
opensentia validate flight.yaml --device cpu --json
opensentia run flight.yaml --device cpu --frames 35 --out custom --json
opensentia verify custom --json
```

Expect `checks.simulated_steps` of 0, matching `plans.default.digest` and `plan_digest`, 34 arrived pairs, 2 in transit and `dropped_batches` of 0. Adding both `observer` and `observers` must fail.

[Automation](../tools/agent_example.py) uses the current interpreter in an empty directory. Research assistants may inspect host reports with authorization. Experimental agents receive only their port's authorized inputs.

## Field dictionary

Generated from `scene_schema()` with base defaults. `required` means a caller or preset must supply a value. `sensor` contains common fields. Modality tables show differences. Presets, geometry and validation determine effective values. `render.defaults` is the base for profile-specific options. See [updating the reference](CONTRIBUTING.md).

<!-- fields -->

### `world`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `preset` | `str` | `"empty"` |  |
| `backend` | `str` | `"reference"` |  |
| `gravity` | `tuple` | `[0.0, 0.0, -9.81]` | m_s2 |
| `floor_z_m` | `float \| None` | `0.0` | m |
| `physics_hz` | `int` | `1200` | hz |
| `frame_hz` | `int` | `60` | hz |
| `seed` | `int` | `0` |  |
| `background_rgb` | `tuple` | `[24, 35, 47]` |  |
| `light_gain` | `float` | `1.0` |  |
| `grid_m` | `float` | `0.25` | m |
| `grid_offset_m` | `tuple` | `[0.0, 0.0, 0.0]` | m |

### `body`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `kind` | `str` | `required` |  |
| `position_m` | `tuple` | `required` | m |
| `parameters` | `dict` | `{}` |  |
| `angles_rad` | `tuple` | `[0.0, 0.0, 0.0]` | rad |
| `velocity_m_s` | `tuple` | `[0.0, 0.0, 0.0]` | m_s |
| `angular_rad_s` | `tuple` | `[0.0, 0.0, 0.0]` | rad_s |
| `mobility` | `str` | `""` |  |
| `density_kg_m3` | `float` | `600.0` | kg_m3 |
| `rgb` | `tuple` | `[101, 148, 175]` |  |
| `profile` | `str` | `"hard"` |  |
| `friction` | `tuple` | `[0.7, 0.005, 0.0001]` |  |
| `contact` | `bool` | `true` |  |
| `visible` | `bool` | `true` |  |
| `joint_position` | `float` | `0.0` |  |
| `joint_speed` | `float` | `0.0` |  |
| `seed` | `int` | `0` |  |
| `roughness` | `float \| None` | `null` |  |
| `colliders` | `tuple` | `[]` |  |
| `mass_kg` | `float \| None` | `null` | kg |
| `center_of_mass_m` | `tuple \| None` | `null` | m |
| `inertia_kg_m2` | `tuple \| None` | `null` | kg_m2 |
| `inertia_from_mesh` | `bool` | `false` |  |

### `actuator`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `body` | `str` | `required` |  |
| `kind` | `str` | `required` |  |
| `limit` | `float` | `required` |  |
| `duration` | `str` | `required` | duration |
| `delay` | `str` | `"0ms"` | duration |

### `asset.limits`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `bytes` | `int` | `134217728` |  |
| `texture_edge` | `int` | `8192` |  |
| `pixels` | `int` | `67108864` |  |
| `triangles` | `int` | `250000` |  |

### `observer.frame`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `parent` | `str \| None` | `null` |  |
| `position_m` | `tuple` | `[0.0, 0.0, 0.0]` | m |
| `yaw_pitch_roll_rad` | `tuple` | `[0.0, 0.0, 0.0]` | rad |
| `pivot_m` | `tuple` | `[0.0, 0.0, 0.0]` | m |
| `joint` | `opensentia.sensing.rig.Joint \| None` | `null` |  |
| `trajectory` | `opensentia.sensing.trajectory.Trajectory \| None` | `null` |  |
| `mount` | `str \| None` | `null` |  |
| `link` | `str` | `"base"` |  |

### `observer.joint`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `axes` | `tuple` | `required` |  |
| `translations` | `int` | `0` |  |
| `limits` | `tuple` | `[]` |  |
| `drive` | `opensentia.sensing.rig.Drive` | `{"mode": "velocity", "max_speed": 8.0, "max_acceleration": 50.0, "delay": "0ms", "noise_std": 0.0}` |  |
| `initial` | `tuple` | `[]` |  |
| `velocity` | `tuple` | `[]` |  |

### `observer.drive`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `mode` | `str` | `"velocity"` |  |
| `max_speed` | `float` | `8.0` |  |
| `max_acceleration` | `float` | `50.0` |  |
| `delay` | `str` | `"0ms"` | duration |
| `noise_std` | `float` | `0.0` |  |

### `sensor`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `kind` | `str` | `required` |  |
| `frame` | `str` | `required` |  |
| `frequency` | `int \| None` | `null` | hz |
| `delay` | `str` | `"0ms"` | duration |
| `processing_ticks` | `int` | `0` | ticks |
| `noise_std` | `float` | `0.0` |  |
| `phase_ticks` | `int` | `0` | ticks |
| `quantization` | `float` | `0.0` |  |
| `seed` | `int \| None` | `null` |  |

### `sensor.camera`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `group` | `str \| None` | `null` |  |
| `resolution` | `tuple` | `[160, 120]` | px |
| `vfov_deg` | `float \| None` | `null` | deg |
| `hfov_deg` | `float \| None` | `null` | deg |
| `focal_px` | `tuple \| None` | `null` | px |
| `principal_px` | `tuple \| None` | `null` | px |
| `color` | `str` | `"rgb"` |  |
| `render` | `object` | `null` |  |

### `sensor.receptors`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `receptors` | `object` | `null` |  |
| `render` | `str \| None` | `null` |  |

### `sensor.sound`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `ear_spacing_m` | `float` | `0.0` | m |
| `audio_range_m` | `float` | `100.0` | m |
| `audio_limit` | `float` | `1.0` |  |

### `sensor.touch`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `contact_mount` | `str \| None` | `null` |  |
| `pressure_area_m2` | `float` | `0.01` |  |
| `response_s` | `float` | `0.003` | s |
| `pressure_limit_pa` | `float` | `50000.0` | pa |

### `sensor.vibration`

| `key` | `type` | `default` | `unit` |
| --- | --- | --- | --- |
| `contact_mount` | `str \| None` | `null` |  |
| `vibration_limit` | `float` | `50.0` |  |

### `render.defaults`

```json
{
  "profiles": [
    "mono2d",
    "color2d",
    "flat3d",
    "pbr",
    "realtime",
    "pathtraced",
    "lit3d"
  ],
  "defaults": {
    "dimension": 3,
    "projection": "perspective",
    "backend": "cpu",
    "device": "cpu",
    "integrator": "flat",
    "color": "albedo",
    "lights": false,
    "shadows": "off",
    "seed": 0,
    "materials": {},
    "sampling": {
      "spp": 1
    },
    "postprocess": {
      "exposure_ev": 0
    }
  },
  "controls": {
    "samples": "positive integer samples per pixel",
    "shadows": "boolean or supported mode"
  }
}
```
