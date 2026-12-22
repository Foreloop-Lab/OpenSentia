# Recipe field dictionary

[Index](INDEX.md) · [Scenes](worlds.md)

Generated from `scene_schema()` with base defaults. `required` means a caller or preset must supply a value. `sensor` contains common fields. Modality tables show differences. Presets, geometry and validation determine effective values. `render.defaults` is the base for profile-specific options.

<!-- fields -->
- **Physics backends**  `reference`, `mujoco`
- **Reference shapes**  `box`, `solid-panel`, `sphere`, `table`
- **Procedural shapes**  `sphere`, `box`, `ellipsoid`, `cylinder`, `cone`, `capsule`, `ring`, `irregular-convex`, `table`, `solid-panel`, `perforated-panel`, `doorframe`, `column`, `tunnel`, `shelf`, `cup`, `bowl`, `bottle`, `lidded-box`, `drawer`, `ramp`, `chute`, `funnel`, `pendulum`, `seesaw`, `hinged-door`, `turntable`, `domino`, `arch-block`, `spool`, `weighted-tumbler`, `apple`
- **Observer presets**  `mono`, `stereo`, `head_eyes`, `compound`
- **Sensor kinds**  `camera`, `receptors`, `sound`, `touch`, `vibration`, `imu`, `joint`, `echo`
- **Rendering profiles**  `mono2d`, `color2d`, `flat3d`, `pbr`, `realtime`, `pathtraced`, `lit3d`

## Constraints

- Use a positive rate dividing 48000. Align physics and world frame periods.
- Use ms, s or ticks for delay and integer ticks for phase and processing. Keep phase below one period.
- Body actuator duration and delay must be exact physics steps. Drive delays use exact ticks.
- Camera resolution is [width,height], 32 to 4096 per axis subject to device limits.
- Use focal_px or field angles (1 to 175 degrees). Choose rgb or mono.
- Declare kind and frame per graph sensor. Presets set these implicitly.
- Use validate to check resources, actuators, device support and timing together.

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
| `pressure_area_m2` | `float` | `0.01` | m2 |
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
