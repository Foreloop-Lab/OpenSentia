# Programmable observers

[Start](../README.md) · [Environment](ENVIRONMENT.md) · [Plugins](PLUGINS.md) · [Platforms](PLATFORMS.md) · [Validation](VALIDATION.md) · [Replay](OBSERVATION.md)

Mount visual, auditory, vestibular and proprioceptive sensors in a hierarchy of frames. The environment owns physics and sampling. External research controls gaze, saccades, reflexes, learning and rewards. There is no built-in foveal model.

## Examples

| Question | Run at the repository root | Check |
| --- | --- | --- |
| Do eye turns stimulate head IMU signals? | `python examples/active_vision.py` | One eye, head, convergence and compensation. Preserving direction can still move eye positions |
| Five eyes? | [Ring](#ring-and-asynchronous-eye) | Four synchronized views, one slow monochrome eye and named selection |
| Compound responses? | `python examples/compound_eye.py` | Compare direct rays and a common-center environment, inspect hits separately |
| When is motion perceptible? | `python examples/multisensory.py` | Two observers in one world with echoes, joints, vision and IMU |

These examples use base dependencies. Use `device="cpu"` to force CPU. See [flight](../src/opensentia/demos/flight.yaml) and [bridge](../examples/bridge.yaml).

## Construction

`Observer.mono()` uses one central camera. `Observer.stereo()` defaults to 64 mm baseline. `Observer.head_eyes()` adds three head rotation axes and two per eye. `Observer.compound()` uses a hemispherical array. Begin with `Observer()` for arbitrary or nonvisual combinations.

<!-- illustration: camera graph -->
```python
from opensentia import Drive, Joint, Observer, Scene, World

eye = Joint.rotation(
    axes=("yaw", "pitch"),
    limits=((-0.8, 0.8), (-0.5, 0.5)),
    drive=Drive(mode="position", max_speed=6, max_acceleration=60, delay="80ticks"),
)
o = Observer(seed=42)
o.add_frame("head", position_m=(0, 0, 1.2), joint=Joint.free())
o.add_camera(
    "front",
    parent="head",
    joint=eye,
    pivot_m=(0, 0.012, 0),
    resolution=(160, 120),
    focal_px=(140, 140),
    delay="200ticks",
)
o.add_camera(
    "side",
    parent="head",
    yaw_pitch_roll_rad=(1.57, 0, 0),
    resolution=(96, 64),
    color="mono",
    frequency=30,
)
o.add_imu("balance", parent="head", frequency=240)
o.add_joint_sensor("angles", "front")
o.add_echo("intent", "front")
world = World(backend="reference")
print(o.describe(world, device="cpu")["streams"]["front"])
env = Scene(world, o).run(device="cpu")
p = env.port()
p.act(head=[0, 0, 0, 0.2, 0, 0], front=[-0.1, 0])
env.advance(frames=1)
streams = p.read()
cursor = streams.cursor
print({name: data.values.shape for name, data in streams.items()})
env.close()
```

Use `copy()` for an independent definition, `configure(name, ...)` to edit frames or sensors, `to_dict()` and `Observer.parse(data)` to round-trip. Editing a builder leaves a running session unchanged. `describe` checks hierarchy, rates, projection, actions and major image costs without stepping. Actual memory also depends on textures, workload, history and retained buffers.

## Mounts and control

- Use meters, seconds and radians. X right, Y forward, Z up. Apply yaw about Z, pitch about local X and roll about local Y. Child frames inherit poses. `position_m` locates the pivot in parent coordinates. `pivot_m` rotates the offset from pivot to sensor origin.
- `Joint.translation`, `Joint.rotation` and `Joint.free` accept named or custom unit axes. Translate along fixed mount axes before local rotations. Match `initial`, `velocity` and `limits` to axis order. `Drive` provides per-axis speed and acceleration constraints, delay and noise. Position mode approximates kinematics with hard stops at targets or limits.
- `trajectory=Trajectory(...)` prescribes local position and unwrapped angles instead of a drive. `mount="body_name"` binds a root to a rigid body. Use `link="moving"` for the moving joint end and `Actuator` for forces or torques. Frames add no inertia or collision. Model physical eye occluders explicitly.
- Group simultaneous commands. Check `port.actions`. Velocity control solves limit hits from effective time, cancels outward speed and accelerates back. Position control steps at physics and actuation boundaries. Neither depends on host chunking or passive sampling. `add_echo` reports accepted commands with `command` and empty `frames`. `add_joint_sensor` reports positions then rates, including physical joints. Set `quantization` for a scalar step.
- `add_imu` includes rotational lever arms. Sample once for the reference, then compute local specific force and relative rotation. Raise rates for fast turns. `add_microphone` is central by default. Set positive `ear_spacing_m` for a symmetric pair or add independent microphones. `add_touch` and `add_vibration` use simplified contact feedback without skin maps.

## Sensors and timing

`inspect_observer(env)["frames"][name]["position"]` is always a three-dimensional world position. `joint_position` and `joint_rate` use meters and m/s or radians and rad/s. IMU specific force is the velocity difference per second minus gravity in the sensor frame. Relative rotation gives angular rate. Units are m/s² and rad/s.

Shutter plus rolling readout must align to physics steps and be shorter than one period. At `phase_ticks=0` the first frame is instantaneous. Positive phases must cover the window. Insufficient history fails preflight. Timing preserves actual exposure intervals.

Independent cameras use `[T,H,W,C]`. A shared `group` uses `[T,V,H,W,C]` and C = 1 or 3. Match resolution, timing, color, noise and rendering. Use `group=None` for heterogeneous eyes. Choose `vfov_deg`, `hfov_deg` or `focal_px=(fx,fy)`. Measure `principal_px=(cx,cy)` from the upper left edge. Temporal optics, orthographic and Mitsuba paths require centered square pixels. Separate optical histories into independent channels.

Python, JSON and YAML preserve declaration order. Optional `observer.order` lists every sensor exactly once before grouping. The first exported camera becomes `default_camera` for `run` and `replay`. `run --stream` affects preview only. Verify names and intrinsics in order.

There are 48,000 ticks/s. Use `frequency`, `phase_ticks`, `processing_ticks` and `delay`. Except for high-frequency contact waveforms and events, align to physics steps. `env.advance(frames=1)` advances a world interval. A read may have zero or many rows. `timing` contains start, end, processing completion and arrival. `read_tick` records application time. No missing frames are filled.

`Scene(world, observers={...}).run()` supports independently authorized structures on one clock. `Batch` handles several shared-topology worlds. See [environment](ENVIRONMENT.md).

## Noise and pairing

`World.seed` controls default object generation. Render `seed` controls sampling. `seed_for` uses the first 32 bits of SHA-256 over canonical inputs.

| Level | Rule |
| --- | --- |
| Observer | Derive a root from `Observer(seed=...)` and observer name (single default `default`). Derive by node and `drive` or stream and `sensor` |
| Sensor | Omit or pass `None` for automatic derivation. An integer from 0 through 4294967295 overrides the base. Match seeds explicitly for corresponding signals across observers |
| Synchronized cameras | One base seed, accepted on any member. Conflicts fail. Views occupy distinct noise positions in pixel order. Split streams for independent control |
| World | `scene.run(stream_seed=0)` uses base values. With `scene.batch(count, stream_seed=b)` row zero uses b, others `seed_for(b, i)`. A nonzero row seed derives `seed_for(base, "world", row_seed)` |
| Recovery | Fork retains randomness. `copy_world` copies streams and `reset` restores original seeds. Routing branch IDs do not seed sampling |

<!-- hardware: cuda -->
```python
from opensentia import Observer, Scene, World

world = World(backend="mujoco").add_sphere("ball", position=(0, 1, 1))
observer = Observer.stereo(seed=1, noise_std=1).add_imu(
    "imu", frame="head", seed=17, noise_std=0.1
)
batch = Scene(world, observer).batch(2, output="numpy")
row = batch.seed_report()[1]
single = Scene(world, observer).run(
    stream_seed=row["stream_seed"], device="gpu", output="numpy"
)
assert row == single.seed_report()
single.close()
batch.close()
```

`seed_report()` and `Session.manifest()` give host-only drive and sensor keys. Devices mix modality, local time and component, plus render seed for GPU cameras. Feedback and echo add noise before quantization. Echo reports accepted pre-drive values with independent measurement noise and processing and transmission delay. It has no period or phase.

For pairing fix render seed, backend, sampling times, view order and array shape. Record the effective seeds. CPU and GPU random number generation and rounding may differ. Require deterministic replay only on matching paths.

## Compound receptors

Global `render` only supplies defaults for cameras. Direct rays use opaque base colors. For environment sampling select `render="flat3d"` or GPU `render="realtime"` on the sensor. Omit global quality settings for receptor-only rigs. Requesting global PBR or path tracing cannot enable it for receptors. Check `env.plan().describe()["resources"][name]["render"]` per source.

<!-- illustration: compound array -->
```python
from opensentia import Observer, ReceptorArray

layout = ReceptorArray(
    directions=[(-0.1, 1, 0), (0.1, 1, 0)],
    origins_m=[(-0.004, 0, 0), (0.004, 0, 0)],
    acceptance_deg=[5, 8],
    samples=4,
    weights=[4, 3, 2, 1],
    gain=[1, 0.8],
    sensitivity=(1, 0.9, 0.85),
    exposure_ticks=[120, 40],
    noise_std=[0, 0.001],
    method="direct",
)
observer = Observer.compound(receptors=layout)
```

`dome(count, coverage_deg)` covers spherical directions. `radius_m` offsets origins. `grid(columns, rows)` is angular. Alternatively supply local origins and axes. Sample deterministically over solid angle within acceptance and normalize weights. Multiply linear response by gain and color sensitivity. `channels=1` applies luminance weights. `float32 [T,N,C]` measures relative response without a biological spectrum. Average finite exposures at physics endpoints and record the earliest start. Fork retains unfinished integration.

| Path | Computation | Limits |
| --- | --- | --- |
| `direct` | Nearest hit per origin and direction. GPU uses local triangle hierarchies and an analytic ground plane | Opaque base color only. No maps or reflections. Rigid surfaces, with GPU tessellation error |
| `environment` | Six faces at one optical center, then directional sampling. GPU can use `render="realtime"` | Rejects differing origins. Resolution, color encoding, clipping and finite GPU floor can affect boundaries |

## Host checks

`inspect_observer(env, target_m=...)` reports frames, motion, camera axes, frustum corners, projected targets and closest binocular approach. `intersection_m` is absent without a forward intersection. `inspect_receptors(env, "compound")` checks current CPU geometric hits separately from delivery. Select `env.camera("ring", observer="a")` when needed. Keep physical poses and render history on the host.

## Ring and asynchronous eye

<!-- illustration: ring -->
```python
"""Select two views from a four-camera ring and read an asynchronous low-rate eye."""

import math

from opensentia import Devices, Observer, Scene, World, rgb_frame

world = World(backend="reference", gravity=(0, 0, 0))
world.add_sphere("probe", position=(0, 1, 1.1), velocity_m_s=(0.2, 0, 0))
sensor = Observer().add_frame("body", position_m=(0, 0, 1.1))
for i, name in enumerate(("front", "left", "back", "right")):
    sensor.add_camera(
        name,
        parent="body",
        yaw_pitch_roll_rad=(i * math.pi / 2, 0, 0),
        group="ring",
        resolution=(128, 96),
    )
sensor.add_camera(
    "sky",
    parent="body",
    yaw_pitch_roll_rad=(0, math.pi / 2, 0),
    resolution=(48, 48),
    color="mono",
    frequency=30,
    delay="80ticks",
)
with Scene(world, sensor).run(
    output="numpy", devices=Devices(physics="cpu")
) as env:
    streams = env.advance(frames=2).read()
    frame = rgb_frame(streams["ring"])
    pair = frame.select("front", "left")
    print(frame.eyes, frame.numpy().shape, pair.eyes, pair.numpy().shape)
    print("Sky", streams["sky"].values.shape, streams["sky"].timing.tolist())
```
