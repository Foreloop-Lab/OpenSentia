# Environment and physics

[Quick start](../README.md) · [Observers](OBSERVERS.md)

## Responsibilities

The host owns physical state, time, bodies, actuators, sensors, delays, action consequences, recovery and diagnostics. An agent receives public calibration, allowed actions and delivered samples through `env.port()`. Asset manifests, collision checks, privileged state and rerenders stay on the host. Keep models, memory, attention, training, prediction, rewards, scoring, charts and reports in the research project. The environment can run without a learner.

Use the Python API and recording CLI with optional [perception plugins](PLUGINS.md) and [connectors](CONNECTORS.md). These interfaces assume cooperative code. Isolate untrusted processes.

## Read and control

<!-- run: [[0, 0, 0, 240]] -->
```python
from opensentia import Actuator, Observer, Scene, World

world = World(backend="reference", gravity=(0, 0, 0))
world.add_sphere("probe", position=(0, 1, 1.1), mass_kg=0.2)
sensor = Observer.stereo(resolution=(512, 384), delay="5ms")
sensor.add_echo("copy", "push")
env = Scene(
    world,
    sensor,
    actuators={"push": Actuator("probe", "force", limit=3, duration="10ms")},
).run(device="cpu")
port = env.port()
port.act(push=(1, 0, 0))
env.advance(frames=1)
batch = port.read()
cursor = batch.cursor
print(batch["rgb"].timing.tolist())
```

Use meters, kilograms, seconds and radians. X right, Y forward, Z up. Default physics runs at 1200 Hz and cameras at 60 Hz. Time starts at zero and vision can sample immediately. `advance(steps=n)` counts physics steps. `advance(frames=n)` and CLI `--frames` count world intervals. Measure wall time separately.

`read(since=cursor)` returns an `Observation` keyed by channel. Use `.cursor` for the updated queue position. A read can be empty. The four timing columns are sample start, end, processing completion and arrival in ticks. Application reads are recorded separately. See [port reference](REFERENCE.md).

| Channel | Values |
| --- | --- |
| `rgb` | uint8 sample, view, height, width, 3 with default stereo left first. Mono omits the view axis |
| `imu` | Six float32 components of local specific force and angular velocity. Begins after the first difference interval |
| `sound` | Two ears in this example. Contact excitation, propagation delay and attenuation approximate acoustics |
| `touch`, `vibration` | One column each, estimating pressure or vibration at `contact_mount` |
| `copy` | Explicit command echo for the submission time |

`force` and `torque` are world vectors in N and N·m. `joint_force` is a scalar along a sliding or rotational axis in N or N·m respectively. Rigid actuators require `duration`. `delay` defaults to `"0ms"`. Both must align to physics steps. One newton for 10 ms spans 12 steps at 1200 Hz and 24 at 2400 Hz. Both give 0.01 N·s. Check `env.plan().describe()["action_timing"]` for ticks and steps.

`Drive(delay="5ms")` can take effect at an integer tick between steps. Kinematic axes use meters and radians, velocities per second. Submit once per actuator at each time. A newly effective command replaces the old output. `port.act(**commands)` validates the group before applying it.

`port.actions` exposes command types, limits, durations and delays, joint axes, modes and motion bounds. Restrict these fields in your application when hiding actuator response. Echo represents the accepted command with its own noise, quantization and latency. For actual motion use joint feedback, IMU or host checks.

Contact sound and mounted vibration use simplified damped oscillations. A material `profile` can change both solver and acoustic parameters. Verify trajectories when changing it.

## Collaboration and isolation

`Scene(world, observers={"a": first, "b": second}).run()` advances one world. Read `env.port("a")` and `env.port("b")` separately. By default any full queue can pause shared advancement. Group `actuators` by observer. Record one port via `env.record(path, observer="a")` or `--observer a`.

## Buffering, recording and recovery

Default `mode="stream"` releases acknowledged batches. `mode="buffer"` permits bounded rereads. Share the result of a read among consumers.

- `overflow="pause"` raises `BACKPRESSURE` on a full unread queue. Multi-step calls can partially complete. Check `env.tick` and drain arrivals before continuing.
- `overflow="drop"` may evict old batches. After `CURSOR_EXPIRED` inspect missing batches and accept the gap explicitly via `oldest_cursor()`.
- A single CPU block shares immutable bytes with independent `values` and `timing` metadata. Retained GPU views carry leases. Treat deliveries as read-only.
- `retained_bytes` counts retained batch arrays and `pending_bytes` counts in-flight arrays. Budget consumer references, textures, backend caches and interpreter overhead separately. At 512×384 per eye and 60 Hz raw RGB is about 67.5 MiB/s or 237 GiB/h before timing and headers.

Continue in the same process with `env` and `cursor` from above. Use a fresh recording filename.

<!-- requires: env and cursor -->
```python
from opensentia import Recording, Session

with env.record("capture.osr"):
    for _ in range(30):
        env.advance(frames=1)
        streams = env.read(since=cursor)
        cursor = streams.cursor

saved = env.snapshot()
with Session.restore(saved, assets=world.visuals.values()) as other:
    assert other.tick == env.tick
env.close()
print(Recording("capture.osr").verify())
for tick, streams in Recording("capture.osr"):
    print(tick, tuple(streams))
```

Recording starts with unread batches and appends on release. Continue draining. The file contains signals, calibration and read receipts during capture. Verify after closing. Receipts do not establish inference.

Trusted snapshots preserve integration state, clocks, pending actions and deliveries, buffered rows, randomness and required optical and acoustic history. Supply external `MeshAsset` objects matching their digests. CLI `--snapshot` produces `host/state.json` for `json.loads` and `Session.restore`. Use `env.fork()` in process. Reacquire cursors. GPU restore checks hardware and driver. Writers are not inherited. Do not assume byte identity across versions or devices.

## Assets and physics

`MeshAsset.parts_at(t)` and `surfaces` give independent material descriptions with shared geometry and read-only pixels. Editing reports cannot alter bound resources. Load and bind a new asset to change it.

For a MuJoCo free body, `velocity_m_s` describes world-axis origin velocity. `angular_rad_s` uses local axes. `set_velocity` follows that convention. `engine.state(name)` reports both velocities in world axes. After a positive 90° turn around Z, local X points along world Y. The host reports `center_of_mass_velocity_world_m_s` as origin velocity plus world angular velocity crossed with the origin-to-center vector. Reference spheres have no spin.

### Dimensions and collision coverage

Box full lengths, cylinder and cone heights and capsule straight lengths span 0.001 to 20 m. Sphere, ellipsoid, cylinder, cone and capsule radii span 0.001 to 10 m. Specialized components retain their own constraints. Place a complete tabletop and thin barrier at their geometric centers.

<!-- illustration: body definition -->
```python
from opensentia import World

world = World(backend="mujoco")
world.add_box("top", position=(0, 1.1, 0.85), size=(0.984, 0.636, 0.044))
world.add_box("panel", position=(0.1, 0.94, 1.07), size=(0.19, 0.005, 0.396))
```

`solid-panel` uses its bottom center. For the example use an origin height of 0.872 m. For a mesh bind a separate full proxy.

<!-- requires: mesh -->
```python
from opensentia import Collider, World

proxy = Collider("box", (0.984, 0.636, 0.044))
world = World(backend="mujoco")
world.add_mesh("top", mesh, (0, 1.1, 0.85), collision=proxy, mobility="fixed")
```

Legal dimensions do not guarantee contact accuracy. `inspection.physics(env)` compares the two fastest collidable free bodies' combined translation per step with the thinnest box. `STEP_TRAVEL_REACHES_THICKNESS` excludes rotational sweep and does not predict impact location. `LARGE_MASS_RATIO` flags ratios at least 1000 for review. Reduce the timestep for thin or fast bodies and compare contact times, penetration and trajectories. The framework preserves the requested geometry and step.

### Reference points

Read `physics(env)["bodies"][name]` in world meters.

| Field | Meaning |
| --- | --- |
| `origin_world_m` | Body origin |
| `visual_bounds_center_world_m` | Center of transformed world-axis visual bounds |
| `visual_centroid_world_m` | Uniform solid centroid. Symmetric primitives use symmetry. Static meshes use cached signed tetrahedral integration transformed by pose |
| `center_of_mass_world_m` | Actual free-body solver center. Fixed and articulated objects get no invented single center |
| `mass_properties_source` | Procedural shape, proxy, explicit data, partial override or mesh integration. Empty without free-body inertia |

Integration assumes closed, consistently wound geometry without self-intersection or overlap. Open, animated or ambiguous geometry can yield a missing centroid with a reason. Check the actual source before comparing.

### Import appearance

Run at the root with the supplied OBJ and MTL. Contacts require `physics`.

<!-- repo: bridge -->
```python
from opensentia import MeshAsset, World, fit_hulls

mesh = MeshAsset.load("examples/assets/bridge.obj", up="Z", origin="center")
print(mesh.manifest)
world = World(backend="mujoco")
world.add_mesh(
    "part",
    mesh,
    (0, 0.7, 0.2),
    collision=fit_hulls(mesh, 3),
    mobility="free",
    mass_kg=0.29,
)
```

Use common glTF 2.0 and GLB triangle meshes or OBJ with MTL. Local subdirectories, JPEG, PNG, normal and metallic-roughness textures are supported. Default up is Y for glTF and Z for OBJ. `scale` converts to meters. Use `origin` of `source`, `center`, `base` or transformed coordinates. Proxies share this local frame. The manifest records digests, scale, axes, bounds, material channels and provider-supplied license labels. Import grants no redistribution rights.

Resolve assets below the recipe directory and resources below the asset directory. Network paths, parent traversal and escaping links are rejected. Defaults are 128 MiB input, 8,192 pixels per side, 67,108,864 decoded pixels and 250,000 triangles. Adjust `ImportLimits` per asset. Process complex materials, skinning and morphs externally. Simple node animation requires fixed contact-free appearance.

- `reference` handles free-flight balls and fixed axis-aligned geometry. It stops for anticipated contact. Mark static visual-only bodies `contact=False`.
- `mujoco` handles joints and contact. Set `mass_kg`, `center_of_mass_m` and local centroidal `inertia_kg_m2` independently. Density-based estimates can double-count overlapping compound pieces.
- Declare collision separately or use appearance only. Segmented convex proxies can fill concavities. Inspect the [bridge](../examples/bridge.yaml) and test contacts.
- `opensentia.inspection.physics(env)` reports bounds, mass properties and contact. `overlay(env)` compares isolated appearances with proxy geometry using the current first-eye pinhole. A silhouette cannot establish dynamics.

## Rendering

Load `scene = Scene.load(path)` and edit `scene.render` before compiling. The render schema is `opensentia.render/0.0.1alpha0`. Batch and DLPack examples require the `batch` extra and a successful interop probe. Resolve relative paths from the repository root.

<!-- hardware: cuda -->
```python
from opensentia import Devices, Render, Scene

scene = Scene.example("flight")
scene.render = Render(
    "pbr",
    samples=4,
    shadows="soft",
    options={
        "raster": {"shadow_resolution": 2048, "anisotropy": 4},
        "camera": {"shutter_ticks": 80, "rolling_ticks": 40, "time_samples": 3},
    },
)
with scene.run(
    devices=Devices(physics="cpu", rendering="gpu"), output="dlpack"
) as env:
    print(env.execution)
```

| Entry | Path | Limits |
| --- | --- | --- |
| `Canvas.draw` | Planar circles and polygons with color, mono and layers. GPU preferred | One canvas without stereo depth |
| `flat3d`, `lit3d`, `pbr` | Default flat, diffuse or physical material. wgpu preferred, CPU fallback in auto mode | Orthographic requires mono |
| `realtime` | Headless wgpu, default 2×2 sampling and filmic mapping | Hardware required. Measure actual rate |
| `pathtraced` | Optional Mitsuba CPU or CUDA with samples, bounces, denoising and tiles | Linear output passes through host to NumPy. Imported materials must be opaque with repeating base-level sampling and no baked AO |

Rasterization prefers Vulkan and reuses meshes, mipmaps, textures and stereo resources. It supports tangent normals, metallic, roughness, environment reflection, fog, screen occlusion and reflection, transparency and approximate refraction. Up to eight analytic direct lights and one directional shadow map. Rectangle emitters require another supported backend. Off-screen surfaces and layered glass limit screen effects. Depth clipping is 0.002 to 100 m. Treat deliberate sampling changes as separate conditions.

`realtime` defaults to a 2048² directional map. Soft depth comparisons use continuous weights at texel positions. `raster.pcf_radius=2` queries 5×5 samples. At 1024 the default radius is one. Set `raster.shadow_resolution` and `raster.pcf_radius` explicitly for paired experiments. Hard shadows use one comparison. The light plane spans `2 × raster.extent_m` on each side. Increasing image samples cannot replace map resolution. First-surface depth gradients check ordering at both sample and receiver to reduce false shadows near contact. Near views can still magnify discretization errors.

History is off by default. Rolling shutter and finite exposure use steps at or before cutoff. Zero-time capture is instantaneous. Raster optics include finite aperture, radial distortion, read noise and per-eye metering. Temporal AA retains per-eye history. GPU reprojection checks depth, instance and local bounds. Fast motion can ghost. For strict same-now disable history, fix exposure and noise and compare actual delivery bytes per eye. Reflections, shadows and metering can reveal hidden motion.

## Devices and data delivery

- `device="auto"` reports fallback in `env.execution["reasons"]`. Use `Devices(physics="cpu", rendering="gpu", sensors="gpu")` or `--physics-device`, `--render-device` and `--sensor-device`. Optics follow rendering. Explicit unavailable requests fail.
- The base package needs neither CUDA nor MuJoCo. `World()` defaults to analytic physics regardless of extras.
- GPU physics and DLPack require shared Vulkan and CUDA memory on the same NVIDIA device. See [platform checks](PLATFORMS.md). Enable `deterministic=False` for unordered reductions only when numerical differences are acceptable.
- GPU raster `output="auto"` returns `DeviceArray`. `.numpy()` reads back. `output="dlpack"` produces tightly packed device data. Hold references through asynchronous completion and honor read-only use. DLPack cannot enforce it. CPU and offline tracing use NumPy. Recording, inspection and snapshots can transfer data.
- Stereo poses, shading, image processing, GPU contact excitation and synthesis can reside on device. Clocks, actuator scheduling, camera control, IMU input, body mount queries, failure flags and cross-API synchronization involve the host.

<!-- hardware: cuda -->
```python
import warp as wp

from opensentia import Devices, Scene

env = Scene.example().run(
    output="dlpack", devices=Devices(physics="cpu", rendering="gpu")
)
env.advance(frames=1)
rgb = env.port().read()["rgb"].values
gpu_view = wp.from_dlpack(rgb, dtype=wp.types.vector(3, wp.uint8))
print(rgb.shape, gpu_view.shape)
wp.synchronize_device(gpu_view.device)
env.close()
```

The original shape is `(N,E,H,W,3)`. This Warp example groups RGB as a vector for four-dimensional indexing. See [device consumers](MODELS.md).

## Batching and inspection

### Worlds and actions

<!-- hardware: cuda -->
```python
from opensentia import Observer, Scene, World

spec = Observer.head_eyes(resolution=(128, 96))
spec.add_imu("head_imu", frame="head")
batch = Scene(World(backend="mujoco"), spec).batch(4, output="numpy")
initial = list(batch.drain())
batch.act(worlds=[1], left_eye=[[0.4, 0.0]])
batch.advance(frames=1)
for rows in batch.drain():
    print(rows["stream"], rows["worlds"], rows["values"].shape)
batch.close()
```

`Batch` supports 1–128 GPU worlds sharing physics, sensor and joint topology. Supply one definition or vary initial rigs and trajectories by row. Each world has independent clocks, commands and noise. Advance by steps or frame intervals. `read()` takes a ready named block, `drain()` all ready blocks. High-rate sensors can generate several between images. Selected reads leave other rows queued.

`Batch.capacity` limits arrived unread blocks. Pending data occupies separate memory. Simultaneous releases can cross the threshold together. For period 800, delay 1,600 and capacity one, advance through 800, then at 1,600 read the zero exposure before continuing. On `BACKPRESSURE` calculate remaining work from `batch.tick`.

Batch supports rigid scenes, instantaneous wgpu cameras, joint and inertial feedback, echo and instantaneous compound receptors. Use `Session` for contact audio, touch, body mounts, animation, long exposure or temporal effects. `reset([i])` resets local state and clock. `copy_world(i,[j])` copies motion, pending actions and sensor history. Both clear old target rows and resume on subsequent sampling without repeating zero. `snapshot()`, `Batch.restore()` and `fork()` preserve scheduling and in-flight data.

`Batch.calibration` is row zero. Use `batch.calibration_for(i)` for different mounts. Session leading rows index time. Batch rows follow `worlds`. Four timing columns are local. `release_tick` uses global scheduling and `read_ticks` gives per-row reads.

`Trajectory(ticks, positions_m, yaw_pitch_roll_rad)` overrides static local pose with parent-relative keys and unwrapped angles. Hold the last pose. Zero-time rate is zero. Later keys report exact pose and the preceding interval's rate. IMU differences use an initial segment baseline. Future rates cannot affect shared earlier keys. Velocity jumps concentrate specific force in one period.

### Delayed images and cue checks

`inspect_views(env, [None, other])` gives actual and alternative host pinhole viewpoints.

<!-- repo: flight -->
```python
from opensentia import Scene, compare_rgb, inspect_exposure, inspect_visibility

env = Scene.example().run(inspection_capacity=3)
env.advance(frames=1)
rgb = env.port().read()["rgb"]
tick = int(rgb.timing[-1, 1])
print(tick, rgb.read_tick)
print(inspect_visibility(env, "ball", exposure_tick=tick)["eyes"])
replay = inspect_exposure(env, tick)
print(compare_rgb(rgb, replay))
control = inspect_exposure(env, tick, disable=["shadows"])
print(compare_rgb(replay, control)["eyes"])
env.close()
```

`compare_rgb(a, b)` compares aligned RGB streams or selected frames. Check eye names, timing, calibration and controlled differences. `inspection_capacity` defaults to zero. Enable it for bounded exposure checkpoints including physical state, rig and optical history. `inspect_exposure` rerenders supported CPU or wgpu exposures in isolation as `rerender`. Allow enough capacity for latency and polling. GPU physics checkpoints involve readback and retained history can cost device memory. Missing or evicted exposures raise `EXPOSURE_UNAVAILABLE`. In-process forks inherit checkpoints. Snapshots and recordings omit them. `Session.restore(..., inspection_capacity=3)` resumes collection on later exposures. Check unmodified replay before disabling cues. Control `shadows`, `reflections`, `exposure_ev`, `auto_exposure`, `noise` or `temporal_aa` separately. To test a change over all history run both sequences from matching initial states. See [replay](OBSERVATION.md).

`fit_hulls(asset, 6)` segments adaptively by cross section. Combine with manual `Collider` instances or set `adaptive=False` for equal spacing. `mesh.mass_properties(mass_kg=...)` computes volume, density, local centroid and full inertia for appropriate uniform solids. Use `inertia_from_mesh=True` when placing. Winding, closure and numeric checks cannot exclude all overlaps, cavities or self-intersections. Prefer measured mass and inertia. See [GPU choices](GPU.md).
