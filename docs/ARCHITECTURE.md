# Versions and contracts

[Home](../README.md) · [Worlds](ENVIRONMENT.md) · [Perception](PLUGINS.md) · [Connectors](CONNECTORS.md)

The environment owns physics, actions, rendering, sampling and delivery. A trusted host inspects, rerenders and restores. Your project owns models, training and evaluation. The base package requires no viewer or learning library.

## Runtime identity

The product version is `0.0.1alpha1`. Python and `opensentia.__version__` use `0.0.1a1`. Cargo uses `0.0.1-alpha.1`. This update keeps the `0.0.1alpha0` format and plugin revisions. Install one exact [build](INSTALL.md) per environment. Rebuild the matching native module on `NATIVE_MISMATCH`.

- `opensentia doctor --json` and `env.manifest()` expose `versions` with expected and actual native values, formats, adapters and extension APIs. Match full identifiers under `schemas`. Contracts may evolve independently.
- JSON and YAML require a top-level `schema`. See [flight](../src/opensentia/demos/flight.yaml). `world.to_dict()` emits `opensentia.world/0.0.1alpha0`. Python constructors supply identifiers.
- Built-in JSON results and errors include `cli_schema`. Check `asset`, `plugins` or `plugin` for the corresponding result. External connectors define their own subcommand outputs.
- Unsupported versions fail with `witness.actual` and `witness.expected`. Keep the original environment to read its evidence. Rebuild and record independently instead of editing headers or hashes.

## Inspect a delivered eye

Compare one right-eye delivery on CPU. Editable definitions, compiled plans and live state are independent. Observer description can resolve hardware, initialize plugins and check resources without advancing. `env.plan()` holds an immutable description and digest. Its `describe()` returns a fresh dictionary.

<!-- run: True -->
```python
from opensentia import (
    Observer,
    Scene,
    World,
    compare_rgb,
    inspect_exposure,
    rgb_frame,
)

world = World(backend="reference").add_sphere("ball", position=(0, 1, 1.1))
rig = Observer.stereo(resolution=(64, 48))
plan = rig.describe(world, device="cpu")
print(plan["default_camera"], list(plan["physical"]), list(plan["streams"]))
with Scene(world, rig).run(device="cpu", inspection_capacity=2) as env:
    assert env.plan().describe() == plan
    streams = env.port().read()
    cursor = streams.cursor
    right = rgb_frame(streams[plan["default_camera"]]).select("right_eye")
    check = inspect_exposure(env, right)
    assert check.eyes == right.eyes
    print(compare_rgb(right, check)["identical"])
```

- `physical` lists sources. `streams` lists exports. If only `gray` is exported it becomes the default camera. `inspect_frame(env, frame)["provenance"]` describes sensors, geometry inheritance, processing chain, plan and single-frame replay capability.
- Pass a delivered frame for the selected eyes and plugin output. A bare tick targets a physical camera. CPU and wgpu checkpoints support raw cameras and eligible stateless single-source chains. Multi-source or missing processing history requires full replay from host state. Ordinary recordings omit that state.
- `delivered`, `rerender` and `host_view` identify actual deliveries, controlled rerenders and host viewpoints. Explicitly pair branches with `compare_rgb`. Verify geometry, timing and interventions separately. [Connectors](CONNECTORS.md) bind strictly to the source.

## Session and batch rules

| Area | Contract |
| --- | --- |
| Advance | `Session.advance(steps=n)` and `Batch.advance(steps=n)` count physics steps. `advance(frames=n)` counts world intervals. At 1200 Hz physics and 60 Hz world, 20 steps make an interval. Sensors can sample multiple times per interval |
| Sampling | Start at phase, including zero when applicable. Reset and copy invalidate old rows and continue at the next sample |
| Reads | `batch.read(worlds=[1])` consumes selected rows in the first ready block. Other rows retain capacity. Reset or copy clears replaced generations. Fork keeps pending and unread data |
| Clocks | 48,000 ticks/s. Local columns are sampling start, end, processing and arrival. Batch `release_tick` is global. Read times are separate |
| Actions | Check the group and receipt capacity before commit. Drain before retrying `BACKPRESSURE`. Multi-step advances can partially finish. Recalculate from current ticks. Restore a good snapshot after fatal device or plugin failure |
| Lifetime | Both executors support `with` and idempotent `close()`. Old ports and advance operations expire. Delivered device arrays have independent leases |
| Fields | Modality-specific validation excludes conflicting focal length and FOV or IMU image sizes. Review `env.plan().describe()` |

## Device delivery and inspection

`env.camera("rgb")` is a non-owning query handle. Use `project(point, eye_index)` and `frame_resources`. The scheduler alone samples. Use `env.port(name)` for delivery and action, and `env.observer_branches` for host routing.

Device deliveries share read-only allocations. Use `values.copy()` before editing. DLPack consumers must respect read-only use and retain leases through asynchronous completion. Warp error flags are checked at delivery, persistence, fork and replacement boundaries. A reset cannot clear another row's failure. Stop and diagnose physics overflow before restoring.

`plan.describe()["signal_resources"]` estimates periodic logical bytes from final shapes, accumulated latency and world count. At 60 Hz, 8,000 ticks of delay hold ten 64×48 stereo RGB8 pairs, 184,320 pixel bytes and 320 single-session timing bytes. Separately budget queues, history, caches and external allocations. Measure device use directly.

## Identify a paired run

| Identifier | Scope |
| --- | --- |
| `port.calibration.source.calibration_id` and `plan_id` | Public geometry and exported processing. Different world positions can share these. Route separately by branch, world, generation and observer |
| `env.plan().describe()["host"]` | Private `world_id` covers world and assets. `observer_id` includes mounts, trajectories and perception. `definition_id` combines these with observer name, streams, renderer and actuators |
| `env.plan().digest` | Compiled observer including hardware, processing and resources. Use `batch.plan(i)` and `describe()["row"]` for row and generation |
| `env.definition_id`, `batch.definition_id` | All observers or rows, devices and buffers. Batch includes initial definitions and reset seeds. Compare generation, branch, read offsets and action history separately |

`Session.manifest()` gives environment and observer identities. After `batch.copy_world(0, [1])` the rows share `plan(i).definition_id` but retain distinct row and generation identities. `reset([1])` restores row one's initial definition. Fork and restore issue new routes. Host definitions stay outside ports and ordinary recordings.

## Recipes, forks and persistence

- Python and YAML/JSON define the start. Modifying caller-owned nested options or reports cannot change live rendering.
- `fork()` copies array state directly, using device copies where supported for arrays and Warp integration. Retain random state, plugin history and pending results. Metadata, CPU state and some inspection remain on host.
- `snapshot()` uses `opensentia.environment/0.0.1alpha0` or `opensentia.batch/0.0.1alpha0`. Session queues and buffered rows preserve stream order. Restoration checks digests, assets, hardware and plugins.
- `opensentia.recording/0.0.1alpha0` stores authorized signals, calibration, identity and receipts incrementally in `.osr`. Use `verify`. Standard replay does not load the originating plugin. Keep the producing version for old recordings and snapshots.

## Maintenance boundaries

`core` owns time, identity, state and lifetime. `geometry` owns coordinates, meshes, materials and proxies. `worlds` advances physics. `rendering` consumes exposure snapshots, cameras and synchronized poses. `compilation` plans both executors. `sensing` organizes observers and delivery. Perception precedes delivery. Connectors forward host-selected rows.

Run at the root. Default checks need no GPU and skip unavailable extras. For installed checks clear any `src` override.

```bash
python tools/check.py --group cpu
python tools/check.py --installed --group gpu
ruff check src tests tools examples
ruff format --check src tests tools examples
python -m mypy
cargo fmt --check
```

Use `python tools/check.py --installed --group all` for integrated checks. Types cover core, compilation, devices, executors, stream delivery, receptors, plugin runtime, connectors, recording, geometry and versions. Dependency direction and cycles are checked. GPU checks cover batches, row and view selection and asynchronous lifetimes.
