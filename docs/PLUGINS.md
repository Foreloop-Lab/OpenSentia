# Perception plugin guide

[Offline plugin API](../src/opensentia/docs/interfaces.md#perception-plugins)

[Start](../README.md) · [Observers](OBSERVERS.md) · [Three examples](../examples/perception.py) · [Recipe](../examples/filtered.yaml)

`opensentia.plugins` acts before delivery. Use [connectors](CONNECTORS.md) for already delivered signals. Plugin API, flow and example versions start with the string `"0.0.1alpha0"`. See the [manifest](../examples/plugins.json).

## Start with a transform

Explicitly export authorized outputs. Compare `env.plan().describe()["streams"]` with the first read. Neither should include private intermediate streams.

| Goal | Entry point | Check |
| --- | --- | --- |
| Preserve axes, colors and dtype | `@processor` | Return the same layout without editing input |
| Single-channel image | `Encoder.declare` and `run` | Declare shape, semantics and calibration as in `Gray` |
| Adapt to history | Stateful `Processor` | Store history per node. Check pending outputs across forks as in `Adapt` |
| Change rays | `Sampling` | Compare pre-exposure plans and direction counts as in `Spiral` |
| External viewer | [Connector](CONNECTORS.md) | Authorize data from one ordinary read |

## Inspect actual delivery

Run from the repository root in an isolated environment. The second command requires wgpu hardware.

```powershell
python examples/perception.py
python examples/perception.py --device gpu
```

With 96×64 per eye the first observer emits gray codes and a temporal mean from one exposure. The mean arrives 40 ticks later. At 1,600 expect three gray rows and two means. The second observer intersects 128 directions per eye and delivers `float32 [T,2,128,3]`. This is a mathematical distribution without physiological assumptions.

Start at the root and enter `examples` so Python can locate `perception.py`. Use a new output directory. Only explicitly trusted plugins are loaded.

```powershell
Set-Location examples
python -m opensentia plugins list --manifest plugins.json
python -m opensentia plugins info example.gray --manifest plugins.json
python -m opensentia plugins check example.gray --manifest plugins.json
python -m opensentia run filtered.yaml --manifest plugins.json --plugin example.gray --plugin example.adapt --device cpu --frames 2 --snapshot --out ../runs/filtered
Set-Location ..
python -m opensentia verify runs/filtered
python -m opensentia replay runs/filtered --stream gray --end-tick 800 --out runs/filtered/gray.png
```

Ordinary recordings include only authorized exports, necessary calibration and receipts. Verification and replay require no original plugin. PNG replay needs a displayable stream.

## Use your own implementation

Import classes or instances directly. Decorate a stateless, layout-preserving NumPy function taking and returning one array with `@processor("lab.name")`. Use `device="cpu"` for Python. Avoid mutable captures and global history.

Strict restore checks implementation, version, config and resources per node. Distinct implementations sharing an ID can coexist. Provide all required trusted instances. Ambiguous short IDs fail with `PLUGIN_AMBIGUOUS`. Closures, positional defaults and keyword defaults participate in identity. Use None, bool, integer, finite float, string, bytes or tuples thereof. Put containers, arrays and files in explicit configuration or resources. Do not rebind captures. Pin external dependencies. Globals and environment variables are outside implementation digests.

This branch example uses `examples` from the repository. Wheel users can start with [inversion](TUTORIALS.md#11-export-and-restore-a-plugin).

<!-- repo: perception -->
```python
from examples.perception import Adapt, Gray
from opensentia import Observer, Scene, Session, World

world = World(backend="reference").add_sphere("ball", position=(0, 1, 1.1))
observer = Observer.stereo(resolution=(96, 64))
gray = observer.pipeline("rgb").encode(Gray(), name="gray")
gray.export()
gray.branch().process(Adapt(alpha=0.2), name="trace", processing_ticks=40).export()

plan = observer.describe(world, device="cpu")["flow"]
env = Scene(world, observer).run(device="cpu")
env.advance(frames=2)
signals = env.port().read()
print(plan["exports"], signals["trace"].timing)
state = env.snapshot()
child = Session.restore(state, plugins=[Gray, Adapt])
child.close()
env.close()
```

- `observer.use(Gray(), target="rgb", name="gray")` exports the result. Advanced graphs require `.export()` or `observer.export("name")`. Explicitly export any required raw source. Include at least one output.
- `branch()` shares upstream work. Merge via `pipeline(("a", "b"))`. Multi-output `declare` and `run` both return port dictionaries. Wire with `names={"lo": "dark", "hi": "bright"}`. Duplicate names, missing inputs, cycles and incompatible clocks fail compilation.
- Grouped images default to independent per-eye state and `[H,W,C]` CPU input. Set `joint=True` for joint `[V,H,W,C]` processing or cross-view merges. Use `Observer.stereo(group=None)` and wire `left_eye` and `right_eye` for different algorithms.
- Declare one sample. Session time and batch world axes are outside the layout.

## Extension mechanisms

`Sampling.plan(camera)` describes receptors before rendering. `Transducer` converts authorized stimuli. `Processor` can hold history. `Encoder` can change representation and shape. `Preset.expand(pipeline)` builds ordinary inspectable graph nodes.

Declare namespace `id`, string `version`, `api="0.0.1alpha0"`, `deterministic` and `stateful`. Save finite JSON parameters with `super().__init__(scale=scale)` and read `self.config["scale"]`. Same-name attributes must agree. List dependencies in `requires` and files or bytes by logical name in `resources`. The host hashes resources. Only decorators use function identity. Class identity covers inherited methods, immutable class constants, closures and defaults. A helper named `function` is allowed. Prepare caches separately.

Use `accepts` for ordered requirements such as `(dict(semantic="rgb", dtype="uint8", color_space="sRGB"),)`. `declare(inputs)` receives a tuple of layouts and returns a layout or named mapping. Declare axes, shape, dtype, units, semantic, color space, optional range, views and calibration together. Update related fields with `with_changes(...)`. Recalibrate resized images. Distinguish sRGB codes from relative linear response. Neither represents spectra. Use one to four fixed sample axes with `uint8` or `float32`.

`prepare(inputs)` runs once per plan for constants. CPU `run(values, context, state)` receives read-only inputs, sample context and node state. Use `start_tick`, `tick`, `seconds`, `eye`, `seed` and `rng(stream=0)`. Explicit output names help pairing. Derive randomness by world, observer, node, eye and local time.

Set `stateful=True` and use `initial()` per scope, defaulting to an empty mapping. Store history only in state. Override `reset(state)`, `snapshot(state)` and `restore(saved)` as needed. Default serialization covers JSON scalars, lists, string-key mappings and finite arrays. `env.close()` releases node resources. Context excludes unauthorized and future signals, scene and host truth. In-process code must be trusted.

## Sampling and performance

`observer.pipeline("rgb").sampling(Spiral(128), name="rays").export()` replaces rectangular capture. Validate actual rays against per-eye focal lengths, principal points and sizes. Sample requested directions once for shared encoders. Origins default to the camera center. Declare `origin_radius_m` to bound offsets. Set `acceptance_deg`, `samples` and normalized `weights`.

Sampling plugins use instantaneous `flat3d` perspective RGB and direct rays. Preserve mount, motion, clocks and sensor delay. Configure noise on the array. Only opaque base colors are supported. Curved precision depends on geometry. Arbitrary PBR regions, spectral rendering and path tracing are outside this path.

GPU nodes return `WGSL(source, constants)`. Implement `fn evaluate(i:u32)->u32` or `fn evaluate(i:u32)->f32` per component. Use `input0(i)` through `input2(i)` for contiguous inputs and `parameter(i)` for resident float constants. Combine `sample_seed()` with `tick()`, `tick_high()` and component index. For previous float32 output use `has_previous()` and `previous(i)`. Up to three inputs and one output per shader. Branch for additional outputs.

`policy="native"` requires matching devices. `observer.pipeline("rgb", policy="mixed")` permits transfers. Set node `device="cpu"` or `"gpu"`. Inspect `Session.manifest()` or `Batch.plugin_report()` for execution, sampling, layouts, transfers and seeds. Batch execution shares shader compilation and dispatches across worlds and views. Account for clock upload, four-byte validation readback at compute events, NumPy, recording and snapshots. Keep DLPack inputs read-only through completion. History isolation and selections can copy within the device.

## Time, recovery and external packages

At 48,000 ticks/s preserve sampling start and end. A node adds `processing_ticks` and `delay_ticks` after the latest input arrival. Branches time independently. Merge matching frequency, phase and startup only. State follows sample order. Latency constrains availability. `host_submit_ns` measures host work and submission separately from simulated time and GPU kernel duration. Restore a valid snapshot on execution, output or timing failures.

Declare the entry point in your own `pyproject.toml`. Match the provider's declared identity.

```toml
[project.entry-points."opensentia.plugins"]
"example.gray" = "perception:Gray"
```

A [static manifest](../examples/plugins.json) also works. Listing and metadata inspection avoid imports. Only explicitly select trusted code for checks and execution.

`env.fork()` retains in-process bindings per node. Ambiguous matches raise `PLUGIN_AMBIGUOUS`. For disk restore supply `plugins=[...]` with matching classes or configured instances. Restore checks versions, configuration, code, resources and plan digest. To recompute use `Observer.parse(definition, plugins=[...])` from the manifest with original world and actions. Ordinary recordings omit internal state. Variable-length events, hot reload, remote execution and a marketplace are outside this API.
