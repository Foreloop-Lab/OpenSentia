# Experiments

Built-in scenes ship in the wheel. Run repository scripts from the project root. Values below apply to the stated conditions.

## Same-now

**Can different histories yield identical stereo inputs at one exposure?** Start the same ball from opposite sides. Keep the observer, lighting and schedule fixed. Velocities at the crossing are opposite. Use the base CPU package.

```bash
opensentia demo same-now --device cpu --out crossing
```

Reuse `crossing` from the README or choose a fresh directory. Compare `a/signals.osr` and `b/signals.osr` with `changed_bytes` in `host/comparison.json`.

| Exposure end | Left bytes changed | Right bytes changed |
| --- | ---: | ---: |
| 0 ms | 5,813 | 5,815 |
| 200 ms | 0 | 0 |
| 400 ms | 5,813 | 5,815 |

Compare corresponding eyes by raw RGB bytes. CPU reference seeds are world 7, rig 11 and rendering 13. Exposure 9,600 arrives at 9,840 and is read at 10,400. This checks inputs only. A model's use of history requires evaluation.

The [paired checker](../src/opensentia/demos/same_now.py) checks calibration, order, exposures, receipts and differences. `opensentia verify crossing` recomputes from both recordings. Selecting a branch verifies just that recording. Replay the same exposure in both.

```bash
opensentia verify crossing/a
opensentia verify crossing/b
opensentia replay crossing/a --end-tick 9600 --out crossing/a.png
opensentia replay crossing/b --end-tick 9600 --out crossing/b.png
```

## Workbench

**Translation and occlusion.** The [bench](../examples/bench.py) branches at 4,800 with the same ball motion. Keep the rig still or move right at 0.6 m/s using CPU flat shading.

```bash
python examples/bench.py
```

At 15,200 host pinhole visibility counts are 0 and 10 pixels at rest, 22 and 42 after translation. These are `host_view`. The script reports `delivered` digests separately. Arrival is 15,440 and read time 16,000. See [provenance](OBSERVATION.md).

## Different eyes

The [sampling example](../examples/sampling.py) reads four observers at zero on CPU. Different viewpoints and directions can sample different rays.

```bash
python examples/sampling.py
```

Mono gives `uint8 [1,64,96,3]`. Stereo and triple views add two or three eyes after time. The compound output is `float32 [1,117,3]` with index 58 straight ahead. The three values describe response. Use each receptor direction for spatial analysis.

## Active vision

[Compare](../examples/active_vision.py) one-eye turns, head turns, convergence and compensation from a single state. Use the base package.

```bash
python examples/active_vision.py
```

Count each pixel once if any channel changes. `left_only` affects one eye and `head_only` affects both. Check vestibular readings and convergence. Compensating direction can still change eye positions. See the [tutorial](TUTORIALS.md#05-change-one-action).

## Beyond vision

[Drop a bridge](../examples/contact.py) with `physics` on CPU. A temporary [recipe](../examples/bridge.yaml) omits the ball to isolate the landing.

```bash
python examples/contact.py
```

Reference first nonzero touch arrives at 2,200, sound at 2,264 and the next image at 2,400. All are read at 2,400. Different sample rates contribute to the measured interval.

## Parallel worlds

This [two-world script](../examples/batch.py) varies rig positions under shared topology. Requires `batch` and same-device Vulkan and CUDA interop.

```bash
python examples/batch.py
```

After resetting row zero and advancing another interval, exposure ends are `[800, 2400]` and generations `(1, 0)`. Row one continues. Test pixel invariance against a separate unreset branch per eye.

## Reproduction record

Save [build digests](CANDIDATE.md), sources, assets, devices, seeds, actions, branch times and results. Review `env.manifest()`, `env.seed_report()` and plans. Separate host diagnostics, controlled rerenders and [deliveries](OBSERVATION.md).
