# Choosing a GPU path

[Installation](INSTALL.md) · [Platforms](PLATFORMS.md) · [Lifetimes](MODELS.md) · [Measurements](VALIDATION.md) · [Batch tutorial](TUTORIALS.md#10-reset-one-row)

Run `opensentia doctor --probe --json` in the experiment environment. Adapter, CUDA, 16-byte sharing and Mitsuba checks establish individual capabilities only. Try the relevant [consumer](../examples/device_input.py) for actual delivery.

| Need | Execution | Cost and constraints |
| --- | --- | --- |
| CPU reference | `device="cpu"` and `output="numpy"` | Check clocks, geometry and small studies without GPU hardware |
| Small world | `devices=Devices(physics="cpu", rendering="gpu")` and `output="numpy"` | Pose upload and pixel readback |
| Device processing | wgpu with `output="device"` | Explicit `.numpy()` reads back |
| Shared memory | `output="dlpack"` with matching NVIDIA Vulkan and CUDA plus `batch` | Import, stream synchronization and leases. Retain sources until completion |
| Parallel worlds | `Batch` with MuJoCo Warp, wgpu, per-row motion and reset | Measure full-batch latency separately from per-world throughput |
| Offline transport | `render="pathtraced"` with `raytracing`, scalar CPU or CUDA | Returns NumPy. Dr.Jit may probe LLVM at import. Neither path requires selecting LLVM |

## Batch workloads

Use `Session` for touch, contact audio and long exposures. Try [landing](EXAMPLES.md#beyond-vision) for collisions. Preserve required channels. The [ball](../examples/stereo.yaml) has only stereo and fits the [moving observer benchmark](VALIDATION.md#moving-observers). Report unordered reductions with `--throughput`. `Batch.read(worlds=[1])` retains unselected rows. Drain all rows regularly.

## Locate costs

Separate cold start and warm delivery. Fix resolution, world count, output and physics. Report p50/p95 advance time, row counts, readback and synchronization, including explicit probe cost separately. Throughput is delivered samples per wall second. A 60 Hz simulated schedule does not measure throughput. Compound receptors lack the camera readback probe. Missing data must not be counted as zero.
