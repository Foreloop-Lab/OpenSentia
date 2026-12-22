# Platforms and devices

Run a [CPU example](INSTALL.md) first. Probe graphics, GPU physics, shared memory and path tracing individually. See [GPU choices](GPU.md).

## Optional dependencies

| Extra | Provides | Requires |
| --- | --- | --- |
| `physics` | MuJoCo contacts and rigid bodies | Platform-compatible MuJoCo |
| `batch` | MuJoCo Warp, Batch, device sharing | Same NVIDIA device for Vulkan and CUDA interop |
| `raytracing` | Mitsuba | CPU or CUDA variant |
| `all` | Physics, batch and transport | Matching drivers and devices |
| `dev` | Build, format and type tools | Rust and linker for source builds |

From the source root, install only the needed extras. For a wheel, append the extra in brackets to its exact local filename inside quotes. pip fetches additional dependencies. wgpu is already built into the wheel.

```bash
python -m pip install ".[physics]"
opensentia doctor --probe --json
```

Replace `physics` with `batch`, `raytracing` or `all` as needed.

## Read the report

- `packages` indicates discoverability. `render.backends.wgpu` queries hardware adapters and exportable buffers. Basic GPU rendering can work without shared memory.
- With `--probe`, `cuda_driver` probes the device. `dlpack_roundtrip` checks a real 16-byte two-way buffer with Warp. `mitsuba_cpu` and `mitsuba_gpu` check only contexts. These checks do not measure training.
- `flight` uses reference physics. Use `--physics-device cpu --render-device gpu --sensor-device gpu` for GPU rendering. For full GPU change the exported world to `backend: mujoco` and install `batch`. Inspect `execution` for resolved devices. CLI recording uses NumPy. Python `output="device"` preserves device arrays and `output="dlpack"` needs shared memory. Retain tensors until the consumer stream completes.
- Windows uses `OPAQUE_WIN32`. Linux uses `OPAQUE_FD` through `VK_KHR_external_memory_fd`. CUDA assumes FD ownership on successful import. Match device UUIDs. See [CUDA ownership](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXTRES__INTEROP.html).

## Headless Linux

Check `nvidia-smi`, then `vulkaninfo --summary` if available, then probe inside the actual process environment. Check drivers, Vulkan loader, vendor ICD, device nodes and permissions. Containers need device access and appropriate [NVIDIA capabilities](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html), such as `graphics,compute,utility`. CUDA alone or software Vulkan cannot provide hardware rasterization.

Prior development checks below describe limited hardware coverage. Verify each new candidate separately.

| Environment | Observed | Still open |
| --- | --- | --- |
| Windows x64, CPython 3.12.10 | Binary installation, CPU, RTX 4060 Ti graphics, sharing and batches | Other devices and drivers |
| WSL2 Ubuntu 24.04 x86_64, CPython 3.12.3 | Headless installation, native import, CPU delivery and replay, MuJoCo 3.17.0. CUDA visible without usable hardware Vulkan | External memory and synchronization. Only FD ownership was simulated |
| Native Linux x86_64 | Cross-built wheel tags and contents | CPU, graphics, sharing, transport and batches on physical Ubuntu 22.04 and 24.04 |

For `No matching distribution` inspect `python -m pip debug --verbose` for ABI, architecture, glibc and dependency tags. Keep binary-only installation when required. On `NATIVE_MISMATCH` check stale sources. For `GPU_UNAVAILABLE` start with a CPU control. For `CUDA_INTEROP` check both device identities and export support.
