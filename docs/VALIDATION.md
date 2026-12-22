# Scientific verification and measurement

[Home](../README.md) · [Install](INSTALL.md) · [GPU](GPU.md)

## What to check

Run from the repository root. GPU source checks need a built native module. To test an installed wheel clear `PYTHONPATH` and use `--installed`. Transport needs `raytracing`, contacts need `physics` and GPU checks need suitable hardware and dependencies.

```bash
python tools/check.py --group science
python tools/check.py --group contracts
python tools/check.py --group cpu
python tools/check.py --installed --group gpu
python tools/check.py --installed --group transport
```

The transport group runs wgpu flat, CPU tracing, CPU area lights and wgpu flat in one process when hardware is available, plus a mono transport case. Its watchdog prints stacks at 60 seconds. The enclosing all group allows 90 seconds. These are test timeouts only.

| Question | Independent reference and limits |
| --- | --- |
| Free projectile | Constant acceleration at 0.2 s. Absolute position and velocity tolerance 1e−12 in SI units |
| Rigid motion | MuJoCo sphere rotating at 2 rad/s about Z. Compare angle at 0.1 s to five decimal places. Free-fall position error at 1200 and 2400 Hz limited to half a gravity velocity increment times elapsed duration plus 1e−8 m. Doubling frequency leaves at most about 51% error |
| Contact | Drop a 50 mm radius ball from 0.3 m with damping. Within 1 s penetration below 10 mm, post-minimum center below 80 mm, final support error below 1 mm. Specific to this case |
| Stereo | At 80 px focal length, 0.1 m baseline and 1 m depth expect 8 px disparity. Check optical depth against ray-sphere intersections to six decimal places in meters and pixel centers against rectangular occlusion column by column |
| Noise and delay | First 1200 Hz IMU end at 40, process 7, delay 61, arrive at 108, read at 120. Fixed-seed forks match exactly. Check mean and deviation of 192 × 6 stationary channels in zero gravity within five nominal Gaussian standard errors |
| Devices | Flat sphere interiors tolerate one code for rounding. Edges, stochastic tracking and whole device families lack byte guarantees. Mono transport checks sampling and image validity. Mixed runs check serial loading, clocks and identical wgpu views across backend switches |
| Other checks | glTF and GLB triangles, delayed actions, forks, resets, GPU rows and leases, layouts, plugins, connector permissions and damaged files |

Run `opensentia demo flight --duration 100ms --device cpu --out flight` in a fresh directory at each endpoint. Substitute each recording below.

```bash
python tools/compare_records.py win/signals.osr linux/signals.osr
```

An earlier Windows to WSL2 development check matched six batches and receipts, 1,327,104 image bytes, view and stream order, calibration and clocks. Branch IDs can differ. Repeat for each build. Integrity cannot verify physical parameters or model quality.

## Moving observers

From the root with `batch`, shared NVIDIA memory and hardware graphics use the stereo-only [ball](../examples/stereo.yaml). Four shared-topology worlds follow different paths. Expect three samples per row after warmup, twelve total. Remove `--throughput` for ordered reductions.

```bash
python tools/benchmark.py examples/stereo.yaml --path dlpack --moving --count 4 --throughput --frames 3 --out runs/stereo.json
```

## Benchmark protocol

Measure the candidate you plan to use. Record the build, driver, hardware, physics and delivery choices, warmup and workload sizes. Compare basic stereo, contact, textured shadows, compound eyes, four worlds and continuous delayed delivery.

```bash
python tools/benchmark.py --suite --path cpu-numpy --frames 8 --out runs/host.json
python tools/benchmark.py --suite --path dlpack --frames 8 --out runs/device.json
python tools/benchmark.py --suite --path dlpack --throughput --frames 8 --out runs/throughput.json
```

Report p50 and p95 per advance and consumption, delivered samples per wall second, cold start, readback, queue backlog, in-flight pairs and drops. A pair counts once per world. Serial sessions and GPU batches differ in several respects. A timing difference alone cannot isolate copy cost.

`--path reference` uses CPU. Select a periodic export with `--stream` for individual recipes. CPU PBR and real-time soft shadows differ. Compound eyes lack the camera readback probe. Optional psutil and pynvml report host and whole-card use. Short runs cannot establish long-term or training performance.
