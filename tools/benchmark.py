"""Measure synchronized delivery, independent camera motion and optional CUDA consumers."""

import argparse
import gc
import platform
from contextlib import ExitStack
from copy import copy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from opensentia import Batch, Body, Devices, Observer, Scene, Session, Trajectory, World
from opensentia.core.clock import CLOCK_HZ
from opensentia.devices import DeviceArray, context, cuda, host
from opensentia.rendering.snapshot import observe
from opensentia.sensing.checkpoints import resolve_handle
from opensentia.storage import put
from opensentia.version import PRODUCT_VERSION, SCHEMAS


def _memory():
    values = {}
    try:
        import psutil

        m = psutil.Process().memory_info()
        values["process_rss_mib"] = m.rss / 2**20
        if hasattr(m, "peak_wset"):
            values["process_peak_mib"] = m.peak_wset / 2**20
    except ImportError:
        pass
    try:
        import pynvml as nv

        nv.nvmlInit()
        try:
            gpu = nv.nvmlDeviceGetHandleByIndex(0)
            values["gpu0_total_used_mib"] = nv.nvmlDeviceGetMemoryInfo(gpu).used / 2**20
        finally:
            nv.nvmlShutdown()
    except ImportError:
        pass
    except nv.NVMLError:
        pass
    return values


def _metrics(times):
    p50, p95 = np.percentile(np.array(times) * 1000, [50, 95])
    return dict(p50_ms=round(float(p50), 3), p95_ms=round(float(p95), 3))


def _path(spec, index, length):
    x, y, z = spec.position_m
    yaw, pitch, roll = spec.yaw_pitch_roll_rad
    distance = 0.08 * (-1 if index % 2 else 1) / (1 + index // 2)
    offsets = [distance * (0, 1, 0, -1)[i % 4] for i in range(length // 24000 + 3)]
    return Trajectory(
        tuple(i * 24000 for i in range(len(offsets))),
        tuple((x + d, y, z) for d in offsets),
        tuple((yaw + 0.5 * d, pitch, roll) for d in offsets),
    )


def _consumer(name):
    if name == "torch":
        import torch

        return torch.from_dlpack
    import warp as wp

    return lambda a: wp.from_dlpack(a.reshape((a.nbytes // a.dtype.itemsize,)))


def _stream_probe(advance, read):
    """Keep at most two DLPack leases until their non-default stream has finished."""
    import torch

    with torch.cuda.device(cuda()[1].ordinal):
        stream = torch.cuda.Stream()
        torch.cuda.reset_peak_memory_stats()

        def run(pipeline):
            pending = []
            start = perf_counter()
            for _ in range(8):
                advance()
                a, _ = read()
                with torch.cuda.stream(stream):
                    view = torch.from_dlpack(a)
                    total = view.float().mean()
                    done = stream.record_event()
                if pending:
                    prev, avg, event = pending.pop()
                    event.synchronize()
                    if prev.data_ptr() == view.data_ptr():
                        raise RuntimeError("A live DLPack lease was reused.")
                    del prev, avg
                if not pipeline:
                    done.synchronize()
                pending.append((view, total, done))
            stream.synchronize()
            return round((perf_counter() - start) * 1000 / 8, 3)

        run(False)
        return dict(
            torch_version=str(torch.__version__),
            serial_ms=run(False),
            pipelined_ms=run(True),
            allocated_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )


def _suite():
    scene = World(backend="mujoco", gravity=(0, 0, 0), floor_z_m=None)
    scene.add("ball", Body("sphere", (0, 1, 1.1), velocity_m_s=(0.1, 0, 0), rgb=(230, 140, 60)))
    rig = Observer.stereo(resolution=(256, 144), group="sight")
    table = World(backend="mujoco").add(
        "ball", Body("sphere", (0, 1, 0.061), parameters={"radius_m": 0.06})
    )
    down = Observer.stereo(resolution=(256, 144), position_m=(0, 0, 0.22), group="sight")
    lit = dict(
        profile="realtime",
        materials={
            "ball": {"maps": {"color": "bands", "normal": "brushed"}},
            "floor": {"maps": {"color": "oak"}},
        },
    )
    delayed = Observer.stereo(
        resolution=(256, 144), group="sight", processing_ticks=80, delay="1040ticks"
    )
    delayed.add_imu("motion", frame="head", frequency=120, delay="240ticks")
    yield "stereo", scene, rig, "flat3d", 1
    yield "contact", table, down, "flat3d", 1
    yield "shadows", table, down, lit, 1
    yield "compound", scene, Observer.compound(receptors=1024), "flat3d", 1
    yield "batch", scene, rig, "flat3d", 4
    yield "continuous", scene, delayed, "flat3d", 1


def _draw(env, key):
    """Isolate a diagnostic draw after timing delivery. Never call the live sampler."""
    if isinstance(env, Batch):
        source = env.cameras[key]
        tables = source.tables
    else:
        source = resolve_handle(env.camera(key))
        tables = None
    renderer = copy(source.renderer)
    if renderer.config["backend"] == "wgpu":
        renderer.output = "device"
    return observe(env.engine, source.views.camera(), renderer=renderer, cameras=tables).rgb


def _measure(
    stack,
    world,
    observer,
    *,
    profile,
    count,
    frames,
    path,
    moving,
    consumer,
    deterministic,
    seconds,
    pace_hz,
    warmup,
    stream,
):
    if (
        count < 1
        or count > 128
        or frames < 1
        or warmup < 1
        or min(seconds, pace_hz) < 0
        or (seconds and not pace_hz)
    ):
        raise ValueError(
            "Use 1 to 128 worlds, positive frames and warmup, and a pace for timed runs."
        )
    length = CLOCK_HZ * (max(frames, seconds * pace_hz) + warmup + 64) // world.frame_hz
    rigs = [
        observer.copy().configure("head", trajectory=_path(observer.frames["head"], i, length))
        if moving
        else observer.copy()
        for i in range(count)
    ]
    export = path == "dlpack"
    gpu = path != "reference"
    serial = path in ("reference", "cpu-numpy")
    consume = _consumer(consumer) if export else None
    options = dict(output="dlpack" if export else "numpy", deterministic=deterministic)
    gc.collect()
    start = perf_counter()
    if count == 1 or serial:
        envs = [
            stack.enter_context(
                Scene(world, spec, render=profile).run(
                    **options,
                    devices=Devices(
                        rendering="gpu" if gpu else "cpu", physics="cpu" if serial else "gpu"
                    ),
                )
            )
            for spec in rigs
        ]
    else:
        envs = [
            stack.enter_context(Scene(world, render=profile).batch(count, **options, rigs=rigs))
        ]
    env = envs[0]
    cal = env.calibration
    key = stream or cal["default_camera"] or next(iter(cal["streams"]))
    layout = cal["streams"][key]
    period = CLOCK_HZ // layout["hz"] if layout["hz"] else None
    phase = layout["phase_ticks"]
    latency = layout["processing_ticks"] + layout["delay_ticks"]
    if not period or layout["kind"] in ("echo", "imu"):
        raise ValueError("Pick a periodic visual export. Other sensor traffic is still consumed.")
    shape = tuple(layout["shape"])
    rows = 0
    previous = [None] * count
    next_end = [phase] * count
    signals = {}
    imports = []

    def advance():
        for item in envs:
            item.advance(frames=1)

    def blocks():
        for i, item in enumerate(envs):
            if isinstance(item, Session):
                for channel, sample in item.read().items():
                    yield channel, sample.values, sample.timing, (i,) * len(sample.values)
            else:
                for block in item.drain():
                    yield block["stream"], block["values"], block["timing"], block["worlds"]

    def read():
        nonlocal rows
        selected = []
        for name, values, times, indices in blocks():
            signals[name] = signals.get(name, 0) + len(times)
            if export:
                before = perf_counter()
                lease = consume(values)
                if consumer == "torch":
                    import torch

                    torch.cuda.synchronize(lease.device)
                else:
                    wp, dev, _ = cuda()
                    wp.synchronize_device(dev)
                imports.append(perf_counter() - before)
                del lease
            if name != key:
                continue
            if tuple(values.shape) != (len(indices), *shape):
                raise RuntimeError("Incorrect signal dimensions.")
            for i, t in zip(indices, times, strict=True):
                if (
                    t[1] != next_end[i]
                    or t[2] != t[1] + layout["processing_ticks"]
                    or t[3] != t[1] + latency
                    or t[3] > env.tick
                    or t[0] > t[1]
                ):
                    raise RuntimeError(
                        "Incorrect exposure order, missing sample or early delivery."
                    )
                previous[i] = int(t[1])
                next_end[i] += period
                rows += 1
            selected.append((values, times))
        if gpu:
            context().sync()
        return selected

    first = read()
    while not first:
        if env.tick > phase + latency + 2 * period:
            raise RuntimeError("No selected export arrived.")
        advance()
        first = read()
    cold = perf_counter() - start
    checks = {}
    if export:
        a = first[0][0]
        lease = consume(a)
        reference = host(a).reshape(-1)
        pointer = lease.data_ptr() if consumer == "torch" else lease.ptr
        # Instrument the source allocation in this host-only diagnostic. Normal consumers
        # see only the DLPack lease, never the internal write-capable allocation.
        checks["same_pointer"] = pointer == a._owner.map()
        del a
    del first
    for _ in range(warmup):
        advance()
        read()
    if export:
        after = lease.cpu().numpy() if consumer == "torch" else lease.numpy()
        checks["held_across_frames"] = np.array_equal(after.reshape(-1), reference)
        if not all(checks.values()):
            raise RuntimeError("Shared storage or lease lifetime check failed.")
        del lease, reference, after

    rows = 0
    times = []
    imports.clear()
    signals.clear()
    memory = [_memory()]
    next_sample = 10
    clock = perf_counter()
    while (perf_counter() - clock < seconds) if seconds else (len(times) < frames):
        start = perf_counter()
        advance()
        read()
        times.append(perf_counter() - start)
        if perf_counter() - clock >= next_sample:
            memory.append(_memory())
            next_sample += 10
        if pace_hz:
            sleep(max(0, start + 1 / pace_hz - perf_counter()))
    elapsed = perf_counter() - clock
    memory.append(_memory())
    if any(end + latency <= env.tick for end in next_end):
        raise RuntimeError("Missing a due delivery.")
    pending = sum(max(0, (env.tick - end) // period + 1) for end in next_end)
    dropped = sum(s.stats()["dropped_batches"] for s in envs if isinstance(s, Session))
    totals = rows, signals.copy(), previous.copy(), imports.copy()
    if export and consumer == "torch" and period * world.frame_hz == CLOCK_HZ:
        checks.update(_stream_probe(advance, lambda: read()[0]))
    rows, signals, previous, imports = totals
    redraw, copies = [], []
    if key in env.plan().describe()["physical"] and layout["kind"] == "camera":
        for _ in range(4):
            start = perf_counter()
            buffers = [_draw(s, key) for s in envs]
            if gpu:
                context().sync()
            redraw.append(perf_counter() - start)
            if isinstance(buffers[0], DeviceArray):
                start = perf_counter()
                for buf in buffers:
                    host(buf)
                copies.append(perf_counter() - start)
    physics = []
    for _ in range(4):
        start = perf_counter()
        for s in envs:
            s.engine.step(s.engine.frame_step)
        if not serial:
            wp, dev, _ = cuda()
            wp.synchronize_device(dev)
        physics.append(perf_counter() - start)
    return dict(
        schema=SCHEMAS["benchmark"],
        version=PRODUCT_VERSION,
        system=dict(
            python=platform.python_version(),
            os=platform.system(),
            numpy=np.__version__,
            dependencies={
                k: version(k) for k in ("mujoco", "mujoco-warp", "warp-lang") if installed(k)
            },
        ),
        profile=profile,
        path=path,
        count=count,
        moving=moving,
        frames=len(times),
        warmup=warmup,
        execution=env.execution,
        world_sha256=world.digest,
        plan=env.plan().digest,
        stream=key,
        layout=layout,
        render=env.plan().describe()["resources"].get(key, {}).get("render"),
        physics_hz=world.physics_hz,
        world_hz=world.frame_hz,
        cold_to_first_s=round(cold, 4),
        delivered=_metrics(times),
        elapsed_s=round(elapsed, 4),
        delivered_samples=rows,
        consumed=signals,
        wall_samples_s=round(rows / elapsed, 2),
        pending_samples=pending,
        dropped=dropped,
        last_end_ticks=previous,
        pace_hz=pace_hz,
        consumer=consumer if export else "numpy",
        checks=checks,
        consumer_import=_metrics(imports) if imports else None,
        readback=_metrics(copies) if copies else None,
        redraw=_metrics(redraw) if redraw else None,
        physics=_metrics(physics),
        memory={k: max(m[k] for m in memory if k in m) for k in set().union(*memory)},
        memory_samples=memory,
        unavailable_memory={
            k: why
            for k, why in {
                "gpu0_total_used_mib": "NVML unavailable or GPU 0 not visible",
                "process_peak_mib": "psutil process peak working set unavailable",
            }.items()
            if k not in memory[0]
        },
        scope="Cold is session creation to first consumption in this process. Peak GPU is sampled device-wide. Draw and readback are separate post-run probes. Null means inapplicable.",
    )


def installed(key):
    try:
        version(key)
        return True
    except PackageNotFoundError:
        return False


def measure(
    world,
    observer,
    *,
    profile="flat3d",
    count=1,
    frames=24,
    path="dlpack",
    moving=False,
    consumer="warp",
    deterministic=True,
    seconds=0,
    pace_hz=0,
    warmup=3,
    stream=None,
):
    with ExitStack() as stack:
        return _measure(
            stack,
            world,
            observer,
            profile=profile,
            count=count,
            frames=frames,
            path=path,
            moving=moving,
            consumer=consumer,
            deterministic=deterministic,
            seconds=seconds,
            pace_hz=pace_hz,
            warmup=warmup,
            stream=stream,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", nargs="?")
    p.add_argument("--suite", action="store_true")
    p.add_argument("--stream")
    p.add_argument("--throughput", action="store_true")
    p.add_argument("--moving", action="store_true")
    p.add_argument("--profile")
    p.add_argument(
        "--path", choices=["reference", "cpu-numpy", "gpu-numpy", "dlpack"], default="cpu-numpy"
    )
    p.add_argument("--consumer", choices=["torch", "warp"], default="warp")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seconds", type=int, default=0)
    p.add_argument("--pace-hz", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.suite == bool(args.scene):
        p.error("Choose one scene or --suite and a new output path.")
    settings = dict(
        path=args.path,
        consumer=args.consumer,
        frames=args.frames,
        warmup=args.warmup,
        seconds=args.seconds,
        pace_hz=args.pace_hz,
        deterministic=not args.throughput,
    )
    if args.suite:
        if args.moving or args.stream or args.profile or args.count != 1:
            p.error("Use the suite's own rig, stream, profile and count.")
        result = {}
        for name, world, rig, profile, count in _suite():
            if args.path == "reference" and name == "shadows":
                profile = dict(profile, profile="pbr")
            result[name] = measure(world, rig, profile=profile, count=count, **settings)
            print(name, result[name]["wall_samples_s"], "samples/s", flush=True)
    else:
        definition = Scene.load(args.scene)
        definition.render = "flat3d"
        with definition.run(device="cpu") as base:
            world, rig = base.engine.world, base.observer_definition()
        result = measure(
            world,
            rig,
            profile=args.profile or "flat3d",
            count=args.count,
            moving=args.moving,
            stream=args.stream,
            **settings,
        )
        print(result["wall_samples_s"], "samples/s")
    put(args.out, result)


if __name__ == "__main__":
    main()
