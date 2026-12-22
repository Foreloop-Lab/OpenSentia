"""Static estimates for a compiled target. No solver state or device measurements."""

from .core.clock import duration_ticks, period_ticks
from .errors import require
from .worlds.precision import precision_warnings


def _transfers(plan):
    execution = plan["execution"]
    target = "cpu" if execution["output"] == "numpy" else "gpu"
    result = []
    flow = plan.get("flow")
    for key, spec in plan["physical"].items():
        kind = spec["kind"]
        device = "cpu" if kind in ("joint", "echo") else execution["sensors"]
        render = plan["resources"].get(key, {}).get("render", {})
        if render:
            settings = render.get("settings", render)
            device = "gpu" if settings["backend"] == "wgpu" else "cpu"
            if settings["backend"] == "mitsuba" and settings["device"] == "gpu":
                result.append(dict(channel=key, stage="radiance", source="gpu", destination="cpu"))
        if (
            kind in ("camera", "receptors", "sound", "touch", "vibration")
            and execution["physics"] != device
        ):
            result.append(
                dict(
                    channel=key,
                    stage="scene_or_contacts",
                    source=execution["physics"],
                    destination=device,
                )
            )
        if not flow and device != target:
            result.append(dict(channel=key, stage="output", source=device, destination=target))
    if flow:
        for node in flow["nodes"]:
            result.extend(dict(stage="plugin", **v) for v in node["transfers"])
        result.extend(dict(stage="output", **v) for v in flow["transfers"])
    return result


def checks(world, plans, *, batch, capacity, read_interval):
    step = period_ticks(world.physics_hz)
    interval = duration_ticks(read_interval, "read_interval") if read_interval is not None else None
    if interval is not None:
        require(
            interval > 0 and interval % step == 0,
            "read_interval",
            "Read at positive whole physics step intervals.",
            "TIMING_ERROR",
            step_ticks=step,
        )
    warnings = precision_warnings(world)
    queues = {}
    for name, plan in plans.items():
        channels = plan["signal_resources"]["channels"]
        events = []
        schedules = []
        for k, info in channels.items():
            period = info["period_ticks"]
            if not period:
                events.append(k)
                continue
            # A session coalesces simultaneous arrivals at the next physics boundary.
            # A batch queues each channel separately, with one mask for all active rows.
            phase = plan["streams"][k]["phase_ticks"] + info["latency_ticks"]
            stride = max(step, period)
            schedules.append((stride, ((phase + step - 1) // step * step) % stride))
        blocks = None
        if interval is not None:
            if not batch:
                schedules = list(set(schedules))
            blocks = sum((interval + p - 1) // p for p, _ in schedules)
            if not batch:
                blocks = min(blocks, interval // step)
            if blocks > capacity:
                warnings.append(
                    dict(
                        code="QUEUE_PRESSURE_RISK",
                        observer=name,
                        capacity=capacity,
                        periodic_block_bound=blocks,
                        remedy="Drain more often or increase capacity. Allow extra space for events.",
                    )
                )
        queues[name] = dict(
            capacity=capacity,
            read_interval_ticks=interval,
            periodic_block_bound=blocks,
            event_streams=events,
            payload_bytes_per_second=sum(
                i["payload_bytes_per_second"] or 0 for i in channels.values()
            ),
            in_flight_payload_bytes=sum(
                i["in_flight_payload_bytes"] or 0 for i in channels.values()
            ),
            transfers=_transfers(plan),
        )
    return dict(
        simulated_steps=0,
        device_probe="on selection",
        solver_initialized=False,
        warnings=warnings,
        queues=queues,
        scope="Periodic bounds between full drains after tick zero, aligned worlds, no events or resets. Logical payload and stage crossings only. Mass ratios use declared masses. Solver contacts, actual copies, peak memory and throughput require runtime checks.",
    )
