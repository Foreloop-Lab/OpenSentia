"""Compile a single sensor definition for preflight, single and batched execution."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from math import prod

from .core.clock import deadline, duration_ticks, period_ticks
from .core.identity import identifier, seed_for
from .core.signals import describe_camera
from .devices import raster_layout
from .errors import require
from .execution import Render, policy, select
from .plugins.runtime import Runtime
from .plugins.sampling import sampling
from .sensing.motion import Graph
from .sensing.receptors import ArraySampler
from .sensing.vision import setup_renderer
from .specs import number
from .storage import canonical, decode, sha


def _action_timing(spec, step):
    delay = duration_ticks(spec["delay"])
    timing = {"delay_ticks": delay}
    if "duration" in spec:
        duration = duration_ticks(spec["duration"])
        timing.update(
            duration_ticks=duration, active_steps=duration // step, wait_steps=delay // step
        )
    return timing


@dataclass(frozen=True, slots=True)
class Plan:
    """A portable immutable description. Resource handles live only in the executor."""

    payload: bytes
    definition_id: str
    digest: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "digest", sha(self.payload))

    def describe(self) -> dict:
        """Return a detached description of the compiled streams, clocks, devices and host identities."""
        return decode(self.payload)


@dataclass(frozen=True, slots=True)
class PlanTemplate:
    """Host-only inputs shared by all rows of the compiled topology."""

    world_id: str
    render: dict | None
    drives: dict
    execution: dict
    resources: dict
    signal_resources: dict

    def bind(
        self,
        graph: Graph,
        physical: dict,
        exports: dict,
        runtime: Runtime | None,
        *,
        world: int | None = None,
        generation: int = 0,
    ) -> Plan:
        observer_id = sha(canonical(graph.spec.to_dict()))
        definition_id = sha(
            canonical(
                dict(
                    observer=observer_id,
                    name=graph.namespace,
                    world=self.world_id,
                    stream_seed=graph.stream_seed,
                    render=self.render,
                    actuators=self.drives,
                )
            )
        )
        description = dict(
            exports,
            execution=self.execution,
            physical=physical["streams"],
            seeds=graph.seed_report(),
            action_timing={
                k: _action_timing(v, graph.step_ticks) for k, v in physical["actions"].items()
            },
            resources=self.resources,
            signal_resources=self.signal_resources,
            host=dict(world_id=self.world_id, observer_id=observer_id, definition_id=definition_id),
        )
        if world is not None:
            description["row"] = dict(world=world, generation=generation)
        if runtime:
            description["flow"] = runtime.plan(world=world)
        return Plan(canonical(description), definition_id)


@dataclass
class Prepared:
    template: PlanTemplate
    physical: dict
    exports: dict
    actuators: dict
    cameras: dict
    arrays: dict
    runtime: Runtime | None

    def plan(self, graph: Graph) -> Plan:
        return self.template.bind(graph, self.physical, self.exports, self.runtime)


def visual_inputs(observers, render):
    sources = [
        s for obs in observers for s in obs.sensors.values() if s.kind in ("camera", "receptors")
    ]
    # Global appearance settings apply to cameras with no local override.
    if sources and not any(s.kind == "camera" and s.render is None for s in sources):
        cfg = (
            render
            if isinstance(render, dict)
            else {"profile": "flat3d" if render is None else render}
        )
        require(
            cfg.get("profile", "flat3d") == "flat3d"
            and set(cfg) <= {"profile", "device", "backend"},
            "render",
            "Omit global appearance settings when no camera inherits them. Set realtime on an environment array directly.",
            "UNSUPPORTED_RENDER",
        )
    return bool(sources)


def _ray_plan(execution, sampler=None):
    device = execution["render"]
    if sampler is not None and sampler.layout.method == "environment":
        return dict(
            method="environment",
            face_px=sampler.layout.face_px,
            profile=sampler.render.plan["profile"],
            backend=sampler.render.config["backend"],
            device=device,
            renderer=sampler.render.plan,
        )
    return dict(
        method="direct",
        profile="flat3d",
        backend="wgpu" if device == "gpu" else "cpu",
        device=device,
        shading="opaque_base_color",
    )


def camera_options(graph, s, options, execution):
    if s.render is None:
        return options
    override = s.render if isinstance(s.render, dict) else {}
    device = override.get("device") or {"cpu": "cpu", "wgpu": "gpu"}.get(
        override.get("backend", ""), execution["render"]
    )
    chosen, _ = select(
        graph.world,
        True,
        s.render,
        "auto",
        execution["physics"],
        device,
        device,
        execution["output"],
        execution["deterministic"],
    )
    return chosen


def _signal_resources(physical, exported, runtime, worlds, batch):
    """Logical bytes in periodic channels. Camera working sets are reported separately."""
    channels = {}
    history = {}
    for name, spec in exported["streams"].items():
        size = prod(spec["shape"]) * (1 if spec["dtype"] == "uint8" else 4)
        period = period_ticks(spec["hz"]) if spec["hz"] else None
        delay = deadline(0, spec)
        slots = (delay + period - 1) // period if period else None
        channels[name] = dict(
            sample_bytes_per_world=size,
            period_ticks=period,
            latency_ticks=delay,
            samples_in_flight_per_world=slots,
            payload_bytes_per_second=size * spec["hz"] * worlds if period else None,
            in_flight_payload_bytes=size * worlds * slots if period else None,
            # Batch stores local ticks and generations. Session retains four clock columns.
            in_flight_clock_bytes=(16 if batch else 32) * worlds * slots if period else None,
        )
    for key, spec in physical["streams"].items():
        if spec["kind"] == "imu":
            history[key] = 12 * 8 * worlds
        elif spec.get("max_exposure_ticks"):
            history[key] = prod(spec["shape"]) * 4 * worlds
        elif spec.get("optics", {}).get("temporal_aa") or spec.get("exposure_window_ticks"):
            history[key] = None
    if runtime:
        for node in runtime.nodes:
            if node.op.stateful:
                history["plugin." + node.id] = node.kernel.size * 4 if node.kernel else None
    return dict(
        worlds=worlds,
        channels=channels,
        history_bytes=history,
        scope="Logical periodic exports at steady state with aligned worlds. History can alias outputs. Null means variable cost.",
        excludes=[
            "unread blocks",
            "inspection",
            "camera working sets",
            "allocation overhead",
            "temporary buffers",
            "partial batch padding",
        ],
    )


def compile_inputs(graphs, options, execution, actuators, cleanup, *, engine=None, batch=False):
    g = graphs[0]
    physical = g.calibration()
    drives = g.bind_actuators(actuators or {}, physical)
    sampled = sampling(g, execution, options, engine) if g.spec._flow else {}
    cameras, arrays, resources, devices = {}, dict(sampled), {}, {}
    for k, s in g.outputs.items():
        if k in sampled:
            resources[k] = dict(rays=sampled[k].rays, render=_ray_plan(execution))
        elif s.kind == "camera":
            opts = camera_options(g, s, options, execution)
            views, renderer = setup_renderer(g, k, opts, execution, len(graphs))
            require(
                not batch or (renderer.config["backend"] == "wgpu" and renderer.optics is None),
                "camera",
                "Use instantaneous wgpu cameras in Batch.",
                "UNSUPPORTED_BATCH",
            )
            describe_camera(physical["streams"][k], views, renderer)
            cameras[k] = (opts, views, renderer)
            devices[k] = "gpu" if renderer.config["backend"] == "wgpu" else "cpu"
            resources[k] = dict(frames=renderer.frame_resources, render=renderer.plan)
        elif s.kind == "receptors":
            arrays[k] = ArraySampler(s, g, engine, execution, worlds=len(graphs))
            require(
                not batch or not arrays[k].span,
                "exposure_ticks",
                "Use instantaneous receptor samples in Batch.",
                "UNSUPPORTED_BATCH",
            )
            resources[k] = dict(
                rays=len(s.receptors.directions) * s.receptors.samples,
                render=_ray_plan(execution, arrays[k]),
            )
    runtime = None
    exported = physical
    if g.spec._flow:
        runtime = Runtime(graphs, physical, execution, sampled, devices)
        cleanup.callback(runtime.close)
        exported = runtime.calibration
    template = PlanTemplate(
        g.world.digest,
        options,
        {k: asdict(a) for k, a in drives.items()},
        execution,
        resources,
        _signal_resources(physical, exported, runtime, len(graphs), batch),
    )
    return Prepared(template, physical, exported, drives, cameras, arrays, runtime)


def session_inputs(
    observer_type,
    world,
    observer=None,
    *,
    observers=None,
    stream_seed=0,
    render=None,
    device="auto",
    physics_device=None,
    render_device=None,
    sensor_device=None,
    output="auto",
    deterministic=True,
    actuators=None,
):
    """Resolve named rigs and devices once for both host preflight and live execution."""
    require(
        observer is None or observers is None,
        "observer",
        "Supply one observer or a named mapping.",
    )
    stream_seed = number(stream_seed, "stream_seed", 0, 2**32 - 1, integer=True)
    specs = {"default": observer or observer_type.stereo()} if observers is None else observers
    require(
        isinstance(specs, dict)
        and specs
        and all(isinstance(s, observer_type) for s in specs.values()),
        "observers",
        "Provide named observers.",
    )
    visual = visual_inputs(specs.values(), render)
    options, execution = select(
        world,
        visual,
        render,
        device,
        physics_device,
        render_device,
        sensor_device,
        output,
        deterministic,
    )
    drives = actuators or {}
    if observers is None:
        drives = {"default": drives}
    require(not set(drives) - set(specs), "actuators", "Assign actuators to existing observers.")
    for key in specs:
        identifier(key)
    return specs, drives, stream_seed, options, execution


def batch_inputs(
    observer_type, world, count, observer, render, output, seed, deterministic, capacity
):
    """Check the same batch topology, seeds and device policy for preflight and execution."""
    count = number(count, "count", 1, 2**31 - 1, integer=True)
    seed = number(seed, "stream_seed", 0, 2**32 - 1, integer=True)
    capacity = number(capacity, "capacity", 1, 100000, integer=True)
    multiple = isinstance(observer, (list, tuple))
    specs = observer if multiple else (observer,)
    require(
        (not multiple or len(specs) == count) and all(isinstance(o, observer_type) for o in specs),
        "observer",
        "Supply one definition or one observer per world.",
    )
    g = Graph(specs[0], world, stream_seed=seed)
    require(
        not g.mounts and all(not a.animated for a in world.visuals.values()),
        "batch",
        "Use kinematic frames and rigid visuals in Batch.",
        "UNSUPPORTED_BATCH",
    )
    require(
        all(s.kind in ("camera", "receptors", "joint", "imu", "echo") for s in g.outputs.values()),
        "sensors",
        "Use Session for contact signals.",
        "UNSUPPORTED_BATCH",
    )

    require(
        world.backend == "mujoco",
        "backend",
        "Choose MuJoCo and install the batch extra.",
        "GPU_PHYSICS_UNAVAILABLE",
    )
    number(count, "count", 1, raster_layout().worlds, integer=True)
    if not multiple:
        specs = specs * count
    seeds = [seed if i == 0 else seed_for(seed, i) for i in range(count)]
    graphs = [g] + [Graph(specs[i], world, stream_seed=seeds[i]) for i in range(1, count)]
    starts = [o.to_dict() for o in specs]
    require(
        all(item.get("flow") == starts[0].get("flow") for item in starts),
        "flow",
        "Use one homogeneous plugin plan across batched worlds.",
    )

    def signature(graph):
        return (
            [(n, f.parent, f.joint, f.mount) for n, f, _ in graph.nodes],
            list(graph.groups.items()),
            {name: replace(s, seed=None) for name, s in graph.sensors.items()},
        )

    layout = signature(g)
    require(
        all(signature(x) == layout for x in graphs[1:]),
        "observer",
        "Share the frame topology, sensors and drives across a batch.",
    )

    options, execution = select(
        world, visual_inputs(specs, render), render, "gpu", None, None, None, output, deterministic
    )
    return graphs, starts, seeds, options, execution, capacity


def preflight_batch(
    observer_type,
    world,
    observer,
    count,
    render,
    output,
    actuators,
    stream_seed,
    deterministic,
    capacity,
):
    graphs, _, _, options, execution, _ = batch_inputs(
        observer_type, world, count, observer, render, output, stream_seed, deterministic, capacity
    )
    with ExitStack() as cleanup:
        prepared = compile_inputs(graphs, options, execution, actuators, cleanup, batch=True)
        # The resource report covers all rows. The first row identifies the shared plan.
        return prepared.template.bind(
            graphs[0], prepared.physical, prepared.exports, prepared.runtime, world=0, generation=0
        )


def preflight(observer_type, world, observer, **settings) -> dict[str, Plan]:
    """Compile without creating a physics engine, advancing its clock or taking a sample."""
    specs, drives, seed, options, execution = session_inputs(
        observer_type, world, observer, **settings
    )
    plans = {}
    with ExitStack() as cleanup:
        for key, spec in specs.items():
            graph = Graph(spec, world, key, seed)
            prepared = compile_inputs([graph], options, execution, drives.get(key, {}), cleanup)
            plans[key] = prepared.plan(graph)
    return plans


def describe(
    observer,
    world,
    *,
    render=None,
    device="auto",
    devices=None,
    output="auto",
    actuators=None,
    deterministic=True,
    name="default",
    stream_seed=0,
):
    """Apply the same preflight as Scene.validate for a single named rig."""
    plans = preflight(
        type(observer),
        world,
        None,
        observers={name: observer},
        actuators={name: actuators or {}},
        render=render.to_dict() if isinstance(render, Render) else render,
        output=output,
        stream_seed=stream_seed,
        deterministic=deterministic,
        **policy(device, devices),
    )
    return plans[name].describe()
