"""Local scene control, causal capture and integrity checks."""

import argparse
import difflib
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from . import Devices, MeshAsset, Recording, Scene
from .core.clock import advance_steps, duration_ticks
from .errors import SentiaError, require
from .rendering.config import capabilities
from .schema import FLIGHT, scene_schema
from .storage import canonical, fresh, put
from .version import PRODUCT_VERSION, SCHEMAS, version_info
from .worlds.catalog import DESIGNS


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        raise SentiaError("INVALID_ARGUMENT", "argv", f"Check {self.prog} --help.", detail=message)


def _options(cmd):
    cmd.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Trust this installed perception plugin ID. Repeat for more.",
    )
    cmd.add_argument("--manifest", type=Path, help="Local plugin manifest.")
    cmd.add_argument("--observer", help="Named observer in a shared world.")
    cmd.add_argument("--stream", help="Named image stream to preview.")
    cmd.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        help="One device policy. Demos default to CPU and recipes default to auto.",
    )
    for key in ("physics", "render", "sensor"):
        cmd.add_argument(
            f"--{key}-device",
            choices=("auto", "cpu", "gpu"),
            help="Use stage policies instead of a global device.",
        )
    cmd.add_argument(
        "--throughput", action="store_true", help="Allow unordered GPU solver reductions."
    )


def _parser():
    cli = _Parser(
        prog="opensentia",
        description="Build a world, collect delivered signals and check a recording.",
        epilog="Installed reference:\n  opensentia docs --path\n\nExamples:\n  opensentia doctor\n  opensentia demo flight\n  opensentia init flight\n  opensentia run flight.yaml --duration 100ms\n\nUse --json for machine-readable output and errors.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cli.add_argument(
        "--version", action="version", version=PRODUCT_VERSION, help="Show the product version."
    )
    cli.add_argument(
        "--json",
        action="store_true",
        help="Emit a structured result. Accepted before or after any command.",
    )
    commands = cli.add_subparsers(
        dest="command", title="Commands", metavar="COMMAND", required=True
    )

    def command(name, summary):
        return commands.add_parser(
            name,
            help=summary,
            description=summary,
            epilog="Add --json for machine-readable results.",
        )

    command("docs", "Print the installed Markdown index path.").add_argument(
        "--path", action="store_true", help="Print the directory containing the reference."
    )
    command("doctor", "Check installation, devices and optional packages.").add_argument(
        "--probe", action="store_true", help="Exercise CUDA transfers and Mitsuba contexts."
    )
    demo = command("demo", "Run an installed example. Defaults to flight.")
    names = ("flight", "same-now")
    demo.add_argument("name", nargs="?", choices=names, help="Built-in scene. Defaults to flight.")
    demo.add_argument(
        "--list", action="store_true", help="List the installed examples without running."
    )
    init = command("init", "Create an editable flight YAML or paired same-now directory.")
    init.add_argument(
        "name", nargs="?", default="flight", choices=names, help="Template to export."
    )
    init.add_argument("--out", type=Path, help="New file or pair directory.")
    validate = command("validate", "Compile the selected scene without sampling.")
    validate.add_argument("scene", type=Path, help="YAML or JSON scene file.")
    _options(validate)
    validate.add_argument(
        "--target",
        choices=("session", "batch"),
        default="session",
        help="Check a single session or GPU batch.",
    )
    validate.add_argument("--count", type=int, default=1, help="Number of worlds in a batch.")
    validate.add_argument(
        "--output",
        choices=("auto", "numpy", "device", "dlpack"),
        help="Expected consumer device policy.",
    )
    validate.add_argument("--capacity", type=int, help="Maximum unread delivery blocks.")
    validate.add_argument("--read-interval", help="Time between full drains, for example 20ms.")
    run = command("run", "Advance a recipe and record delivered signals.")
    run.add_argument("scene", type=Path, help="YAML or JSON scene file.")
    for cmd in (demo, run):
        cmd.add_argument(
            "--out",
            type=Path,
            help="Fresh output directory. Defaults to a unique path under runs/.",
        )
        _options(cmd)
        length = cmd.add_mutually_exclusive_group()
        length.add_argument("--duration", help="Exact interval such as 100ms or 1s.")
        length.add_argument(
            "--frames",
            type=int,
            help="World frame intervals after tick zero. Default 35, fixed at 25 for same-now.",
        )
        length.add_argument("--steps", type=int, help="Physics integration steps.")
        length.add_argument(
            "--ticks", type=int, help="Integer 48 kHz ticks aligned to the physics step."
        )
        cmd.add_argument("--inspect", action="store_true", help="Write isolated host diagnostics.")
        cmd.add_argument(
            "--snapshot", action="store_true", help="Save a privileged recovery snapshot."
        )
    inspect = command("inspect", "Summarize a scene, mesh, recording or capture directory.")
    inspect.add_argument("path", type=Path, help="Recipe, mesh, recording or capture directory.")
    inspect.add_argument("--scale", type=float, help="Mesh scale in metres per source unit.")
    inspect.add_argument("--up", choices=("Y", "Z"), help="Up axis in the source mesh.")
    inspect.add_argument(
        "--origin", choices=("center", "source", "base"), help="Local mesh origin."
    )
    inspect.add_argument(
        "--filter-override",
        choices=("nearest", "bilinear", "trilinear"),
        help="Texture filter override for import.",
    )
    inspect.add_argument("--source", help="Asset provenance for the import manifest.")
    inspect.add_argument("--license-name", help="License declared for the source asset.")
    for name, description in (
        ("verify", "Verify a recording or a complete same-now run."),
        ("replay", "Export one exact, delivered exposure as a PNG."),
    ):
        cmd = command(name, description)
        cmd.add_argument("record", type=Path, help="An .osr recording or a run directory.")
        if name == "replay":
            cmd.add_argument("--stream", help="Named image stream.")
            position = cmd.add_mutually_exclusive_group()
            position.add_argument(
                "--index", type=int, default=0, help="Zero-based exposure index. Default 0."
            )
            position.add_argument("--end-tick", type=int, help="Exact exposure end tick.")
            position.add_argument("--time", help="Exact exposure end such as 200ms.")
            cmd.add_argument("--out", type=Path, required=True, help="New PNG path.")
    command("schema", "Describe supported recipe inputs.").add_argument(
        "kind", nargs="?", choices=("scene",), default="scene", help="Recipe vocabulary."
    )
    plugins = command(
        "plugins", "Discover metadata or explicitly check a trusted perception plugin."
    )
    plugins.add_argument(
        "action",
        choices=("list", "info", "check"),
        help="list and info read metadata. check loads trusted code.",
    )
    plugins.add_argument("name", nargs="?", help="Plugin ID for info or check.")
    plugins.add_argument("--manifest", type=Path, help="Additional static plugin manifest.")
    connectors = command("connectors", "List connectors or run an explicitly selected provider.")
    connectors.add_argument(
        "action",
        choices=("list", "run"),
        help="list reads metadata. run invokes a trusted provider.",
    )
    connectors.add_argument("name", nargs="?", help="Connector ID for run.")
    connectors.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="Arguments passed to the selected provider."
    )
    return cli


def _destination(label):
    for index in range(1, 100000):
        path = Path("runs") / f"{label}-{index:03d}"
        if not path.exists():
            return path
    raise SentiaError("OUTPUT_EXISTS", "out", "Specify a fresh path with --out.")


def _settings(args):
    if args.physics_device or args.render_device or args.sensor_device:
        devices = Devices(
            args.physics_device or "auto",
            args.render_device or "auto",
            args.sensor_device or "auto",
        )
    else:
        devices = None
    return dict(
        device=args.device or "auto",
        devices=devices,
        output="numpy",
        deterministic=not args.throughput,
    )


def _run(args):
    if args.command == "demo":
        if args.list:
            require(
                all(
                    v is None or v is False or v == []
                    for k, v in vars(args).items()
                    if k not in ("command", "list")
                ),
                "demo",
                "Use demo --list on its own.",
            )
            return dict(
                examples={
                    "flight": "Stereo motion behind a barrier with 5 ms delivery delay.",
                    "same-now": "Different histories, identical present stereo and distinct futures.",
                }
            )
        args.name = args.name or "flight"
        args.device = (
            "cpu"
            if args.device is None
            and not any((args.physics_device, args.render_device, args.sensor_device))
            else args.device
        )
        if args.name == "same-now":
            return _pair(args)
        args.scene = FLIGHT
    trusted = []
    if args.plugin:
        from .plugins import load

        trusted = [load(k, args.manifest) for k in args.plugin]
    scene = Scene.load(args.scene, plugins=trusted)
    options = _settings(args)
    if args.command == "validate":
        options["output"] = args.output or ("device" if args.target == "batch" else "numpy")
        report = scene.validate(
            target=args.target,
            count=args.count,
            read_interval=args.read_interval,
            capacity=args.capacity,
            **options,
        )
        if args.observer is not None or args.stream is not None:
            plans = report["plans"]
            key = args.observer or (next(iter(plans)) if len(plans) == 1 else None)
            require(key in plans, "observer", "Select a named observer.", available=list(plans))
            if args.stream is not None:
                require(
                    plans[key]["streams"].get(args.stream, {}).get("kind") == "camera",
                    "stream",
                    "Select a display stream.",
                )
        return report
    args.out = args.out or _destination(args.scene.stem)
    if args.duration is not None:
        args.ticks = duration_ticks(args.duration)
    if args.ticks is None and args.steps is None and args.frames is None:
        args.frames = 35
    with scene.run(**options) as env:
        return _capture(env, args)


def _pair(args):
    from .demos.same_now import INSTANTS, check_pair, recipe

    export = args.command == "init"
    if not export:
        require(
            args.frames in (None, INSTANTS - 1)
            and args.duration is None
            and args.ticks is None
            and args.steps is None,
            "duration",
            "Use the fixed 25 intervals for same-now.",
        )
        require(
            not args.plugin
            and not args.manifest
            and args.observer in (None, "default")
            and args.stream in (None, "rgb"),
            "demo",
            "Use the paired settings or edit the two recipes with init same-now.",
        )
    root = fresh(args.out or (Path("same-now") if export else _destination("same-now")))
    scenes = {}
    for name, direction in (("a", 1), ("b", -1)):
        path = (root if export else root / "host") / f"{name}.json"
        put(path, recipe(direction))
        scenes[name] = str(path)
    if export:
        return dict(path=str(root), scenes=scenes)
    summaries = {}
    for name, path in scenes.items():
        settings = dict(
            vars(args), command="run", frames=INSTANTS - 1, scene=Path(path), out=root / name
        )
        summaries[name] = _run(argparse.Namespace(**settings))
    report = check_pair(root)
    put(root / "host" / "comparison.json", dict(cli_schema=SCHEMAS["cli"], **report))
    return dict(path=str(root), scenes=scenes, branches=summaries, comparison=report)


def _png(path, image):
    require(path.suffix.lower() == ".png", "out", "Use a PNG output name.")
    buf = BytesIO()
    image.save(buf, format="PNG")
    put(path, buf.getvalue())


def _eyes(values):
    data = np.concatenate(values, axis=1)
    return Image.fromarray(data[:, :, 0] if data.shape[-1] == 1 else data)


def _capture(env, args):
    samples = {}
    last = None
    actor = env.port(args.observer)
    others = [k for k in env.observer_branches if k != actor.calibration["observer"]]
    stream = actor.calibration["default_camera"] if args.stream is None else args.stream
    require(
        stream is None or stream in actor.calibration.source.images,
        "stream",
        "Choose a configured camera.",
    )
    remaining = advance_steps(
        env.step_ticks,
        env.engine.frame_step,
        steps=args.steps,
        ticks=args.ticks,
        frames=args.frames,
    )
    out = fresh(args.out)
    with env.record(out / "signals.osr", observer=args.observer):
        while True:
            batch = actor.read()
            for other in others:
                env.read(observer=other)
            for key, sample in batch.items():
                samples[key] = samples.get(key, 0) + len(sample.values)
            if stream in batch:
                from .sensing.preview import rgb_frame

                last = rgb_frame(batch[stream]).numpy()
            if not remaining:
                break
            steps = min(remaining, env.engine.frame_step, 128)
            env.advance(steps=steps)
            remaining -= steps
    if last is not None:
        _png(out / "received.png", _eyes(last))
    host = out / "host"
    put(host / "execution.json", env.manifest())
    if args.inspect:
        from .inspection import overlay, physics

        if (
            stream is not None
            and actor.calibration["streams"][stream]["provenance"]["geometry"] == "physical"
        ):
            image, info = overlay(env.camera(stream, observer=args.observer))
            _png(host / "collision.png", image)
        else:
            info = physics(env)
        info["assets"] = {k: v.manifest for k, v in env.engine.world.visuals.items()}
        put(host / "physics.json", dict(info, schema=SCHEMAS["physics"]))
    if args.snapshot:
        put(host / "state.json", env.snapshot())
    return dict(
        path=str(out),
        execution=env.execution,
        plan_digest=env.plan(args.observer).digest,
        recording=str(out / "signals.osr"),
        host=str(host),
        preview=str(out / "received.png") if last is not None else None,
        pending_samples=env.stats(args.observer)["pending_samples"],
        tick=env.tick,
        clock_hz=env.clock_hz,
        samples=samples,
        pending_bytes=env.stats(args.observer)["pending_bytes"],
        dropped_batches=env.stats(args.observer)["dropped_batches"],
    )


def _dispatch(args):
    if args.command == "docs":
        index = Path(__file__).resolve().with_name("docs") / "INDEX.md"
        require(index.is_file(), "docs", "Reinstall the complete wheel.", "DOCS_MISSING")
        return dict(path=str(index.parent if args.path else index))
    if args.command == "connectors":
        from .connectors import API_VERSION, discover

        if args.action == "list":
            require(
                not args.name and not args.arguments,
                "connectors",
                "Use connectors list without an ID.",
            )
            return dict(api=API_VERSION, connectors=discover())
        from .connectors.registry import load

        require(args.name, "name", "Use connectors run ID.")
        command = getattr(load(args.name), "cli", None)
        require(
            callable(command),
            "command",
            "Use this connector through the Python API.",
            "CONNECTOR_UNAVAILABLE",
        )
        try:
            return dict(connector=args.name, result=command(args.arguments))
        except (ValueError, RuntimeError, ImportError) as exc:
            raise SentiaError("CONNECTOR_ERROR", args.name, str(exc)) from exc
    if args.command == "plugins":
        from .plugins import API_VERSION, discover, info, load
        from .plugins.api import descriptor

        if args.action == "list":
            require(not args.name, "plugins", "Use plugins list without an ID.")
            return dict(api=API_VERSION, plugins=discover(args.manifest))
        require(args.name, "name", "Supply the plugin ID.")
        if args.action == "info":
            return dict(api=API_VERSION, plugin=info(args.name, args.manifest))
        try:
            return dict(api=API_VERSION, plugin=descriptor(load(args.name, args.manifest)))
        except (ValueError, TypeError) as exc:
            raise SentiaError(
                "PLUGIN_INVALID",
                "config",
                "Check plugin defaults or provide a configured instance in Python.",
            ) from exc
    if args.command == "doctor":
        from .probes import probe

        installed = {}
        for name in (
            "numpy",
            "Pillow",
            "PyYAML",
            "mujoco",
            "mujoco-warp",
            "warp-lang",
            "mitsuba",
            "drjit",
        ):
            try:
                installed[name] = version(name)
            except PackageNotFoundError:
                installed[name] = None
        render = capabilities()
        gpu = render["backends"]["wgpu"]["available"]
        return dict(
            platform=dict(
                os=platform.system(),
                arch=platform.machine(),
                python=platform.python_version(),
                interpreter=sys.executable,
            ),
            installed=installed,
            recommendation="Use --physics-device cpu --render-device gpu with a reference world."
            if gpu
            else "Use --device cpu. Check Vulkan drivers for GPU rendering.",
            version=PRODUCT_VERSION,
            versions=version_info(),
            physics={
                "reference": True,
                "mujoco": find_spec("mujoco") is not None,
                "mjwarp": find_spec("mujoco_warp") is not None,
            },
            shapes=sorted([*DESIGNS, "compound"]),
            render=render,
            assets=["gltf", "glb", "obj"],
            availability="wgpu opens an adapter. Optional checks cover only the reported operations.",
            **probe(args.probe),
        )
    if args.command == "init":
        if args.name == "same-now":
            return _pair(args)
        path = args.out or Path("flight.yaml")
        require(path.suffix.lower() in (".yaml", ".yml"), "out", "Choose a YAML file.")
        return dict(path=str(path), sha256=put(path, FLIGHT.read_bytes()))
    if args.command == "inspect":
        opts = {
            key: getattr(args, key)
            for key in ("scale", "up", "origin", "filter_override", "source", "license_name")
            if getattr(args, key) is not None
        }
        suffix = args.path.suffix.lower()
        if suffix in (".gltf", ".glb", ".obj"):
            return dict(asset=MeshAsset.load(args.path, **opts).manifest)
        require(not opts, "inspect", "Use mesh options only with an asset.")
        if suffix in (".yaml", ".yml", ".json") and not args.path.is_dir():
            scene = Scene.load(args.path)
            return dict(
                path=str(args.path),
                world=scene.world.backend,
                objects=list(scene.world.objects),
                observers={
                    k: list(o.sensors)
                    for k, o in (scene.observers or {"default": scene.observer}).items()
                },
                render=scene.render.to_dict(),
            )
        args.record = args.path
    if args.command == "schema":
        return scene_schema()
    if args.command in ("run", "validate", "demo"):
        return _run(args)
    if args.record.is_dir() and (args.record / "a" / "signals.osr").is_file():
        require(args.command != "replay", "record", "Choose subdirectory a or b for replay.")
        from .demos.same_now import check_pair

        return dict(path=str(args.record), integrity=True, comparison=check_pair(args.record))
    record = Recording(
        args.record / "signals.osr" if args.record.is_dir() else args.record,
        stream=getattr(args, "stream", None),
    )
    if args.command == "verify":
        return record.verify()
    if args.command == "inspect":
        return dict(
            path=str(record.path),
            streams={
                k: {n: v.get(n) for n in ("kind", "dtype", "shape", "hz", "delay_ticks", "views")}
                for k, v in record.calibration["streams"].items()
            },
            **record.verify(),
        )
    if args.time is not None:
        args.end_tick = duration_ticks(args.time, "time")
    ticks = record.rgb_ticks
    if args.end_tick is None:
        require(
            0 <= args.index < len(ticks),
            "index",
            "Choose an RGB index inside the delivered recording.",
            available=len(ticks),
        )
        args.end_tick = ticks[args.index]
    frame = record.rgb_at(args.end_tick)
    _png(args.out, _eyes(frame.numpy()))
    return dict(
        path=str(args.out),
        index=ticks.index(args.end_tick),
        source=frame.source,
        render_reference=record.render_reference,
        release_tick=frame.release_tick,
        timing=frame.timing,
        read_tick=frame.read_tick,
        key=frame.key,
        eyes=frame.eyes,
    )


def _counts(samples):
    return ", ".join(f"{key} {value}" for key, value in samples.items()) or "none"


def _human(cmd, result):
    if cmd == "docs":
        return result["path"]
    if cmd == "doctor":
        host = result["platform"]
        gpu = result["render"]["backends"]["wgpu"]
        names = [f"{k} {v}" for k, v in result["installed"].items() if v]
        lines = [
            f"OpenSentia {PRODUCT_VERSION}   Python {host['python']}   {host['os']} {host['arch']}",
            "Interpreter  " + host["interpreter"],
            "Packages     " + ", ".join(names),
            "Physics      reference (default)"
            + (", mujoco" if result["physics"]["mujoco"] else ""),
            "Rendering    CPU, " + (gpu["adapter"] if gpu["available"] else "GPU unavailable"),
        ]
        if not gpu["available"]:
            lines.append(gpu["reason"]["remedy"])
        for name, entry in result["checks"].items():
            reason = entry.get("reason", "")
            if isinstance(reason, dict):
                reason = reason["remedy"]
            if entry["status"] != "not_probed":
                lines.append(f"{name}  {entry['status']} {reason}".rstrip())
        return "\n".join([*lines, result["recommendation"]])
    if "examples" in result:
        return "\n".join(f"{k:12} {v}" for k, v in result["examples"].items())
    if cmd == "init":
        return f"Created {result['path']}"
    if "comparison" in result:
        lines = [f"Verified stereo pair   {result['path']}"]
        for label, entry in result["comparison"].items():
            lines.append(
                f"{label:8} tick {entry['timing'][1]:5}   changed bytes   {_counts(entry['changed_bytes'])}"
            )
        return "\n".join(lines)
    if cmd in ("run", "demo"):
        e = result["execution"]
        return (
            f"Recorded {result['path']}   tick {result['tick']}   {result['tick'] / result['clock_hz']:.6g} s\n"
            f"Physics {e['physics']}   rendering {e['render']}   sensors {e['sensors']}   output {e['output']}\n"
            f"Delivered {_counts(result['samples'])}   pending {_counts(result['pending_samples'])}   dropped batches {result['dropped_batches']}\n"
            f'Check with opensentia verify "{result["path"]}"'
        )
    if cmd == "validate":
        lines = [f"Valid   {result['target']}   worlds {result['count']}   no simulation steps"]
        for name, plan in result["plans"].items():
            e = plan["execution"]
            lines.append(
                f"{name}   physics {e['physics']}   rendering {e['render']}   sensors {e['sensors']}"
            )
            for key, stream in plan["streams"].items():
                lines.append(
                    f"  {key}   {stream['dtype']} {tuple(stream['shape'])}   {stream['hz'] or 'event'}"
                )
            queue = result["checks"]["queues"][name]
            lines.append(
                f"  Periodic payload {queue['payload_bytes_per_second']} B/s   output {e['output']}"
            )
            if queue["periodic_block_bound"] is not None:
                lines.append(
                    f"  Periodic blocks between drains <= {queue['periodic_block_bound']}   capacity {queue['capacity']}"
                )
            for transfer in queue["transfers"]:
                lines.append(
                    f"  {transfer.get('channel', transfer.get('input'))}   {transfer['stage']}   {transfer['source']} -> {transfer['destination']}"
                )
        for warning in result["checks"]["warnings"]:
            lines.append(
                "Warning   "
                + warning["code"]
                + "   "
                + warning.get("remedy", warning.get("body", ""))
            )
        return "\n".join(lines)
    if cmd == "verify":
        return f"Verified {result['batches']} batches   {_counts(result['samples'])}   {result['read_events']} reads"
    if cmd == "replay":
        return f"Saved {result['path']}   exposure end {result['timing'][1]}   arrival {result['timing'][3]}   read {result['read_tick']}"
    if "asset" in result:
        a = result["asset"]
        return f"{a['format']}   {a['triangles']} triangles   {a['primitives']} primitives\nSHA-256 {a['sha256']}"
    if cmd == "schema":
        return "\n".join(
            [
                result["schema"],
                result["coordinates"],
                *(f"{k:12} {v}" for k, v in result["fields"].items()),
                "Use --json for all fields, defaults and constraints.",
            ]
        )
    if cmd in ("plugins", "connectors") and cmd in result:
        return (
            "\n".join(str(item.get("name", item.get("id", item))) for item in result[cmd])
            or f"No {cmd} discovered."
        )
    return json.dumps(result, ensure_ascii=False, indent=2)


def main(argv=None):
    tokens = list(sys.argv[1:] if argv is None else argv)
    structured = "--json" in tokens
    tokens = [item for item in tokens if item != "--json"]
    cli = _parser()
    try:
        commands = next(
            a.choices for a in cli._actions if isinstance(a, argparse._SubParsersAction)
        )
        if not tokens:
            if structured:
                print(
                    canonical(dict(cli_schema=SCHEMAS["cli"], commands=list(commands)))
                    .decode()
                    .strip()
                )
            else:
                cli.print_help()
            return 0
        if tokens[0] == "--version" and structured:
            print(
                canonical(dict(cli_schema=SCHEMAS["cli"], version=PRODUCT_VERSION)).decode().strip()
            )
            return 0
        if not tokens[0].startswith("-") and tokens[0] not in commands:
            match = difflib.get_close_matches(tokens[0], commands, n=1)
            hint = f"Did you mean opensentia {match[0]}?" if match else "Run opensentia --help."
            raise SentiaError("INVALID_ARGUMENT", "command", hint, actual=tokens[0])
        args = cli.parse_args(tokens)
        result = _dispatch(args)
        print(
            canonical(dict(result, cli_schema=SCHEMAS["cli"])).decode().strip()
            if structured
            else _human(args.command, result)
        )
        return 0
    except SentiaError as exc:
        error = exc.details
    except OSError as exc:
        error = SentiaError(
            "IO_ERROR",
            "path",
            "Check local file access and output names.",
            errno=exc.errno,
            actual=exc.filename,
        ).details
    if structured:
        print(canonical(dict(error, cli_schema=SCHEMAS["cli"])).decode().strip(), file=sys.stderr)
    else:
        info = error["witness"]
        actual = info.get("actual", info.get("detail", info.get("unknown")))
        value = f" = {actual!r}" if actual is not None else ""
        print(f"{error['code']}   {error['field']}{value}\n{error['remedy']}", file=sys.stderr)
    return 2
