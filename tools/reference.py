"""Keep public signatures, recipe fields and command coverage tied to this checkout."""

import argparse
import hashlib
import inspect
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Unpack, get_args, get_origin

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PACKAGE = ROOT / "src" / "opensentia"
LOCAL = PACKAGE / "docs"
TOPICS = "worlds physics assets rendering observers sensors timing execution data recording inspection extensions".split()
sys.path.insert(0, str(ROOT / "src"))

import opensentia as api  # noqa: E402
from opensentia import connectors, inspection, plugins  # noqa: E402
from opensentia.cli import _parser  # noqa: E402
from opensentia.compilation import Plan  # noqa: E402
from opensentia.core.signals import Calibration, Source  # noqa: E402
from opensentia.observations import Exposure  # noqa: E402
from opensentia.plugins.api import Plugin  # noqa: E402
from opensentia.sensing.checkpoints import CameraHandle  # noqa: E402
from opensentia.version import RELEASE  # noqa: E402

HANDLES = {
    "Plan": (Plan, "Session.plan() or Batch.plan()"),
    "CameraHandle": (CameraHandle, "Session.camera()"),
    "Exposure": (Exposure, "inspect_exposure()"),
    "Calibration": (Calibration, "Session.calibration or Recording.calibration"),
    "Source": (Source, "Calibration.source"),
}

# These are returned objects or handles, not constructors for the user.
RETURNED = {
    "Observation",
    "Sample",
    "Port",
    "Cursor",
    "Stream",
    "RGBFrame",
    "MeshAsset",
    "DeviceArray",
    "connectors.Packet",
    "connectors.Context",
    "plugins.Context",
}
CONSTANTS = {
    "plugins.API_VERSION": "Supported perception plugin API version.",
    "plugins.FLOW_VERSION": "Serialized perception graph version.",
    "connectors.API_VERSION": "Supported connector plugin API version.",
}


def members(cls):
    """Public class members, including extension hooks and the shared runtime lifetime."""
    if not inspect.isclass(cls):
        return {}
    names = set(vars(cls))
    if issubclass(cls, Plugin):
        for base in cls.__mro__[1:]:
            names.update(vars(base))
    if cls in (api.Session, api.Batch):
        names.update(("close", "execution"))
    if cls is api.Stream:
        names.add("nbytes")
    result = {}
    for name in sorted(names):
        if name.startswith("_") and name not in {"__dlpack__", "__dlpack_device__"}:
            continue
        raw = inspect.getattr_static(cls, name)
        if isinstance(raw, property):
            result[name] = raw
        elif isinstance(raw, (staticmethod, classmethod)) or inspect.isfunction(raw):
            result[name] = getattr(cls, name)
    return result


def description(obj):
    note = inspect.getdoc(obj)
    if not note:
        raise ValueError(f"Missing interface documentation for {obj}")
    return note


def signature(name, value, *, method=False):
    sig = inspect.signature(value)
    params = list(sig.parameters.values())
    if method and params and params[0].name in {"self", "cls"}:
        params.pop(0)
    sig = sig.replace(parameters=params)

    def clean(text):
        return re.sub(r"opensentia\.(?:\w+\.)*", "", text)

    text = clean(name + str(sig))
    if "0x" in text:
        raise ValueError(f"Unstable default in {name}")
    if len(text) <= 76 or not params:
        return text
    lines = [name + "("]
    star = False
    for i, param in enumerate(params):
        if param.kind == param.KEYWORD_ONLY and not star:
            lines.append("    *,")
            star = True
        if param.kind == param.VAR_POSITIONAL:
            star = True
        lines.extend(
            textwrap.wrap(
                clean(str(param)) + ",",
                width=76,
                initial_indent="    ",
                subsequent_indent="        ",
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
        if param.kind == param.POSITIONAL_ONLY and (
            i + 1 == len(params) or params[i + 1].kind != param.POSITIONAL_ONLY
        ):
            lines.append("    /,")
    lines.append(clean(str(sig.replace(parameters=[])))[1:])
    if any(len(line) > 80 for line in lines):
        raise ValueError(f"Review long signature: {name}")
    return "\n".join(lines)


def reference(text):
    """Keep explanations with their public symbols and rebuild only derived material."""
    parts = re.split(r"^## (\w+)\n", text, flags=re.M)
    result = [parts[0].strip()]
    for name, section in zip(parts[1::2], parts[2::2], strict=True):
        item = getattr(api, name)
        origin = Path(inspect.getfile(item)).relative_to(PACKAGE).as_posix()
        description(item)
        content = re.split(r"^### `([\w.]+)`\n", section, flags=re.M)
        notes = {
            k: v.split("<!-- signature -->")[0].strip()
            for k, v in zip(content[1::2], content[2::2], strict=True)
        }
        result.extend(
            (f"## {name}", content[0].split("<!-- signature -->")[0].strip(), "<!-- signature -->")
        )
        if name not in RETURNED:
            result.append(f"```text\n{signature(name, item)}\n```")
        properties = []
        methods = []
        available = members(item)
        for key in dict.fromkeys([*vars(item), *available]):
            if key not in available:
                continue
            if isinstance(available[key], property):
                properties.append(f"- `{name}.{key}` — {description(available[key])}")
            else:
                methods.append(key)
        if properties:
            result.append("\n".join(properties))
        result.append(f"[`{origin}`](../{origin})")
        for key in methods:
            label = f"{name}.{key}"
            result.append(f"### `{label}`")
            note = notes.pop(label, "")
            if note:
                result.append(note)
            result.append("<!-- signature -->")
            summary = description(available[key])
            if not note:
                result.append(summary)
            result.append(f"```text\n{signature(label, getattr(item, key), method=True)}\n```")
            for param in inspect.signature(available[key]).parameters.values():
                if get_origin(param.annotation) is Unpack:
                    options = get_args(param.annotation)[0]
                    keys = ", ".join(f"`{k}`" for k in options.__annotations__)
                    result.append(f"Named options include {keys}.")
        if notes:
            raise ValueError(f"Review removed public methods: {sorted(notes)}")
    return "\n\n".join(result) + "\n"


def package_page():
    """Derive a standalone Markdown description with no checkout-relative links."""
    text = (ROOT / "README.md").read_text(encoding="utf8")
    article = re.search(r"<!-- package:start -->(.*?)<!-- package:end -->", text, re.S)
    if article is None:
        raise ValueError("Mark the standalone package description in README.md.")
    text = re.sub(r"<!-- install:start -->.*?<!-- install:end -->", "", article[1], flags=re.S)
    text = re.sub(r"^\[!\[.*$", "", text, flags=re.M)
    text = re.sub(r"<!--.*?-->\n", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if re.search(r"<img|\]\((?!https://)", text):
        raise ValueError("Package descriptions must stand alone.")
    return "# OpenSentia\n\n" + text.strip() + "\n"


def fields_page(text):
    schema = api.scene_schema()
    obs = schema["observer"]
    tables = {k: schema[k] for k in ("world", "body", "actuator")}
    tables["asset.limits"] = schema["asset"]["limits"]
    tables.update({f"observer.{key}": obs[key] for key in ("frame", "joint", "drive")})
    base = obs["sensors"]["imu"]
    tables["sensor"] = base
    for kind, fields in obs["sensors"].items():
        changes = {k: v for k, v in fields.items() if base.get(k) != v}
        if changes:
            tables[f"sensor.{kind}"] = changes
    result = [text.split("<!-- fields -->")[0].rstrip(), "", "<!-- fields -->"]
    for label, choices in (
        ("Physics backends", schema["backends"]),
        ("Reference shapes", schema["reference_shapes"]),
        ("Procedural shapes", schema["shapes"]),
        ("Observer presets", obs["presets"]),
        ("Sensor kinds", obs["sensors"]),
        ("Rendering profiles", schema["render"]["profiles"]),
    ):
        result.append(f"- **{label}**  " + ", ".join(f"`{n}`" for n in choices))
    result.extend(["", "## Constraints", "", *(f"- {note}" for note in schema["constraints"])])

    for key, entries in tables.items():
        result.extend(
            [
                "",
                f"### `{key}`",
                "",
                "| `key` | `type` | `default` | `unit` |",
                "| --- | --- | --- | --- |",
            ]
        )
        for field, info in entries.items():
            default = "required" if info.get("required") else json.dumps(info["default"])
            kind = info["type"].replace("|", r"\|")
            result.append(f"| `{field}` | `{kind}` | `{default}` | {info.get('unit', '')} |")
    result.extend(
        ["", "### `render.defaults`", "", "```json", json.dumps(schema["render"], indent=2), "```"]
    )
    return "\n".join(result) + "\n"


def index_page(pages):
    lines = [
        "# OpenSentia technical reference",
        "",
        f"Bundled with `opensentia=={RELEASE.python}`. Imports below are relative to `opensentia`. "
        "Signatures omit `self`. The source links lead to files in this installation.",
        "",
        "[Commands](cli.md) · [Recipe fields](config.md) · "
        "[Plugin APIs and returned objects](interfaces.md) · [Package guide](../AGENT.md)",
        "",
        "| Topic | Python interfaces |",
        "| --- | --- |",
    ]
    for path, text in pages.items():
        title = text.splitlines()[0].removeprefix("# ")
        names = re.findall(r"^## (\w+)$", text, re.M)
        symbols = " · ".join(f"[`{n}`]({path.name}#{n.lower()})" for n in names)
        lines.append(f"| [{title}]({path.name}) | {symbols} |")
    lines.extend(
        [
            "",
            "## Examples",
            "",
            "Both scripts run on the CPU with the base package. Paths are relative to this file.",
            "",
            "- [Stereo and timing](../examples/stereo.py) reads a delayed pair and prints its clocks.",
            "- [Independent branches](../examples/fork.py) changes one eye command after a shared prefix.",
        ]
    )
    return "\n".join(lines) + "\n"


def cell(text):
    return " ".join(text.split()).replace("|", r"\|")


def extension_reference():
    """Document opt-in library APIs and returned objects without loading any providers."""
    lines = [
        "# Plugins, diagnostics and returned objects",
        "",
        "[Index](INDEX.md) · [Extension overview](extensions.md)",
        "",
        "Plugin names are relative to `opensentia`. Encoder and Transducer inherit the "
        "Processor hooks. Objects returned by the host are listed with their access paths.",
    ]
    groups = {
        "plugins": ("Perception plugins", {k: getattr(plugins, k) for k in plugins.__all__}),
        "connectors": (
            "Connector plugins",
            {k: getattr(connectors, k) for k in connectors.__all__},
        ),
        "inspection": (
            "Host diagnostics",
            dict(physics=inspection.physics, overlay=inspection.overlay),
        ),
        "": ("Returned objects", {k: cls for k, (cls, _) in HANDLES.items()}),
    }
    for prefix, (heading, items) in groups.items():
        lines.extend(["", f"## {heading}", "", "| Interface | Meaning |", "| --- | --- |"])
        for key, item in items.items():
            name = f"{prefix}.{key}" if prefix else key
            if name in CONSTANTS:
                lines.append(f"| `{name} = {item}` | {CONSTANTS[name]} |")
                continue
            if key in api.__all__ and item is getattr(api, key):
                lines.append(f"| `{name}` | Same as `opensentia.{key}`. |")
                continue
            note = description(item)
            if name in HANDLES:
                note += f" Available from `{HANDLES[name][1]}`."
            label = name if name in HANDLES or name in RETURNED else signature(name, item)
            lines.append(f"| `{cell(label)}` | {cell(note)} |")
            for member, value in members(item).items():
                if member not in vars(item) and member != "close":
                    continue
                label = f"{name}.{member}"
                if not isinstance(value, property):
                    label = signature(label, value, method=True)
                lines.append(f"| `{cell(label)}` | {cell(description(value))} |")
    return "\n".join(lines) + "\n"


def cli_reference(parser, commands):
    """Use the actual parsers, including positional arguments and exclusion groups."""
    lines = [
        "# Command-line reference",
        "",
        "[Index](INDEX.md) · [Recipe fields](config.md)",
        "",
        "`opensentia COMMAND --help` shows text help. `--json` before or after the command "
        "returns one object on stdout. Controlled failures use exit code 2 and stderr fields "
        "`code`, `field`, `witness`, `remedy` and `retriable`.",
        "",
        "Names without dashes are positional. Defaults below are parser defaults. "
        "Additional settings depend on the recipe, execution target and selected devices.",
    ]
    for name, cmd in [("Global options", parser), *commands.items()]:
        lines.extend(["", f"## {name}", "", cmd.description, ""])
        for group in cmd._mutually_exclusive_groups:
            options = ", ".join(f"`{a.option_strings[0]}`" for a in group._group_actions)
            lines.extend([f"Mutually exclusive options include {options}.", ""])
        lines.extend(["| Parameter | Form | Meaning |", "| --- | --- | --- |"])
        for opt in cmd._actions:
            if isinstance(opt, argparse._SubParsersAction) or (
                cmd != parser and opt.dest == "help"
            ):
                continue
            if not opt.help:
                raise ValueError(f"Missing CLI help for {name} {opt.dest}")
            label = ", ".join(opt.option_strings) or opt.dest
            form = ["flag" if opt.nargs == 0 else getattr(opt.type, "__name__", "str")]
            if opt.required:
                form.append("required")
            if isinstance(opt, argparse._AppendAction):
                form.append("repeatable")
            if opt.choices:
                form.append(" / ".join(map(str, opt.choices)))
            if opt.default is not None and opt.default != argparse.SUPPRESS and opt.nargs != 0:
                form.append(f"default `{opt.default}`")
            lines.append(f"| `{label}` | {cell(', '.join(form))} | {cell(opt.help)} |")
    return "\n".join(lines) + "\n"


def check_candidate(folder: Path):
    """Match the offline manifest, wheel hashes and packaged sources to the local build."""
    report = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if report["version"] != RELEASE.product or not re.fullmatch("[0-9a-f]{40}", report["commit"]):
        raise ValueError("Unexpected candidate identity.")
    for entry in report["dependencies"]:
        path = folder / "wheels" / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Dependency hash mismatch: {path.name}")
    if (
        hashlib.sha256((folder / "install.txt").read_bytes()).hexdigest()
        != report["install_sha256"]
    ):
        raise ValueError("Install file does not match its manifest.")
    folder = folder / "wheels"
    wheels = {row["file"]: row["sha256"] for row in report["wheels"]}
    if len(wheels) != 2 or set(wheels) != {p.name for p in folder.glob("opensentia-*.whl")}:
        raise ValueError("Expected exactly the audited platform pair.")
    for name, digest in wheels.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Review wheel identity: {name}")
    if report.get("description_sha256") != hashlib.sha256(package_page().encode()).hexdigest():
        raise ValueError("Regenerate the package description and rebuild both wheels.")
    for name, expected in report["sources"].items():
        if hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Candidate differs from source: {name}")
    print(f"Verified candidate {report['commit']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--candidate", type=Path, help="Check the local wheel directory and inventory."
    )
    args = parser.parse_args()
    if args.candidate:
        check_candidate(args.candidate)
    paths = [LOCAL / f"{topic}.md" for topic in TOPICS]
    pages = {path: path.read_text(encoding="utf8") for path in paths}
    names = [name for page in pages.values() for name in re.findall(r"^## (\w+)$", page, re.M)]
    if sorted(names) != sorted(api.__all__):
        parser.error(f"Each export needs one topic heading. Check {set(names) ^ set(api.__all__)}")
    outputs = {p: reference(page) for p, page in pages.items()}
    cli = _parser()
    commands = next(a.choices for a in cli._actions if isinstance(a, argparse._SubParsersAction))
    cli_guide = (DOCS / "CLI.md").read_text(encoding="utf8")
    if sorted(re.findall(r"^## `(\w+)`$", cli_guide, re.M)) != sorted(commands):
        parser.error("Review CLI headings against the current parser.")
    outputs[LOCAL / "INDEX.md"] = index_page(pages)
    outputs[LOCAL / "interfaces.md"] = extension_reference()
    outputs[LOCAL / "cli.md"] = cli_reference(cli, commands)
    config = LOCAL / "config.md"
    outputs[config] = fields_page(config.read_text(encoding="utf8"))
    outputs[DOCS / "package" / "README.md"] = package_page()
    for path, content in outputs.items():
        if not path.exists() or path.read_text(encoding="utf8") != content:
            if not args.write:
                parser.error(f"Refresh {path.relative_to(ROOT)} with --write.")
            path.parent.mkdir(exist_ok=True)
            path.write_text(content, encoding="utf8", newline="\n")
    print(
        f"{len(TOPICS)} topics, {len(names)} exports, {len(plugins.__all__)} plugin names, "
        f"{len(connectors.__all__)} connector names and {len(commands)} commands checked."
    )


if __name__ == "__main__":
    main()
