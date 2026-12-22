"""Verify native dependency coverage or regenerate notices from a populated Cargo cache."""

import argparse
import json
import os
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "THIRD_PARTY_NOTICES.txt"
TARGETS = {"W": "x86_64-pc-windows-msvc", "L": "x86_64-unknown-linux-gnu"}
INTRO = """OpenSentia native dependencies

This inventory covers the locked Cargo graph, including build dependencies.
W and L mark normal and build dependencies for Windows x64 MSVC and Linux
x86_64 GNU, including procedural macros. A dash marks other locked entries.
A wheel's CycloneDX inventory may include additional targets. Neither list
asserts symbol-level linkage.
Source distributions are available at https://crates.io/crates/<name>/<version>.
Cargo.lock identifies each registry archive by SHA-256.

For dependencies offering Apache-2.0 as an alternative, we use that option.
See LICENSE for the complete Apache License, Version 2.0. Additional terms
and notices for the target trees follow the inventory. hexf-parse uses CC0
(https://creativecommons.org/publicdomain/zero/1.0/legalcode).
The Rust standard library is provided by its contributors under Apache-2.0
or MIT. See https://doc.rust-lang.org/std/ and the toolchain's
share/doc/rust/COPYRIGHT-library.html for component acknowledgments.
Separately installed Python packages, drivers and system libraries are
not redistributed in this wheel and retain their respective terms.

Targets | Name | Version | Upstream license expression
"""


def locked():
    deps = tomllib.loads((ROOT / "Cargo.lock").read_text("utf8"))["package"]
    return {(p["name"], p["version"]): p["checksum"] for p in deps if "source" in p}


def cargo(*args):
    return subprocess.check_output(["cargo", *args, "--frozen"], cwd=ROOT, encoding="utf8")


def resolved_packages(metadata):
    """Follow active normal and build edges, including host-side procedural macros."""
    resolve = metadata["resolve"]
    nodes = {node["id"]: node for node in resolve["nodes"]}
    packages = {p["id"]: p for p in metadata["packages"]}
    pending = [resolve["root"]]
    visited = set()
    result = set()
    while pending:
        identifier = pending.pop()
        if identifier in visited:
            continue
        visited.add(identifier)
        package = packages[identifier]
        if package["source"] is not None:
            result.add((package["name"], package["version"]))
        for dep in nodes[identifier]["deps"]:
            if any(kind["kind"] in (None, "build") for kind in dep["dep_kinds"]):
                pending.append(dep["pkg"])
    return result


def target_packages(target):
    data = cargo("metadata", "--format-version", "1", "--filter-platform", target)
    return resolved_packages(json.loads(data))


def audit_tree(target):
    """Read Cargo's tree independently of the metadata traversal used for generation."""
    data = cargo(
        "tree", "--prefix", "none", "-e", "normal,build", "--target", target, "--format", "{p}"
    )
    packages = set()
    for line in data.splitlines()[1:]:
        # Cargo may append annotations such as "(proc-macro)" and "(*)".
        name, version, *_ = line.split()
        if not version.startswith("v"):
            raise ValueError(f"Unexpected Cargo tree entry: {line}")
        packages.add((name, version[1:]))
    if not packages:
        raise ValueError(f"Empty dependency tree for {target}")
    return packages


def inventory(text):
    rows = {}
    if not text.startswith(INTRO):
        raise ValueError("Review the native inventory header.")
    for line in text.removeprefix(INTRO).splitlines():
        if not line:
            break
        targets, name, version, license_id = line.split(" | ")
        if targets not in {"W", "L", "WL", "-"} or (name, version) in rows:
            raise ValueError(f"Invalid target flags or duplicate native entry: {line}")
        rows[name, version] = (targets, license_id)
    if rows.keys() != locked().keys():
        raise ValueError("Review license changes and refresh the native inventory.")
    return rows


def verify(*, write=False):
    """Check the target flags independently before accepting or saving any notices."""
    generated = generate()
    text = generated if write else FILE.read_text("utf8")
    rows = inventory(text)
    required = {}
    for key, target in TARGETS.items():
        required[key] = audit_tree(target)
        marked = {pkg for pkg, (flags, _) in rows.items() if key in flags}
        if required[key] != marked:
            missing = sorted(required[key] - marked)
            extra = sorted(marked - required[key])
            raise ValueError(f"Wrong flags for {target}: missing {missing}, extra {extra}")
    if text != generated:
        raise ValueError(
            "Native notices differ from locked sources. Review tools/notices.py --write."
        )
    if write:
        FILE.write_text(generated, encoding="utf8", newline="\n")
    return rows, required


def generate():
    registry = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry/src"
    trees = {key: target_packages(target) for key, target in TARGETS.items()}
    rows = [INTRO.rstrip()]
    notes = []
    for name, version in sorted(locked()):
        key = name, version
        mark = "".join(k for k, deps in trees.items() if key in deps) or "-"
        (folder,) = registry.glob(f"*/{name}-{version}")
        license_id = tomllib.loads((folder / "Cargo.toml").read_text("utf8"))["package"][
            "license"
        ].replace("/", " OR ")
        rows.append(f"{mark} | {name} | {version} | {license_id}")
        if mark == "-":
            continue
        texts = sorted(p for p in folder.iterdir() if p.name.upper().startswith("NOTICE"))
        if license_id in {"MIT", "ISC", "Zlib", "Apache-2.0 WITH LLVM-exception"}:
            texts.append(next(folder.glob("LICENSE*")))
        elif license_id == "(MIT OR Apache-2.0) AND Unicode-3.0":
            texts.append(folder / "LICENSE-UNICODE")
        elif license_id != "CC0-1.0" and (
            "Apache-2.0" not in license_id.split(" OR ") or " AND " in license_id
        ):
            raise ValueError(f"Review {folder.name}: {license_id}")
        for path in texts:
            notes.append(
                f"--- {name} {version} / {path.name} ---\n\n{path.read_text('utf8').strip()}"
            )
    return "\n".join(rows) + "\n\n" + "\n\n".join(notes) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate for manual review after cargo fetch --locked.",
    )
    args = parser.parse_args()
    rows, required = verify(write=args.write)
    counts = ", ".join(f"{key} {len(deps)}" for key, deps in required.items())
    print(f"Verified {len(rows)} locked native dependencies ({counts}).")
