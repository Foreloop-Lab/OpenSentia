"""Check a local pair of release candidates against the tracked tree. Never publish."""

import argparse
import base64
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
import tomllib
from email.parser import BytesParser
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from zipfile import ZipFile

import notices
import yaml

ROOT = Path(__file__).resolve().parents[1]
LICENSES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt")
TARGETS = {"win_amd64": "_gpu.pyd", "manylinux_2_28_x86_64": "_gpu.abi3.so"}


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def inventory(path, files, release, tag, module, reviewed, required):
    prefix = f"opensentia-{release}.dist-info/"
    record = prefix + "RECORD"
    bom = prefix + "sboms/opensentia-gpu.cyclonedx.json"
    native = "opensentia/" + module
    expected = {
        *files,
        *(prefix + "licenses/" + name for name in LICENSES),
        native,
        record,
        bom,
        prefix + "entry_points.txt",
        prefix + "WHEEL",
        prefix + "METADATA",
    }
    with ZipFile(path) as wheel:
        names = wheel.namelist()
        check(
            len({n.casefold() for n in names}) == len(names),
            "Duplicate or conflicting package path",
        )
        check(set(names) == expected, f"Unexpected package contents {set(names) ^ expected}")
        tags = wheel.read(prefix + "WHEEL").decode()
        check(f"Tag: cp311-abi3-{tag}" in tags, "Unexpected platform or ABI")
        check(
            "opensentia=opensentia.cli:main"
            in wheel.read(prefix + "entry_points.txt").decode().replace(" ", ""),
            "Missing CLI",
        )
        meta = BytesParser().parsebytes(wheel.read(prefix + "METADATA"))
        check(meta["Version"] == release and meta["Name"] == "opensentia", "Wrong package identity")
        check(meta["License-Expression"] == "Apache-2.0", "Unexpected license")
        check(
            meta["Author-email"] == "Mingyu Huang <bernard3378@gmail.com>", "Check release author"
        )
        check(set(meta.get_all("License-File", [])) == set(LICENSES), "Check license metadata")
        for name in LICENSES:
            check(
                wheel.read(prefix + "licenses/" + name) == (ROOT / name).read_bytes(),
                f"Stale {name}",
            )
        description = meta.get_payload(decode=True).decode("utf8").replace("\r\n", "\n").strip()
        expected_page = (ROOT / "docs/package/README.md").read_text(encoding="utf8").strip()
        check(
            meta.get("Description-Content-Type", "").startswith("text/markdown"),
            "Expected Markdown",
        )
        check(description == expected_page, "Outdated distribution description")
        check(not re.search(r"<img|\]\((?!https://)", description), "Local package reference")
        rows = list(csv.reader(wheel.read(record).decode().splitlines()))
        check(len(rows) == len(names) and {r[0] for r in rows} == expected, "Incomplete RECORD")
        for name, sha, size in rows:
            data = wheel.read(name)
            if name == record:
                check(not sha and not size, "Invalid RECORD self-entry")
                continue
            expected_hash = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            )
            check(
                sha == "sha256=" + expected_hash and int(size) == len(data),
                f"Digest mismatch in {name}",
            )
            if name in files:
                check(digest(data) == files[name], f"Source mismatch in {name}")
            normalized = data.lower().replace(b"\\", b"/").replace(b"\0", b"")
            for marker in (
                ROOT.as_posix().lower().encode(),
                b":/users/",
                b"/mnt/",
                b"/home/",
                b"file:///",
                "-----begin private key-----".encode(),
                b"authorization: bearer ",
            ):
                check(marker not in normalized, f"Local path or sensitive marker in {name}")
        binary = wheel.read(native)
        check(binary.startswith(b"MZ" if tag == "win_amd64" else b"\x7fELF"), "Wrong native binary")
        components = json.loads(wheel.read(bom))["components"]
        hashes = notices.locked()
        seen = set()
        for c in components:
            key = c["name"], c["version"]
            check(key in reviewed and key not in seen, f"Review dependency: {key}")
            seen.add(key)
            check(c.get("licenses") == [{"expression": reviewed[key][1]}], f"License drift: {key}")
            check(
                {"alg": "SHA-256", "content": hashes[key]} in c["hashes"],
                f"Cargo digest mismatch: {key}",
            )
        check(required <= seen, f"Missing target dependencies: {required - seen}")
        return dict(
            file=path.name,
            sha256=digest(path.read_bytes()),
            size_bytes=path.stat().st_size,
            tag=tag,
            entries=len(names),
            native_sha256=digest(binary),
            requires=meta.get_all("Requires-Dist"),
            extras=meta.get_all("Provides-Extra"),
            cargo_sbom_sha256=digest(wheel.read(bom)),
            cargo_components=len(components),
            cargo_target_dependencies=len(required),
            missing_license_metadata=[c["name"] for c in components if not c.get("licenses")],
        )


def metadata(key):
    try:
        dist = distribution(key)
    except PackageNotFoundError:
        return None
    return dict(
        version=dist.version,
        license_expression=dist.metadata.get("License-Expression"),
        notices=dist.metadata.get_all("License-File") or [],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory containing exactly the two candidate wheels."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(
        not run(
            "git",
            "status",
            "--porcelain",
            "--",
            "src",
            "native",
            "pyproject.toml",
            "Cargo.toml",
            "Cargo.lock",
            "CITATION.cff",
            *LICENSES,
            "README.md",
            "docs/package/README.md",
        ),
        "Commit build inputs first.",
    )
    commit = run("git", "rev-parse", "HEAD")
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf8"))["package"]["version"]
    sys.path.insert(0, str(ROOT / "src"))
    from opensentia.version import RELEASE

    check(RELEASE.cargo == cargo, "Inconsistent versions")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf8"))
    author = {"given-names": "Mingyu", "family-names": "Huang", "email": "bernard3378@gmail.com"}
    check(
        citation["authors"] == [author] and citation["title"] == "OpenSentia",
        "Review citation identity",
    )
    check(
        citation["license"] == "Apache-2.0" and citation["version"] == RELEASE.product,
        "Stale citation",
    )
    check(
        digest((ROOT / "LICENSE").read_bytes())
        == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
        "Check the full standard Apache-2.0 license",
    )
    release = RELEASE.python
    paths = run("git", "ls-files", "src/opensentia").splitlines()
    files = {key.removeprefix("src/"): digest((ROOT / key).read_bytes()) for key in paths}
    check(
        {
            "opensentia/py.typed",
            "opensentia/demos/flight.yaml",
            "opensentia/demos/same_now.py",
            "opensentia/AGENT.md",
            "opensentia/docs/INDEX.md",
            "opensentia/docs/cli.md",
            "opensentia/docs/config.md",
            "opensentia/examples/stereo.py",
            "opensentia/examples/fork.py",
        }
        <= files.keys(),
        "Missing packaged tutorial or types",
    )
    wheels = list(args.directory.glob("*.whl"))
    check(len(wheels) == len(TARGETS), "Check exactly two platform candidates.")
    reviewed, required = notices.verify()
    checked = []
    for tag, module in TARGETS.items():
        path = args.directory / f"opensentia-{release}-cp311-abi3-{tag}.whl"
        target = "W" if tag == "win_amd64" else "L"
        checked.append(inventory(path, files, release, tag, module, reviewed, required[target]))
    check(checked[0]["requires"] == checked[1]["requires"], "Dependency drift between targets")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    deps = project["dependencies"] + sum(project["optional-dependencies"].values(), [])
    names = sorted({re.split("[<>=]", name)[0] for name in deps})
    assets = run("git", "ls-files", "docs/assets", "examples/assets").splitlines()
    report = dict(
        commit=commit,
        version=RELEASE.product,
        description_sha256=digest(
            (ROOT / "docs/package/README.md").read_text(encoding="utf8").encode()
        ),
        python=platform.python_version(),
        platform=platform.platform(),
        rustc=run("rustc", "--version"),
        cargo=run("cargo", "--version"),
        licenses={name: digest((ROOT / name).read_bytes()) for name in LICENSES},
        cargo_lock_sha256=digest((ROOT / "Cargo.lock").read_bytes()),
        build_environment={key: metadata(key) for key in names},
        wheels=checked,
        sources=files,
        repository_assets={k: digest((ROOT / k).read_bytes()) for k in assets},
        scope="Wheel contents, license inventory, locked dependencies and known path markers. Runtime validation is separate.",
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, ensure_ascii=True)
        f.write("\n")
    with args.out.with_name("SHA256SUMS").open("x", encoding="ascii", newline="\n") as f:
        for item in checked:
            f.write(f"{item['sha256']}  {item['file']}\n")
    for item in checked:
        print(item["file"], item["sha256"], item["cargo_components"])


if __name__ == "__main__":
    main()
