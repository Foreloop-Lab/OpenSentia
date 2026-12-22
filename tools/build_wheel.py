"""Build the local mixed wheel without embedding the developer's checkout path."""

import argparse
import base64
import csv
import hashlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def package(source, destination):
    """Normalize the local Cargo package reference and refresh wheel hashes."""
    path_ref = ("path+" + ROOT.as_uri() + "#").encode()
    paths = {
        str(ROOT).lower().encode(),
        ROOT.as_posix().lower().encode(),
        ROOT.as_uri().lower().encode(),
    }
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    with ZipFile(source) as raw, ZipFile(destination, "x") as wheel:
        manifest = next(x for x in raw.infolist() if x.filename.endswith(".dist-info/RECORD"))
        for item in raw.infolist():
            name = item.filename
            if item == manifest:
                continue
            data = raw.read(item)
            if ".dist-info/sboms/" in name and name.endswith(".cyclonedx.json"):
                data = data.replace(path_ref, b"pkg:cargo/").replace(b"?download_url=file://.", b"")
            lower = data.lower()
            if any(path in lower for path in paths):
                raise ValueError(f"Local checkout reference in {name}")
            wheel.writestr(item, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            writer.writerow([name, "sha256=" + digest, len(data)])
        writer.writerow([manifest.filename, "", ""])
        wheel.writestr(manifest, record.getvalue().encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument(
        "--linux", action="store_true", help="Use Zig and the GNU x86-64 target for manylinux 2.28."
    )
    args = parser.parse_args()
    work = ROOT / ".local"
    work.mkdir(exist_ok=True)
    env = os.environ.copy()
    cargo = env.setdefault("CARGO_HOME", str(work / "cargo"))
    flags = env.get("CARGO_ENCODED_RUSTFLAGS", "")
    if not flags and (value := env.get("RUSTFLAGS")):
        flags = "\x1f".join(value.split())
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
        filter(None, [flags, f"--remap-path-prefix={ROOT}=.", f"--remap-path-prefix={cargo}=cargo"])
    )
    env.setdefault("CARGO_TARGET_DIR", str(work / "rust-build"))
    with tempfile.TemporaryDirectory(dir=work) as stage:
        subprocess.run(
            [
                "maturin",
                "build",
                "--release",
                "--locked",
                *(
                    [
                        "--zig",
                        "--target",
                        "x86_64-unknown-linux-gnu",
                        "--compatibility",
                        "manylinux_2_28",
                    ]
                    if args.linux
                    else []
                ),
                "--interpreter",
                sys.executable,
                "--out",
                stage,
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        (source,) = Path(stage).glob("*.whl")
        clean = Path(stage) / "normalized.whl"
        package(source, clean)
        out = args.out / source.name
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as dest:
            dest.write(clean.read_bytes())
        print(out)


if __name__ == "__main__":
    main()
