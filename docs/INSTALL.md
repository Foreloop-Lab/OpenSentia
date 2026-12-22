# Installation

Use a fresh 64-bit CPython 3.12 environment. The package requires Python 3.11 or later. Choose **one** installation method. See [platforms](PLATFORMS.md) for tested limits.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## From PyPI

Install or upgrade the [published package](https://pypi.org/project/opensentia/) in the active environment.

```bash
python -m pip install --upgrade opensentia
```

For an exact experiment, pin the version with `python -m pip install opensentia==0.0.1a2`.

## From source

Start at the root of a source checkout. Install stable Rust with Cargo and the platform linker (MSVC C++ build tools and Windows SDK on Windows, a C compiler and development headers on Linux). pip obtains maturin and Python dependencies. Cargo needs the locked crates. Build tools need access to those sources or a prepared cache.

```bash
python -m pip install .
```

For optional contacts run `python -m pip install ".[physics]"` instead. See [development setup](CONTRIBUTING.md) for editable installs.

## From a wheel

If you received a wheel and [verified the checksum](CANDIDATE.md), go to its directory. Choose the matching line. A wheel installation needs no Rust or GPU. pip downloads NumPy, Pillow and PyYAML from your configured index. The files are separate build artifacts.

Windows x64

```powershell
python -m pip install --only-binary=:all: ./opensentia-0.0.1a2-cp311-abi3-win_amd64.whl
```

Linux x86_64 (glibc 2.28+)

```bash
python -m pip install --only-binary=:all: ./opensentia-0.0.1a2-cp311-abi3-manylinux_2_28_x86_64.whl
```

## Verify the installation

Run in a new writable directory. Expect six delivered pairs after 100 ms and a passing integrity check.

```bash
python -m pip check
opensentia doctor
opensentia demo flight --device cpu --duration 100ms --out first
opensentia verify first
```

Read the [tutorials](TUTORIALS.md) or run the [paired experiment](EXAMPLES.md). If you have another alpha build with the same version, install in a fresh environment.
