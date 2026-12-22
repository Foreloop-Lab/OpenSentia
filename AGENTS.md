# Working on OpenSentia

## Project scope

OpenSentia simulates physical worlds and delivers observations to research code. Keep models, training, rewards, study design, scoring and presentation outside the framework. For operating an installed environment, see [the operator instructions](src/opensentia/AGENT.md).

## Repository layout

- `src/opensentia/` contains the Python API and CLI. Follow a scene from `scene.py` through `compilation.py` to `sensing/session.py` or `batch.py`.
- `worlds/`, `geometry/` and `rendering/` inside the package implement physics, assets and image formation. `sensing/` schedules and delivers signals. `plugins/` extends perception. `connectors/` forwards authorized data.
- `native/` contains the Rust extension. Check related Python and WGSL layouts when changing buffers or device ownership.
- `tests/` holds regressions and scientific references. `tools/` holds local checks, generators and packaging scripts. `examples/` contains runnable examples.

## Development setup

Use an isolated environment at the repository root with Python 3.11+, Rust, Cargo and a system linker. For editable development with CPU checks, run the following command.

```bash
python -m pip install -e ".[dev]"
```

Add the `physics` extra for MuJoCo tests. After changes to Rust or embedded shaders, run `maturin develop --release --locked` and restart Python.

## Engineering conventions

Write code, identifiers, docstrings, diagnostics, tests and machine contracts in English. Preserve the base CPU path without mandatory optional dependencies. Reject unsupported explicit requests. Report the effective device when selecting automatically. Keep device buffers resident across batched work and respect outstanding consumer leases.

## Scientific invariants

- Use the 48 kHz integer clock. Preserve exposure start, exposure end, processing completion and arrival separately from application read time.
- Deliver only authorized, arrived samples through each `Port`. Keep host state, diagnostic views and pending rows out of agent inputs.
- Preserve view order, calibration, branch-local cursors, random streams, pending deliveries and plugin history across recovery.
- Keep shared Session and Batch semantics aligned. State whether comparisons require identical bytes, numeric tolerances or statistical evidence.

## Testing

Run the smallest relevant regression and the CPU group. Use `--group science` for independent references and `--group contracts` for layer, version and preflight checks. Update layer tests when moving modules.

```bash
python tools/check.py --group cpu
ruff check src tests tools examples
ruff format --check src tests tools examples
python -m mypy
cargo fmt --check
```

For package checks, install the exact wheel in a separate environment, clear `PYTHONPATH` and run the following from the source root. Use a fresh output path.

```bash
python tools/check.py --installed --group cpu
python tools/tutorials.py --out runs/lesson-check
```

On suitable hardware with the required extras, use `python tools/check.py --installed --group gpu` for device and batch coverage. Run `python tools/check.py --installed --group transport` separately with the `raytracing` extra. See [verification](docs/VALIDATION.md). Report skipped checks and untested devices.

## Documentation

Keep the root README files linked with identical code blocks. Other repository documents are English only. Maintain reader guides in the separate website workspace and sync English snapshots to `docs/`. Run `python tools/reference.py --write` to refresh API signatures, recipe fields and the package description after relevant changes. Verify with `python tools/reference.py` and `python tools/check_docs.py`.

## Security and release boundaries

Use synthetic examples and fresh output directories. Exclude credentials, private data, local environments and generated runs from commits. Load only trusted extensions in-process. Follow [private reporting](SECURITY.md) for vulnerabilities.

Follow the [release checklist](docs/RELEASE.md) for candidate builds. Review Cargo dependencies, license notices and the wheel inventories together. Version changes, uploads and publication require explicit maintainer authorization.
