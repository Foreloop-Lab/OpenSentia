# Developer guide

[Project](../README.md) · [Scope](PROJECT.md) · [Verification](VALIDATION.md) · [Contribution terms](../CONTRIBUTING.md)

## Prepare a change

1. Name the scientific question, invariants and a small original example with expected and observed behavior.
2. Isolate changes from active data collection. Write fresh evidence to a new directory.
3. Keep worlds, actions, sensors, execution and recovery in the framework. Keep learning, study evaluation and external connections outside. Consider a [plugin](PLUGINS.md) first.
4. Write code, API docs, tests, diagnostics, machine data and agent instructions in English. Maintain reader guides on the website. Only the root README has a Simplified Chinese edition in this repository. Specify units, shapes, permissions and failure modes.
5. Submit a focused change with evidence and migration notes. Distinguish exact, numeric and statistical criteria. Document devices and limits. Exclude caches, private data, local paths and unverified sources.

## Trace one exposure

Start from a missing arrival. Record the camera, observer, exposure end, processing, arrival and read tick. Reproduce the empty read and check whether another consumer read first.

| Stage | Source | Inspect |
| --- | --- | --- |
| Mount and export | [Observer](../src/opensentia/sensing/rig.py) and [compilation](../src/opensentia/compilation.py) | Sources, exports, clocks and view order in `physical` and `streams` |
| Exposure | [Session](../src/opensentia/sensing/session.py) and [camera](../src/opensentia/sensing/vision.py) | Phase, physics tick and exposure window. Rerenders never deliver |
| Latency | [Plugins](../src/opensentia/plugins/runtime.py) and [queue](../src/opensentia/sensing/streams.py) | Processing, arrival, pending and unread blocks, then `Port.read` |
| Receipts | [Recording](../src/opensentia/recording.py) | `ReadReceipt` and first read. Cursors are branch-local |
| Batch | [Batch](../src/opensentia/batch.py) and [devices](../src/opensentia/devices.py) | World, generation, clock and leases. Avoid per-row GPU readback |

Run [the arrival boundary test](../tests/test_environment.py) from the repository root after the [local setup](#local-checks). It is part of the CPU group.

```bash
python -m unittest discover -s tests -p test_environment.py -k test_port_arrival_boundary -v
```

The test uses 40 ticks per physics step. A delay of `80ticks` makes the first sample readable after two steps. To try `120ticks` locally, change the first advance to two steps, keep the empty read, then advance one more step. Expect `read_tick` of 120 and timing `[0, 0, 0, 120]`. An immediate default read is empty. A retained cursor can replay the sample in buffer mode.

## Local checks

Use CPython 3.11+, Rust, Cargo, a linker and an isolated environment at the root with trusted dependency sources.

```bash
python -m pip install -e ".[dev]"
python tools/check.py --group cpu
ruff check src tests tools examples
ruff format --check src tests tools examples
python -m mypy
cargo fmt --check
```

After native, embedded shader or shared layout changes run `maturin develop --release --locked` and restart Python. Check packaged shaders too. For devices use `python tools/check.py --group gpu`. See [transport checks](VALIDATION.md) and [candidate builds](RELEASE.md). Install the wheel separately.

Review `git diff --check` and `git diff --cached`. For a small change use `git add -- tests/test_environment.py` and `git commit -m "Check delivery at the sensor arrival boundary"`. Keep unrelated work separate.

## Maintaining docs

Edit reader guides in the website workspace. The repository keeps English snapshots for offline use and runnable examples. Keep the two root README files in sync. Run `python tools/reference.py` with the base dependencies to check API signatures, recipe fields and the package description. The [technical reference](../src/opensentia/docs/INDEX.md) lives inside the package. Each top-level Python export has one topic heading. Use `python tools/reference.py --write` to refresh the installed index, signatures, extension API, CLI options and fields. The package description comes from the English README. Keep method notes between the heading and `<!-- signature -->`.

With the `dev` extra installed, run the following check at the repository root.

```bash
python tools/check_docs.py
```

The check covers local paths, filename case, anchors, Python syntax and matching links and code blocks in the two root README files. Classify Python blocks with comments such as `<!-- run: True -->` for an exact output line. Use `repo` for checkout, `hardware` for devices, `requires` for prerequisites or `illustration` for fragments.

With just the wheel and base dependencies, clear `PYTHONPATH` and run `python tools/tutorials.py --out runs/tutorial-check` for runnable snippets, recipe failure and repair, recording and stereo comparison. This measures automated execution only. See [validation](VALIDATION.md).

## Feedback

Include version and build digest, OS, Python, extras, GPU and driver, redacted recipe, commands, seeds, clocks, devices and repetitions. Give expected and actual results, first divergence, streams, eye order and redacted `code`, `field` and `witness`. Explain consequences for delivery, recovery, causality and conclusions. For performance include sizes, sample count, warmup, synchronization and consumer.

See [conduct](../CODE_OF_CONDUCT.md), [security](../SECURITY.md) and [scientific corrections](../GOVERNANCE.md).
