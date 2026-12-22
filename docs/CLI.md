# Command-line reference

[Installation](INSTALL.md) · [Fields](CONFIG.md) · [Packaged reference](../src/opensentia/docs/INDEX.md)

Run `opensentia` or `opensentia run --help`. Add `--json` before or after a subcommand for one structured result with `cli_schema`. Success writes to stdout and exits 0. Argument and controlled runtime failures exit 2 with `code`, `field`, `witness`, `remedy` and `retriable` on stderr. Third-party diagnostics remain visible. Help is always text.

## `docs`

`opensentia docs` prints the path to the installed Markdown index. `opensentia docs --path` prints its directory. With `--json` the selected path is in `path`. These commands do not open a browser, load providers or probe devices.

[Command parameters](../src/opensentia/docs/cli.md) · [Local examples](../src/opensentia/docs/INDEX.md#examples)

## `doctor`

`opensentia doctor` reports interpreter, platform, framework, dependencies, physics backends and render adapters. `opensentia doctor --probe --json` also checks CUDA, 16-byte sharing and Mitsuba contexts. Review `installed`, `render.backends`, `checks` and `recommendation`. Unavailable optional checks need not prevent CPU experiments.

## `demo`

```bash
opensentia demo --list
opensentia demo flight
opensentia demo same-now --out pair
opensentia verify pair
```

CPU is the default. `flight` advances 35 world intervals. `same-now` runs 25 per branch and reports `comparison` with fixed duration, observer and signal, without plugins. Omit `--out` for a fresh directory such as `runs/flight-001`.

## `init`

`opensentia init flight` creates `flight.yaml`. `opensentia init same-now --out branches` writes `a.json` and `b.json` to a new directory. Existing paths are preserved. Validate edited recipes separately.

## `validate`

`opensentia validate flight.yaml --device cpu --json` returns `world`, `checks` and observer `plans`. It may open devices without advancing. Try `opensentia validate flight.yaml --stream missing` to catch an unknown preview stream. See [recipe errors](CONFIG.md).

`opensentia validate flight.yaml --device cpu --capacity 2 --read-interval 100ms` warns about capacity. Compilation alone cannot establish performance. For GPU batches validate a single-observer MuJoCo recipe with `--target batch --count 8 --output device`. Output choices are `auto`, `numpy`, `device` and `dlpack`. CLI preflight defaults to `session` with NumPy or device output for batches.

## `run`

```bash
opensentia run flight.yaml --device cpu --duration 100ms --out capture --json
```

`path` is a new directory. `recording` contains deliveries, `host` privileged data and `preview` the last delivered pair when available. Check `plan_digest`, `execution`, `samples`, `pending_samples`, `dropped_batches` and `tick`. Reuse raises `OUTPUT_EXISTS`.

| Option | Meaning |
| --- | --- |
| `--duration 100ms`, `--frames 6`, `--steps 120`, `--ticks 4800` | Choose one. Equivalent at 1200 Hz physics and 60 Hz world. Zero is sampled separately. Default 35 intervals |
| `--device cpu` | Choose `auto` (default), `cpu` or `gpu`. Full GPU needs compatible MuJoCo and batch dependencies |
| `--physics-device cpu --render-device gpu --sensor-device gpu` | Per-stage override. Incompatible with explicit global CPU or GPU. Optics follow rendering |
| `--observer NAME`, `--stream NAME` | Record one observer. Preview selection leaves authorized channels intact |
| `--manifest PATH`, `--plugin ID` | Explicitly trust a plugin. Repeat IDs as needed |
| `--throughput` | Allow unordered GPU reductions. Omit for strict comparisons |
| `--inspect`, `--snapshot` | Save host-only diagnostics or recovery state to `host/` |

CLI records NumPy output and reads each world interval, advancing at most 128 physics steps at once and reading any remainder. Python callers can poll differently. Distinguish exposure, arrival and read time.

## `inspect`

Inspect scenes with `opensentia inspect flight.yaml`, stream layouts, rates, delays and counts with `opensentia inspect capture --json`, or both branches with `opensentia inspect pair`. From source try `opensentia inspect examples/assets/bridge.obj --source "Original example"`. Mesh options include `--scale`, `--up`, `--origin`, `--filter-override` and `--license-name`.

## `verify`

`opensentia verify capture` or `opensentia verify capture/signals.osr` checks every stream. Results include `integrity`, `samples`, `batches` and `read_events`. `opensentia verify pair` recomputes per-eye differences. Integrity cannot prove physical accuracy or learning.

## `replay`

`opensentia replay capture --time 50ms --out pair.png` exports a delivery. `--time 50ms` equals `--end-tick 2400`. Alternatively use `--index 0` for the first delivered image (default). Select `--stream` and review `eyes`, `timing`, `read_tick`, `source`, `key` and `path`. Time must match exposure end exactly.

## `schema`

`opensentia schema scene --json` returns `fields`, `observer`, `render`, `constraints` and `example`. Check interactions with `validate`.

## `plugins`

From `examples/` in a checkout run these commands.

```bash
python -m opensentia plugins list --manifest plugins.json
python -m opensentia plugins info example.gray --manifest plugins.json
python -m opensentia plugins check example.gray --manifest plugins.json
```

`list` and `info` read metadata and return `api` with `plugins` or `plugin`. `check` loads selected trusted code. `opensentia plugins info` requires an ID. See [plugins](PLUGINS.md).

## `connectors`

`opensentia connectors list` returns `api` and `connectors`, possibly empty. `opensentia connectors run ID ...` invokes a trusted provider. The [host binds connections](CONNECTORS.md).

[Automation](../tools/agent_example.py) · [Parser](../src/opensentia/cli.py)
