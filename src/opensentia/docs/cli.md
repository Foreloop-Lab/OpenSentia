# Command-line reference

[Index](INDEX.md) · [Recipe fields](config.md)

`opensentia COMMAND --help` shows text help. `--json` before or after the command returns one object on stdout. Controlled failures use exit code 2 and stderr fields `code`, `field`, `witness`, `remedy` and `retriable`.

Names without dashes are positional. Defaults below are parser defaults. Additional settings depend on the recipe, execution target and selected devices.

## Global options

Build a world, collect delivered signals and check a recording.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `-h, --help` | flag | show this help message and exit |
| `--version` | flag | Show the product version. |
| `--json` | flag | Emit a structured result. Accepted before or after any command. |

## docs

Print the installed Markdown index path.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `--path` | flag | Print the directory containing the reference. |

## doctor

Check installation, devices and optional packages.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `--probe` | flag | Exercise CUDA transfers and Mitsuba contexts. |

## demo

Run an installed example. Defaults to flight.

Mutually exclusive options include `--duration`, `--frames`, `--steps`, `--ticks`.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `name` | str, flight / same-now | Built-in scene. Defaults to flight. |
| `--list` | flag | List the installed examples without running. |
| `--out` | Path | Fresh output directory. Defaults to a unique path under runs/. |
| `--plugin` | str, repeatable, default `[]` | Trust this installed perception plugin ID. Repeat for more. |
| `--manifest` | Path | Local plugin manifest. |
| `--observer` | str | Named observer in a shared world. |
| `--stream` | str | Named image stream to preview. |
| `--device` | str, auto / cpu / gpu | One device policy. Demos default to CPU and recipes default to auto. |
| `--physics-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--render-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--sensor-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--throughput` | flag | Allow unordered GPU solver reductions. |
| `--duration` | str | Exact interval such as 100ms or 1s. |
| `--frames` | int | World frame intervals after tick zero. Default 35, fixed at 25 for same-now. |
| `--steps` | int | Physics integration steps. |
| `--ticks` | int | Integer 48 kHz ticks aligned to the physics step. |
| `--inspect` | flag | Write isolated host diagnostics. |
| `--snapshot` | flag | Save a privileged recovery snapshot. |

## init

Create an editable flight YAML or paired same-now directory.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `name` | str, flight / same-now, default `flight` | Template to export. |
| `--out` | Path | New file or pair directory. |

## validate

Compile the selected scene without sampling.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `scene` | Path, required | YAML or JSON scene file. |
| `--plugin` | str, repeatable, default `[]` | Trust this installed perception plugin ID. Repeat for more. |
| `--manifest` | Path | Local plugin manifest. |
| `--observer` | str | Named observer in a shared world. |
| `--stream` | str | Named image stream to preview. |
| `--device` | str, auto / cpu / gpu | One device policy. Demos default to CPU and recipes default to auto. |
| `--physics-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--render-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--sensor-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--throughput` | flag | Allow unordered GPU solver reductions. |
| `--target` | str, session / batch, default `session` | Check a single session or GPU batch. |
| `--count` | int, default `1` | Number of worlds in a batch. |
| `--output` | str, auto / numpy / device / dlpack | Expected consumer device policy. |
| `--capacity` | int | Maximum unread delivery blocks. |
| `--read-interval` | str | Time between full drains, for example 20ms. |

## run

Advance a recipe and record delivered signals.

Mutually exclusive options include `--duration`, `--frames`, `--steps`, `--ticks`.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `scene` | Path, required | YAML or JSON scene file. |
| `--out` | Path | Fresh output directory. Defaults to a unique path under runs/. |
| `--plugin` | str, repeatable, default `[]` | Trust this installed perception plugin ID. Repeat for more. |
| `--manifest` | Path | Local plugin manifest. |
| `--observer` | str | Named observer in a shared world. |
| `--stream` | str | Named image stream to preview. |
| `--device` | str, auto / cpu / gpu | One device policy. Demos default to CPU and recipes default to auto. |
| `--physics-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--render-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--sensor-device` | str, auto / cpu / gpu | Use stage policies instead of a global device. |
| `--throughput` | flag | Allow unordered GPU solver reductions. |
| `--duration` | str | Exact interval such as 100ms or 1s. |
| `--frames` | int | World frame intervals after tick zero. Default 35, fixed at 25 for same-now. |
| `--steps` | int | Physics integration steps. |
| `--ticks` | int | Integer 48 kHz ticks aligned to the physics step. |
| `--inspect` | flag | Write isolated host diagnostics. |
| `--snapshot` | flag | Save a privileged recovery snapshot. |

## inspect

Summarize a scene, mesh, recording or capture directory.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `path` | Path, required | Recipe, mesh, recording or capture directory. |
| `--scale` | float | Mesh scale in metres per source unit. |
| `--up` | str, Y / Z | Up axis in the source mesh. |
| `--origin` | str, center / source / base | Local mesh origin. |
| `--filter-override` | str, nearest / bilinear / trilinear | Texture filter override for import. |
| `--source` | str | Asset provenance for the import manifest. |
| `--license-name` | str | License declared for the source asset. |

## verify

Verify a recording or a complete same-now run.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `record` | Path, required | An .osr recording or a run directory. |

## replay

Export one exact, delivered exposure as a PNG.

Mutually exclusive options include `--index`, `--end-tick`, `--time`.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `record` | Path, required | An .osr recording or a run directory. |
| `--stream` | str | Named image stream. |
| `--index` | int, default `0` | Zero-based exposure index. Default 0. |
| `--end-tick` | int | Exact exposure end tick. |
| `--time` | str | Exact exposure end such as 200ms. |
| `--out` | Path, required | New PNG path. |

## schema

Describe supported recipe inputs.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `kind` | str, scene, default `scene` | Recipe vocabulary. |

## plugins

Discover metadata or explicitly check a trusted perception plugin.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `action` | str, required, list / info / check | list and info read metadata. check loads trusted code. |
| `name` | str | Plugin ID for info or check. |
| `--manifest` | Path | Additional static plugin manifest. |

## connectors

List connectors or run an explicitly selected provider.

| Parameter | Form | Meaning |
| --- | --- | --- |
| `action` | str, required, list / run | list reads metadata. run invokes a trusted provider. |
| `name` | str | Connector ID for run. |
| `arguments` | str | Arguments passed to the selected provider. |
