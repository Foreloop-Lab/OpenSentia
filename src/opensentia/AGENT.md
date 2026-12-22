# OpenSentia package guide

[Local reference index](docs/INDEX.md) · [Command line](docs/cli.md) · [Scene fields](docs/config.md) · [Examples](docs/INDEX.md#examples)

OpenSentia simulates physical worlds and delivers observations to external research code. This directory contains the implementation, technical reference and examples for the same installed version. `opensentia docs` prints the index filename. `opensentia docs --path` prints its directory.

## Interfaces

- [Worlds](docs/worlds.md), [physics](docs/physics.md), [assets](docs/assets.md) and [rendering](docs/rendering.md) describe scenes, bodies, collision, materials and optics.
- [Observers](docs/observers.md), [sensors](docs/sensors.md) and [timing](docs/timing.md) describe mounting, motion, modalities and the 48 kHz clock.
- [Execution](docs/execution.md), [data](docs/data.md) and [recording](docs/recording.md) cover devices, parallel worlds, delivery, persistence and branching.
- [Inspection](docs/inspection.md) covers host diagnostics and comparisons. [Extensions](docs/extensions.md) and the [interface reference](docs/interfaces.md) cover perception plugins and connectors.

## Boundaries

The host owns scene definitions, execution plans, diagnostic views and snapshots. A `Port` exposes its observer's public calibration, permitted commands and authorized arrivals. A read receipt identifies application access. Model inputs, training, analysis and research decisions belong to the calling project.

`doctor` reports the current environment. `schema scene` describes supported recipe fields. `validate` resolves a particular configuration and can open devices without sampling. The technical reference itself consists of local Markdown files.
