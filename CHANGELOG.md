# Changelog

## 0.0.1a2

### Added

- Bundled an offline Markdown reference covering the Python API, scene fields, commands, perception plugins and connectors. Run `opensentia docs` for the index file or `opensentia docs --path` for its directory.
- Included two standalone CPU examples for stereo timing and independent changes to a forked environment.

### Changed

- Moved the API reference from `docs/api/` to [the package directory](src/opensentia/docs/INDEX.md) and expanded Python docstrings and CLI help.
- Added the square metre unit to scene field descriptions. Simulation behavior, recording formats and plugin API revisions are unchanged.

## 0.0.1a1

### Security

- Upgraded the native extension from PyO3 0.27.2 to 0.29.3 to address [iterator bounds checking](https://rustsec.org/advisories/RUSTSEC-2026-0176.html) and [closure thread safety](https://rustsec.org/advisories/RUSTSEC-2026-0177.html). Review of the existing bindings found no calls to the affected APIs.
- Kept the interpreter locking requirement, sensor behavior, file formats and plugin APIs unchanged. Upgrade the wheel to replace the compiled extension.

## 0.0.1a0

### Added

- Programmable worlds, observers and timed actions with a CPU reference backend and optional MuJoCo physics.
- Multimodal streams with separate exposure, processing, arrival and application read times.
- Environment forks, snapshots, recording verification and host-side inspection.
- GPU rendering, batched worlds, perception plugins and external connectors.
- Built-in `flight` and `same-now` demos for checking stereo delivery and comparing motion histories.
