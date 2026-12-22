# Changelog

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
