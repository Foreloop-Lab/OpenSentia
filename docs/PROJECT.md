# Attribution and scope

**Author** · Mingyu Huang <bernard3378@gmail.com>. Cite [CITATION.cff](../CITATION.cff), the exact build and the sensory and execution configuration used. Retain the recording digest, relevant assets, seeds and controls. No DOI is assigned here.

## What the license covers

- [Apache-2.0](../LICENSE) covers original Python, Rust and WGSL code, tests, tools, documentation, original examples and assets, including the built-in scenes, procedural textures, the [bridge](../examples/assets/bridge.obj) and its [material](../examples/assets/bridge.mtl). The [project overview](assets/opensentia-overview.png) illustrates an example setup. Its sensor settings are illustrative. The [timing illustration](assets/observation.png) comes from the project's [synthetic capture tool](../tools/illustrate.py). No font files are included. Keep relevant notices and mark modified files when redistributing. See [NOTICE](../NOTICE).
- Foreloop Lab owns and manages the OpenSentia brand, wordmark and giraffe artwork, including [the lockup](assets/OpenSentia.svg) and [the icon](assets/OpenSentia-icon.svg). They are excluded from the project's Apache grant. Use the name for accurate attribution under section 6. Do not imply endorsement. Obtain separate permission from Foreloop Lab for reuse of the artwork, derivative branding or use as a product mark. No registration status is claimed.
- Third-party code, imported assets, datasets, fonts and plugins retain their own terms. Verify source, permission, modification history and required attribution before sharing. The project license grants no rights over third-party material.

## Dependency inventory

[Cargo.lock](../Cargo.lock) fixes native sources. [Third-party notices](../THIRD_PARTY_NOTICES.txt) list target trees, alternatives and relevant terms. The CycloneDX report can include build-only or inactive dependencies. Compare both with the exact build. See [release procedure](RELEASE.md).

The following are dependency families checked during preparation. Inspect the exact installed distributions and bundled library notices when repackaging.

| Components | Scope and license notes |
| --- | --- |
| NumPy, Pillow, PyYAML | Base dependencies fetched by pip. NumPy has BSD and additional terms, Pillow MIT-CMU, PyYAML MIT |
| MuJoCo, MuJoCo Warp, Warp | Optional physics and GPU packages. Apache-2.0 with separate bundled notices |
| Mitsuba, Dr.Jit | Optional transport. BSD family metadata. Check each distribution before redistribution |
| maturin, Ruff, mypy, documentation tools | Separate build, QA and documentation environments. Excluded from the wheel |

Do not attach an entire environment or offline dependency bundle to a release. Review redistribution rights separately for any such bundle, GPU drivers and external assets.
