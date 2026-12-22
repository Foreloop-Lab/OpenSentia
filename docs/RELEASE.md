# Release checklist

The alpha remains `0.0.1alpha0` (Python `0.0.1a0`, Cargo `0.0.1-alpha.0`). These are preparation instructions. Publication requires a separate maintainer decision. The [change log](../CHANGELOG.md) tracks scientific impact and migration.

## Review the source

1. For the first release export reviewed files into a fresh repository. Verify one root commit on main, no inherited refs or unreachable objects, the intended author and committer and no development records, unlicensed assets, private paths, secrets or local environments. Regenerate from the final reviewed files if they change. Record the **public** commit for builds.
2. Review [scope and notices](PROJECT.md), source origins, actual native toolchain and system libraries. Run `cargo fetch --locked` in a dedicated build environment, then `python tools/notices.py --write` when dependencies change. Review the diff and upstream terms, include extra notices if needed and commit approved inputs before building.
3. Run [source checks](CONTRIBUTING.md), check the two root README files, documentation links and runnable lessons, and check citation and exact version. Confirm which platforms actually ran. Protect default branch, tags and environments before enabling any service. Keep untrusted changes off research hardware.

## Build and check

Run from clean sources with CPython 3.12 and maturin 1.16.0. Use the Windows command on x64 MSVC and the Linux command with Zig 0.14.1 and the Rust x86_64 GNU target. Gather both wheels in one fresh directory. Cross-building does not test execution.

```bash
python tools/build_wheel.py --out dist/staging
python tools/build_wheel.py --linux --out dist/staging
```

In a fresh environment on each target [install the exact wheel](INSTALL.md), clear source overrides, then run these checks at the source root. Measure GPU and transport separately on trusted devices.

```bash
python -m pip check
python tools/check.py --installed --group cpu
python tools/tutorials.py --out runs/first-use
```

With Twine and base dependencies installed, run the following from the reviewed commit. Archive `audit.json` with tool versions, commit, Cargo lock, source, native and asset digests, runtime evidence and reviewed notices. Check the exact pair, the wheel inventories and [SHA256SUMS](CANDIDATE.md). Keep environment diagnostics private. Only framework wheels and checksums belong in the downloadable pair.

Use a dedicated Cargo environment to fetch the locked sources. The notice generator reads `cargo metadata`. The audit independently checks normal dependencies, build dependencies and procedural macros against `cargo tree` for both targets before checking each wheel.

```bash
cargo fetch --locked
python tools/notices.py
python -m twine check --strict dist/staging/*.whl
python tools/audit_wheels.py dist/staging --out dist/staging/audit.json
```

## External steps after approval

- Confirm access to [Foreloop-Lab/OpenSentia](https://github.com/Foreloop-Lab/OpenSentia). Before the first push, check that the destination is empty. Review the single initial commit and the workflows triggered by a push to `main`. Keep the repository private until publication is approved. Enable vulnerability reporting. Review action versions and pin reviewed revisions before enabling publication. The local `checks.yml` specifies hosted CPU, Windows and Linux wheel, documentation and audit jobs. Review the hosted results before release.
- Attach the verified pair and checksums to a GitHub release only after approval. For PyPI, check name availability and configure a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for `opensentia`, owner `Foreloop-Lab`, repository `OpenSentia`, `publish.yml` and protected `pypi` environment. Require approval and restrict to the release tag. No long-lived token is needed.
- Keep `ENABLE_PYPI` unset until authorized. After approval, set this repository variable to `true`, manually dispatch the workflow at `v0.0.1a0` and enter the exact tag. Review the newly built `checked-pair` digests and audit before approving the isolated [OIDC job](https://docs.pypi.org/trusted-publishers/using-a-publisher/). Reuse those exact files across channels. Never replace a published build. Reset the flag.
- Only after publication verify `python -m pip install --only-binary=:all: "opensentia==0.0.1a0"` in fresh environments and update installation links. Use a new version for later public changes.

## Independent first use

Ask a new reader to use only the public files. Record OS, Python, build hash, elapsed time, errors and help requested. Separately label automated results and human feedback.

- [ ] Install, find the CLI and read six stereo pairs by 100 ms. Name the eye and time axes.
- [ ] Verify same-now with zero changed bytes per eye at 200 ms and differences at both ends. Explain why this alone cannot demonstrate learning.
- [ ] Follow the [recipe exercise](CONFIG.md). Correct a rejected delay, change it to `1040ticks`, inspect the 800-tick arrival shift and verify the new recording. Distinguish host diagnostics from ordinary delivery.
- [ ] Find citation, report a discrepancy and record unresolved blockers. Mark each platform and participant separately.
