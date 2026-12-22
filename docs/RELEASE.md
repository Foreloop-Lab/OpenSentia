# Release checklist

A maintainer approves each release. The product, Python package and Cargo spellings for this release are `0.0.1alpha1`, `0.0.1a1` and `0.0.1-alpha.1`. Keep schema and plugin revisions independent. Record scientific impact and migration in the [change log](../CHANGELOG.md).

## Review the source

1. Update `Cargo.toml` and `CITATION.cff`. Record the release commit on `main`. Review source origins, [license scope](PROJECT.md), assets, credentials and private data before pushing.
2. Run `cargo fetch --locked` in a dedicated build environment, then `python tools/notices.py --write` when dependencies change. Review upstream terms and commit the reviewed notices.
3. Run the [source checks](../CONTRIBUTING.md). Review the README files, runnable lessons, citation and version. Keep untrusted changes off research hardware. Distinguish actual platform tests from cross-builds.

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

## Publish the audited pair

**One-time setup.** In the [project's publishing settings](https://pypi.org/manage/project/opensentia/settings/publishing/), add a [GitHub Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) for owner `Foreloop-Lab`, repository `OpenSentia`, workflow `publish.yml` and environment `pypi`. Restrict the GitHub environment to release tags. Keep the trusted workflow pinned to reviewed actions. No PyPI password or long-lived API token belongs in GitHub.

**For each approved alpha**, wait for [Checks](https://github.com/Foreloop-Lab/OpenSentia/actions/workflows/checks.yml) on the exact `main` push. Review the `build-inventory` and `checked-pair` artifacts. Confirm that the tag matches both wheel versions. Use a new tag for each version. For example, at the reviewed commit:

```bash
git tag v0.0.1a1
git push origin refs/tags/v0.0.1a1
gh variable set ENABLE_PYPI --body true
gh workflow run publish.yml --ref v0.0.1a1 -f confirm=v0.0.1a1
```

Follow [the publish run](https://github.com/Foreloop-Lab/OpenSentia/actions/workflows/publish.yml). The workflow checks the tag and the latest `main` push run for that commit. It downloads only that run's audited wheels, verifies the filenames and hashes, and obtains a short-lived [PyPI publishing identity](https://docs.pypi.org/trusted-publishers/using-a-publisher/). If artifacts expired, rerun Checks for the same commit and review the new artifacts. Branch and tag pushes alone never publish.

After the run, even on failure, close the publishing gate with `gh variable delete ENABLE_PYPI`. Check PyPI before retrying a failed upload. Never replace an existing file. Compare the public hashes with `SHA256SUMS` and install the exact version in fresh environments on both target platforms.

## Independent first use

Ask a new reader to use only the public files. Record OS, Python, build hash, elapsed time, errors and help requested. Separately label automated results and human feedback.

- [ ] Install, find the CLI and read six stereo pairs by 100 ms. Name the eye and time axes.
- [ ] Verify same-now with zero changed bytes per eye at 200 ms and differences at both ends. Explain why this alone cannot demonstrate learning.
- [ ] Follow the [recipe exercise](CONFIG.md). Correct a rejected delay, change it to `1040ticks`, inspect the 800-tick arrival shift and verify the new recording. Distinguish host diagnostics from ordinary delivery.
- [ ] Find citation, report a discrepancy and record unresolved blockers. Mark each platform and participant separately.
