# Contributing to OpenSentia

A small scene that reproduces an error, an independent measurement or a clearer example can be as useful as a patch. Please follow the [code of conduct](CODE_OF_CONDUCT.md).

## Report a problem

[Search existing issues](https://github.com/Foreloop-Lab/OpenSentia/issues?q=is%3Aissue) first, including closed ones. If you find a match, add new evidence there. Otherwise [open an issue](https://github.com/Foreloop-Lab/OpenSentia/issues/new/choose) and choose the closest form.

- **Bug report** for a failure. Include a small example, the expected result and what happened.
- **Scientific discrepancy** for questionable measurements, timing or reproducibility. Give the first difference, units and reference. See [scientific corrections](GOVERNANCE.md#scientific-corrections).
- **Feature request** for an unmet research need. Explain how to check that a change helps.
- **Documentation** for an unclear step or an incorrect example. Link to the page.

An illustrative timing report might say “With 40 ticks per physics step, the sample exposed at tick 0 with an 80-tick delay was readable at tick 40. I expected the first read at tick 80.” Attach a minimal reproduction and identify the build and device.

Report vulnerabilities or private data exposure [privately](SECURITY.md). Remove credentials, participant data and unpublished recordings from reports and patches.

## Send a change

Small fixes can go straight to a pull request. Discuss public interfaces, physical assumptions or new dependencies before substantial work.

Fork the repository on GitHub. Replace `YOUR-USERNAME` below with your GitHub username and choose a branch name that describes the change.

```bash
git clone https://github.com/YOUR-USERNAME/OpenSentia.git
cd OpenSentia
git switch -c fix/arrival-timing
```

For code changes, use a fresh virtual environment with Python 3.11+, Rust, Cargo and a system linker. After making the change, run the relevant checks.

```bash
python -m pip install -e ".[dev]"
python tools/check.py --group cpu
ruff check src tests tools examples
ruff format --check src tests tools examples
```

For a bug fix, add a focused regression. For a documentation correction, check the affected example or link. See the [developer guide](docs/CONTRIBUTING.md) for native builds, typing and individual tests.

Stage only the intended files with `git add -- <paths>`. Review the staged diff and use a commit message that fits your change.

```bash
git diff --cached
git commit -m "Fix delivery at the sensor arrival boundary"
git push -u origin HEAD
```

Open a pull request from your branch to `Foreloop-Lab/OpenSentia:main`. Use a descriptive title, explain what changed and report the checks you ran. Use `Fixes #123` when the change resolves an issue, or `Refs #123` for context. Flag any need to rerun experiments or update website guides. Push review fixes to the same branch. See [how decisions are made](GOVERNANCE.md).

## Contribution terms

Submit only work you have the right to contribute. Unless explicitly agreed otherwise, intentional contributions are licensed under [Apache-2.0](LICENSE). Document the source, license and modifications of any third-party material. Foreloop Lab owns and manages the [brand and logos](docs/PROJECT.md).
