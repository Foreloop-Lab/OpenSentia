"""Run a selected unittest group against the checkout or installed distribution."""

import argparse
import faulthandler
import subprocess
import sys
import unittest
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def group(case):
    method = getattr(case, case.id().rsplit(".", 1)[-1], None)
    if getattr(method, "transport_required", False):
        return "transport"
    if getattr(case, "gpu_required", False) or getattr(method, "gpu_required", False):
        return "gpu"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", choices=["cpu", "gpu", "transport", "contracts", "science", "all"], default="cpu"
    )
    parser.add_argument("--installed", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if not args.installed:
        sys.path.insert(0, str(ROOT / "src"))
    import opensentia

    location = Path(opensentia.__file__).resolve()
    if args.installed:
        from opensentia.version import native_module

        dist = distribution("opensentia")
        expected = Path(dist.locate_file("opensentia/__init__.py")).resolve()
        if (
            location != expected
            or location.is_relative_to(ROOT / "src")
            or dist.version != opensentia.__version__
            or Path(native_module().__file__).resolve().parent != expected.parent
        ):
            parser.error("Install the wheel in an isolated environment and clear source overrides.")
    print(f"OpenSentia {opensentia.__version__} | {args.group} | {location}", flush=True)
    if args.group == "all" and find_spec("mitsuba"):
        # Bound cold native initialization even if the renderer stalls before sampling.
        command = [sys.executable, __file__, "--group", "transport"]
        if args.installed:
            command.append("--installed")
        if subprocess.run(command, timeout=90).returncode:
            return 1
    tests = list(cases(unittest.defaultTestLoader.discover(str(ROOT / "tests"))))

    def matches(case):
        if args.group == "contracts":
            return case.id().split(".")[0] in {"test_layers", "test_versions", "test_preflight"}
        if args.group == "science":
            return case.id().startswith("test_science.") and group(case) == "cpu"
        if args.group == "all":
            # Mixed wgpu and Mitsuba checks ran in the bounded transport process.
            return group(case) != "transport"
        return args.group == group(case)

    selected = unittest.TestSuite(c for c in tests if matches(c))
    if not selected.countTestCases():
        parser.error("No matching tests found.")
    if args.group == "transport":
        # Capture the call site before the outer watchdog terminates this process.
        faulthandler.dump_traceback_later(60, exit=True)
    try:
        result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(selected)
    finally:
        if args.group == "transport":
            faulthandler.cancel_dump_traceback_later()
    return int(not result.wasSuccessful() or result.testsRun == len(result.skipped))


if __name__ == "__main__":
    sys.exit(main())
