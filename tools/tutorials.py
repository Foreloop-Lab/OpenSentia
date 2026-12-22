"""Exercise the published snippets and first-use workflows with an installed wheel."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from agent_example import cli
from agent_example import main as agent
from PIL import Image

from opensentia import Recording, SentiaError
from opensentia.demos.same_now import check_pair

ROOT = Path(__file__).resolve().parents[1]


def snippets(folder: Path) -> list[str]:
    """Run each independent, marked CPU example as an ordinary user script."""
    folder.mkdir()
    completed = []
    pattern = r"<!-- run: (.+?) -->\n```python\n([\s\S]*?)```"
    for file in (ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))):
        for expected, code in re.findall(pattern, file.read_text(encoding="utf8")):
            name = f"{len(completed):02d}-{file.stem}"
            work = folder / name
            work.mkdir()
            path = work / "lesson.py"
            path.write_text(code, encoding="utf8")
            result = subprocess.run(
                [sys.executable, path.name], cwd=work, text=True, capture_output=True, timeout=30
            )
            if result.returncode or expected not in result.stdout.splitlines():
                raise ValueError(f"{name}: expected {expected!r}\n{result.stdout}{result.stderr}")
            completed.append(name)
    if len(completed) < 11:
        raise ValueError("Missing executable examples.")
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.chdir(args.out)
    import opensentia

    if Path(opensentia.__file__).resolve().is_relative_to(ROOT / "src"):
        parser.error("Install the candidate in an isolated environment and clear PYTHONPATH.")
    start = perf_counter()
    run = cli("demo", "flight", "--device", "cpu", "--frames", "35", "--out", "first")
    assert run["samples"] == {"rgb": 35} and run["pending_samples"] == {"rgb": 1}
    assert run["dropped_batches"] == 0 and run["tick"] == 28000
    assert cli("verify", "first")["integrity"]
    read = cli("replay", "first", "--end-tick", "8800", "--out", "first/pair.png")
    assert read["timing"] == [8800, 8800, 8800, 9040] and read["read_tick"] == 9600
    recording = Recording(run["recording"])
    with Image.open("first/pair.png") as png:
        np.testing.assert_array_equal(
            np.array(png), np.concatenate(recording.rgb_at(8800).numpy(), axis=1)
        )
    first_s = perf_counter() - start
    pair = cli("demo", "same-now", "--device", "cpu", "--out", "pair")
    assert pair["comparison"]["now"]["changed_bytes"] == {"left_eye": 0, "right_eye": 0}
    for side in ("a", "b"):
        assert cli("verify", f"pair/{side}")["integrity"]
    try:
        check_pair("pair", now=8800)
    except SentiaError as e:
        assert e.details["code"] == "PAIR_MISMATCH" and e.details["field"] == "now"
    else:
        raise AssertionError("A false crossing passed.")
    pair_s = perf_counter() - start
    agent()
    other = Recording("custom/signals.osr")
    for tick in other.rgb_ticks:
        a, b = recording.rgb_at(tick), other.rgb_at(tick)
        np.testing.assert_array_equal(a.numpy(), b.numpy())
        assert b.timing[-1] - a.timing[-1] == 800
    assert len(other.rgb_ticks) == 34
    assert (
        cli("demo", "flight", "--device", "cpu", "--out", "first", fail=True)["code"]
        == "OUTPUT_EXISTS"
    )
    print(
        json.dumps(
            dict(
                automated_elapsed_s=dict(first=first_s, pair=pair_s, custom=perf_counter() - start),
                snippets=snippets(Path("lessons")),
                flight=run,
                comparison=pair["comparison"],
                matched_exposures=len(other.rgb_ticks),
                wrong_tick_rejected=True,
            )
        )
    )


if __name__ == "__main__":
    main()
