"""Drive an installed OpenSentia CLI from an empty working directory, using only stdlib."""

import json
import subprocess
import sys
from pathlib import Path


def cli(*args, fail=False):
    result = subprocess.run(
        [sys.executable, "-m", "opensentia", "--json", *args],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != (2 if fail else 0):
        raise RuntimeError(result.stderr or result.stdout)
    return json.loads(result.stderr if fail else result.stdout)


def main():
    scene = Path("flight.yaml")
    capabilities = cli("doctor")
    schema = cli("schema", "scene")
    cli("init", "flight", "--out", str(scene))
    original = scene.read_text(encoding="utf8")
    assert schema["schema"] in original and capabilities["physics"]["reference"]
    scene.write_text(original.replace("delay: 5ms", "delay: -1"), encoding="utf8")
    issue = cli("validate", str(scene), "--device", "cpu", fail=True)
    assert issue["field"] == "observer.delay" and issue["witness"]["actual"] == -1
    scene.write_text(original.replace("delay: 5ms", "delay: 1040ticks"), encoding="utf8")
    plan = cli("validate", str(scene), "--device", "cpu")
    assert plan["checks"]["simulated_steps"] == 0
    run = cli("run", str(scene), "--device", "cpu", "--frames", "35", "--out", "custom")
    check = cli("verify", "custom")
    sample = cli("replay", "custom", "--end-tick", "8800", "--out", "delivered.png")
    assert run["plan_digest"] == plan["plans"]["default"]["digest"]
    assert check["integrity"] and check["samples"] == run["samples"] == {"rgb": 34}
    assert not run["dropped_batches"] and run["pending_samples"] == {"rgb": 2}
    assert sample["timing"][-1] == 9840
    print(json.dumps(dict(error=issue, run=run, verified=check, timing=sample["timing"])))


if __name__ == "__main__":
    main()
