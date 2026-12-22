"""Read image, pressure and sound clocks from a single bridge drop."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from opensentia import Scene


def main():
    # Isolate the bridge drop so a second object's impact cannot precede its sound.
    source = Path(__file__).with_name("bridge.yaml")
    spec = yaml.safe_load(source.read_text(encoding="utf8"))
    del spec["objects"]["ball"]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "drop.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf8")
        (path.parent / "assets").mkdir()
        for name in ("bridge.obj", "bridge.mtl"):
            copyfile(source.parent / "assets" / name, path.parent / "assets" / name)
        measure(path)


def measure(scene):
    first = {}
    definition = Scene.load(scene)
    definition.render = "flat3d"
    with definition.run(device="cpu") as env:
        port = env.port()
        for _ in range(12):
            env.advance(frames=1)
            rows = port.read()
            for key, stream in rows.items():
                if key == "rgb" or key in first:
                    continue
                hits = np.flatnonzero(stream.values.reshape(len(stream.values), -1).any(axis=1))
                if hits.size:
                    first[key] = stream.timing[hits[0]].tolist()
                    print(key, first[key], "read", stream.read_tick)
            if "touch" in first and "rgb" in rows:
                image = rows["rgb"]
                matches = np.flatnonzero(image.timing[:, 1] >= first["touch"][1])
                if matches.size:
                    first["rgb"] = image.timing[matches[0]].tolist()
                    print("rgb", first["rgb"], "read", image.read_tick)
                    break
    assert first.keys() == {"rgb", "touch", "sound"}


if __name__ == "__main__":
    main()
