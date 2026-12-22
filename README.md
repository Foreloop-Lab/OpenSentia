<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/OpenSentia-dark.svg">
    <img src="docs/assets/OpenSentia.svg" width="320" alt="OpenSentia">
  </picture>
</h1>

<p align="center"><strong>Programmable worlds for the science of perception.</strong></p>

<p align="center"><a href="CHANGELOG.md"><code>Alpha</code></a> <a href="docs/INSTALL.md"><code>Python 3.11+</code></a> <a href="LICENSE"><code>Apache-2.0</code></a></p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#examples">Examples</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

## Overview

<!-- package:start -->
**OpenSentia** is an open-source Python framework for studying embodied perception and cognition in AI agents. Control what each agent senses, when signals arrive and how its actions change the next observation.

[![A physical scene, a stereo observer and the sensory streams delivered to an external model. Click to enlarge.](docs/assets/opensentia-overview.png)](docs/assets/opensentia-overview.png)

## Quickstart

<!-- install:start -->
Use a fresh **64-bit CPython 3.12** environment. The demo and Python example run on CPU and require no trained model.

With a [verified prebuilt wheel](docs/CANDIDATE.md), run the command for your platform in its directory. No Rust toolchain is needed.

Windows x64

```powershell
python -m pip install --only-binary=:all: ./opensentia-0.0.1a0-cp311-abi3-win_amd64.whl
```

Linux x86_64 (glibc 2.28+)

```bash
python -m pip install --only-binary=:all: ./opensentia-0.0.1a0-cp311-abi3-manylinux_2_28_x86_64.whl
```

To build **from source**, install [Rust, Cargo and a platform linker](docs/INSTALL.md), then run `python -m pip install .` at the repository root.

<!-- install:end -->
### Same images, different futures

Can two different motion histories produce identical stereo images? In two runs, a ball crosses the same point at 200 ms, moving in opposite directions. Use a fresh output directory.

```bash
opensentia demo same-now --out crossing
```

```text
Verified stereo pair   crossing
past     tick     0   changed bytes   left_eye 5813, right_eye 5815
now      tick  9600   changed bytes   left_eye 0, right_eye 0
future   tick 19200   changed bytes   left_eye 5813, right_eye 5815
```

At **200 ms** (tick 9,600), each eye’s image matches its counterpart byte for byte. At 0 and 400 ms, both images differ. Run `opensentia verify crossing` to recompute the comparison from the recordings. This establishes the input conditions. Whether a model uses the past is a separate question.

## Python API

**OpenSentia provides the world, the body and the senses. You bring the intelligence.**

Give a stereo observer a head that can turn. This controller steers toward a moving red ball using only the latest left-eye image delivered after a 5 ms delay.

<!-- run: +4.5 px -->
```python
import numpy as np
from opensentia import Joint, Observer, Scene, World

world = World(gravity=(0, 0, 0), floor_z_m=None)
world.add_sphere(
    "ball", position=(0.15, 1, 1.1), velocity_m_s=(0.1, 0, 0), color="#ef4530"
)
eyes = Observer.stereo(resolution=(160, 120), joint=Joint.rotation(("yaw",)), delay="5ms")

with Scene(world, eyes, render="flat3d").run(device="cpu") as env:
    port = env.port()
    for _ in range(30):
        env.advance(frames=1)
        left = port.read()["rgb"].latest().eye("left_eye")
        _, x = np.nonzero(left[..., 0] > 200)
        if x.size:
            offset = x.mean() + 0.5 - left.shape[1] / 2
            port.act(head={"yaw": -0.04 * offset})
            print(f"{offset:+.1f} px")
```

Over 30 frames the ball’s horizontal offset from the image center goes from `+16.3 px` to `+4.5 px`. Replace the color threshold and steering rule with [your own model](docs/MODELS.md).

## Key features

| Capability | What you can control |
| --- | --- |
| [Physical worlds](docs/ENVIRONMENT.md) | Place objects, load meshes and set mass, friction and collision geometry. |
| [Virtual observers](docs/OBSERVERS.md) | Move heads and eyes independently. Choose monocular, stereo or compound vision. |
| [Multimodal sensing](docs/OBSERVERS.md) | Combine vision, audio, touch, inertial signals and joint feedback. |
| [Sensor timing](docs/REFERENCE.md) | Set exposure windows, sampling rates and delivery delays for each stream. |
| [Recording and recovery](docs/OBSERVATION.md) | Replay delivered samples or fork a simulation to try a different action. |
| [GPU execution](docs/GPU.md) | Render and process signals on device. Run parallel worlds on supported hardware. |
| [Perception plugins](docs/PLUGINS.md) | Define how sensors sample, transform and encode stimuli. |
| [Model integration](docs/MODELS.md) | Read NumPy arrays or share device buffers through DLPack. |

## Designed for reproducible research

- **What reached the agent?** Each port exposes only authorized samples that have arrived. The host can inspect the world separately.
- **What changed?** Fork a running simulation with its sensor history and pending samples, then vary one action.
- **Can someone check it?** Save an `.osr` recording. Verify its integrity and compare exposure, arrival and read times.

<!-- package:end -->
## Examples

- [Occlusion](examples/bench.py) · Does moving sideways reveal a hidden object to both eyes?
- [Active vision](examples/active_vision.py) · How do the images change when the eyes turn but the head stays still?
- [Multimodal contact](examples/contact.py) · Which arrives first when a bridge lands? Compare touch, sound and vision with the `physics` extra.

## For AI coding agents

A coding assistant can inspect the scene schema, create a recipe and verify a recording using structured output. Run these commands in a fresh directory.

```bash
opensentia schema scene --json
opensentia init flight --json
opensentia validate flight.yaml --device cpu --json
opensentia run flight.yaml --device cpu --duration 100ms --out experiment --json
opensentia verify experiment --json
```

See the [operator guide](src/opensentia/AGENT.md) for validation, error handling and safe retries.

## Documentation

[First experiment](docs/TUTORIALS.md) · [Python reference](docs/API.md) · [CLI](docs/CLI.md) · [Scene recipes](docs/CONFIG.md) · [Tested platforms](docs/PLATFORMS.md)

## Contributing

We welcome small reproducible scenes, bug reports and code contributions. Read the [contribution guide](CONTRIBUTING.md), [scientific correction process](GOVERNANCE.md) and [security policy](SECURITY.md).

## Citation

Cite **Mingyu Huang, OpenSentia** using [CITATION.cff](CITATION.cff). Include the exact build in your methods.

## License

[Apache-2.0](LICENSE). Foreloop Lab owns and manages the OpenSentia brand and logos. Logo artwork is excluded from the license. See [scope and third-party notices](docs/PROJECT.md).
