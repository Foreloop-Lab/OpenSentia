# OpenSentia

**OpenSentia** is an open-source Python framework for studying embodied perception and cognition in AI agents. Control what each agent senses, when signals arrive and how its actions change the next observation.

## Quickstart

Install OpenSentia, then run and verify the stereo demo in a new directory.

```bash
pip install opensentia
opensentia demo same-now --out crossing
opensentia verify crossing
```

## Python API

**OpenSentia provides the world, the body and the senses. You bring the intelligence.**

Give a stereo observer a head that can turn. This controller steers toward a moving red ball using only the latest left-eye image delivered after a 5 ms delay.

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

Over 30 frames the ball’s horizontal offset from the image center goes from `+16.3 px` to `+4.5 px`. Replace the color threshold and steering rule with your own model.

## Key features

| Capability | What you can control |
| --- | --- |
| Physical worlds | Place objects, load meshes and set mass, friction and collision geometry. |
| Virtual observers | Move heads and eyes independently. Choose monocular, stereo or compound vision. |
| Multimodal sensing | Combine vision, audio, touch, inertial signals and joint feedback. |
| Sensor timing | Set exposure windows, sampling rates and delivery delays for each stream. |
| Recording and recovery | Replay delivered samples or fork a simulation to try a different action. |
| GPU execution | Render and process signals on device. Run parallel worlds on supported hardware. |
| Perception plugins | Define how sensors sample, transform and encode stimuli. |
| Model integration | Read NumPy arrays or share device buffers through DLPack. |

## Designed for reproducible research

- **What reached the agent?** Each port exposes only authorized samples that have arrived. The host can inspect the world separately.
- **What changed?** Fork a running simulation with its sensor history and pending samples, then vary one action.
- **Can someone check it?** Save an `.osr` recording. Verify its integrity and compare exposure, arrival and read times.

## For AI assistants and developers

The Markdown reference and standalone examples ship with the package. The following command prints the local directory containing `INDEX.md`.

```bash
opensentia docs --path
```
