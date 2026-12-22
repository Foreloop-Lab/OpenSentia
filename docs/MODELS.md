# From pixels to actions

[Lesson 9](TUTORIALS.md#09-external-control) · [Ports](REFERENCE.md) · [Multiple observers](OBSERVERS.md)

## Left eye only

Steer the head from a delivered image. Save as `follow.py` in an empty directory and run `python follow.py` with the CPU base package. Expect `800 -0.409` through `9600 -0.274`.

<!-- run: 9600 -0.274 -->
```python
import numpy as np

from opensentia import Joint, Observer, Scene, World


def act(left):
    x = np.nonzero(left[:, :, 0] > 200)[1]
    if not x.size:
        return 0.0
    error = (x.mean() + 0.5) / left.shape[1] - 0.5
    return float(np.clip(-4 * error, -0.8, 0.8))


world = World(
    backend="reference",
    gravity=(0, 0, 0),
    floor_z_m=None,
    background_rgb=(20, 30, 40),
)
world.add_sphere("ball", position=(0.15, 1, 1.1), color=(240, 60, 20))
eyes = Observer.stereo(
    resolution=(160, 120), joint=Joint.rotation(("yaw",)), delay="5ms"
)

with Scene(world, eyes, render="flat3d").run(device="cpu") as env:
    port = env.port()
    for _ in range(12):
        env.advance(frames=1)
        streams = port.read()
        if "rgb" not in streams:
            continue
        rgb = streams["rgb"]
        image = rgb.latest().eye("left_eye")
        yaw = act(image)
        port.act(head={"yaw": yaw})
        print(env.tick, round(yaw, 3))
```

Only the ball has a red value above 200. `act` converts horizontal offset from the center into yaw speed in rad/s, positive left. Set the ball's X to −0.15 and expect the first command to turn positive. This rule tests the interface without training.

## Bring your own controller

- In the [typed example](../examples/feedback.py), `respond(port: Port)` reads and acts. Replace `act` with a model. The host owns initialization, advancement, termination and records. Isolate untrusted code.
- Inputs are read-only `uint8 [H,W,C]`. Normalize in a separate float array. This example uses only the latest row. For continuous history process all arrivals in timing order before submitting actions together.
- Stream reads acknowledge the whole batch. Share one read with any connector. On an empty read advance without substituting truth. Keep model and environment checkpoints paired in your project.

## Device delivery

Run at the repository root with hardware rasterization. The first two variants need no learning framework. For the third install `batch` and check `dlpack_roundtrip` with `opensentia doctor --probe --json`. The last also needs a compatible [PyTorch installation](https://pytorch.org/get-started/locally/).

```bash
python examples/device_input.py numpy
python examples/device_input.py device
python examples/device_input.py warp
python examples/device_input.py torch
```

| Option | Destination of `[T,V,H,W,C]` | Copies and release |
| --- | --- | --- |
| `numpy` | GPU to host | Readback on delivery |
| `device` | Device array | Example explicitly uses `.numpy()` for the mean |
| `warp` | Same-device RGB vector view | `[1,2,64,96,3]` becomes `[1,2,64,96]` of triples. Synchronize after use |
| `torch` | `torch.from_dlpack(data)` keeps five axes | Compute a float red mean on GPU, read one scalar. Use `clone()` before writing |

The [consumer](../examples/device_input.py) prints actual devices, axes and clocks. Sharing covers compatible same-device delivery only. Account for pose uploads, control and statistics separately. Retain sources and views until consuming streams finish. The example synchronizes before exit. A training loop can use completion events. Measure host time independently of simulated timing.

[Lesson 10](TUTORIALS.md#10-reset-one-row) · [GPU requirements](GPU.md)
