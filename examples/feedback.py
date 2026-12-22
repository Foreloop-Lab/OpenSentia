"""Drive a head from delivered pixels. The controller has no access to the world."""

import numpy as np

from opensentia import Joint, Observer, Port, Scene, World


def act(left: np.ndarray) -> float:
    """Convert the horizontal error of the only bright red target to yaw in rad/s."""
    x = np.nonzero(left[:, :, 0] > 200)[1]
    if not x.size:
        return 0.0
    error = (x.mean() + 0.5) / left.shape[1] - 0.5
    return float(np.clip(-4 * error, -0.8, 0.8))


def respond(port: Port) -> float | None:
    streams = port.read()
    if "rgb" not in streams:
        return None
    rgb = streams["rgb"]
    assert isinstance(rgb.values, np.ndarray)
    yaw = act(rgb.latest().eye("left_eye"))
    port.act(head={"yaw": yaw})
    return yaw


def main():
    world = World(
        backend="reference", gravity=(0, 0, 0), floor_z_m=None, background_rgb=(20, 30, 40)
    )
    world.add_sphere("ball", position=(0.15, 1, 1.1), color=(240, 60, 20))
    eyes = Observer.stereo(resolution=(160, 120), joint=Joint.rotation(("yaw",)), delay="5ms")
    with Scene(world, eyes, render="flat3d").run(device="cpu") as env:
        port = env.port()
        for _ in range(12):
            env.advance(frames=1)
            yaw = respond(port)
            if yaw is not None:
                print(env.tick, round(yaw, 3))


if __name__ == "__main__":
    main()
