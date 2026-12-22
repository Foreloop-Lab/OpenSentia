"""Compare the last delivered stereo pair after a left-eye command in one branch."""

import numpy as np

from opensentia import Observer, Scene, World


def main():
    world = World(gravity=(0, 0, 0)).add_sphere("ball", position=(0, 1, 1.1))
    eyes = Observer.head_eyes(resolution=(96, 64))
    with Scene(world, eyes).run(device="cpu") as base:
        base.port().read()
        with base.fork() as turned:
            turned.port().act(left_eye={"yaw": 0.6, "pitch": 0.0})
            a = base.advance(frames=6).read()["rgb"].latest()
            b = turned.advance(frames=6).read()["rgb"].latest()
            print("Exposure ends", a.exposure_end, b.exposure_end)
            for eye in a.eyes:
                print(eye, "changed", not np.array_equal(a.eye(eye), b.eye(eye)))


if __name__ == "__main__":
    main()
