"""Compare host visibility and delivered stereo input after one controlled sidestep."""

from hashlib import sha256

from opensentia import Joint, Observer, Scene, World, inspect_visibility, rgb_frame


def bench():
    world = World(gravity=(0, 0, 0), floor_z_m=None, seed=7)
    for name, position, size, color in (
        ("base", (0, 1, 0.98), (1, 0.8, 0.04), (28, 55, 88)),
        ("rail_a", (0, 0.97, 1.02), (0.9, 0.02, 0.04), (216, 196, 152)),
        ("rail_b", (0, 1.03, 1.02), (0.9, 0.02, 0.04), (216, 196, 152)),
        ("screen", (0, 0.72, 1.12), (0.12, 0.02, 0.24), (54, 138, 109)),
    ):
        world.add_box(name, position=position, size=size, color=color)
    return world.add_sphere(
        "ball", position=(-0.15, 1, 1.1), radius=0.06, velocity_m_s=(0.6, 0, 0), color="#F1892A"
    )


def main():
    eyes = Observer.stereo(
        resolution=(160, 96), delay="5ms", joint=Joint.translation(("x",)), seed=11
    )
    with Scene(bench(), eyes, render="flat3d").run(device="cpu", inspection_capacity=3) as env:
        env.advance(frames=6).read()
        for speed in (0.0, 0.6):
            with env.fork() as branch:
                port = branch.port()
                port.act(head={"x": speed})
                branch.advance(frames=14)
                delivered = rgb_frame(port.read()["rgb"])
                report = inspect_visibility(branch, "ball", exposure_tick=delivered)
                assert report["end_tick"] == delivered.timing[1]
                print(
                    "Speed",
                    speed,
                    "m/s",
                    "host_view",
                    [(item["sensor"], item["visible_pixels"]) for item in report["eyes"]],
                )
                print(
                    delivered.source,
                    delivered.timing,
                    delivered.read_tick,
                    sha256(delivered.numpy().tobytes()).hexdigest(),
                )


if __name__ == "__main__":
    main()
