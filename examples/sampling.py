"""Measure four sampling layouts at one physical instant, with no presentation transforms."""

from opensentia import Observer, ReceptorArray, Scene, World


def main():
    world = World(floor_z_m=None)
    world.add_sphere("ball", position=(0, 1, 1.1), color=(240, 60, 20))
    multi = Observer()
    for name, x in (("left", -0.032), ("centre", 0), ("right", 0.032)):
        multi.add_camera(name, position_m=(x, 0, 1.1), group="rgb", resolution=(96, 64))
    layout = ReceptorArray.grid(13, 9, method="direct")
    observers = {
        "single": Observer.mono(resolution=(96, 64)),
        "pair": Observer.stereo(resolution=(96, 64)),
        "three": multi,
        "array": Observer.compound(receptors=layout),
    }
    with Scene(world, observers=observers, render="flat3d").run(device="cpu") as env:
        for name in observers:
            streams = env.port(name).read()
            row = next(iter(streams.values()))
            assert row.timing[0, 1] == 0
            print(name, row.eyes, row.values.shape, row.values.dtype)
            if name == "array":
                index = int(row.values[0, :, 0].argmax())
                print("Receptor", index, layout.directions[index], row.values[0, index].tolist())


if __name__ == "__main__":
    main()
