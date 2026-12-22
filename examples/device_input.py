"""Inspect a real stereo delivery with an explicitly selected consumer."""

import argparse

from opensentia import Devices, Observer, Scene, World


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("consumer", choices=("numpy", "device", "warp", "torch"))
    client = parser.parse_args().consumer
    output = "dlpack" if client in ("warp", "torch") else client
    world = World().add_sphere("ball", position=(0, 1, 1.1))
    with Scene(world, Observer.stereo(resolution=(96, 64))).run(
        output=output, devices=Devices(physics="cpu", rendering="gpu")
    ) as env:
        row = env.port().read()["rgb"]
        data = row.values
        print(row.eyes, data.shape, data.dtype, row.timing.tolist())
        if client == "torch":
            import torch

            view = torch.from_dlpack(data)
            assert view.is_cuda and tuple(view.shape) == data.shape
            # Reduce on device. Copy only the final scalar and keep both owners through completion.
            mean = view[-1, 0, ..., 0].float().mean()
            torch.cuda.synchronize(view.device)
            print(view.device, "Left mean red", mean.item())
        elif client == "warp":
            import warp as wp

            view = wp.from_dlpack(data, dtype=wp.types.vector(3, wp.uint8))
            assert tuple(view.shape) == data.shape[:-1]
            wp.synchronize_device(view.device)
            print(view.device, "RGB vector view", view.shape)
        else:
            # This explicit readback is only needed to inspect device output on the host.
            array = data.numpy() if output == "device" else data
            print("Left mean red", array[-1, 0, ..., 0].mean())


if __name__ == "__main__":
    main()
