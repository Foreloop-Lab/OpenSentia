"""Three independent extensions using only the public OpenSentia and NumPy APIs."""

import argparse

import numpy as np

from opensentia import Devices, Observer, Scene, World
from opensentia.plugins import WGSL, Encoder, Processor, ReceptorArray, Sampling


class Gray(Encoder):
    """Convert sRGB codes to grayscale codes using integer arithmetic."""

    id = "example.gray"
    accepts = (dict(semantic="rgb", color_space="sRGB", dtype="uint8", axes=("y", "x", "channel")),)

    def declare(self, inputs):
        x = inputs[0]
        return x.with_changes(shape=(*x.shape[:-1], 1), semantic="gray")

    def run(self, values, context, state):
        v = values[0].astype(np.uint16)
        return (((v @ np.array([54, 183, 19], np.uint16) + 128) >> 8).astype("u1"))[..., None]

    def wgsl(self, inputs):
        return WGSL("""
fn evaluate(i:u32)->u32{
    let j=3u*i;
    return (54u*input0(j)+183u*input0(j+1u)+19u*input0(j+2u)+128u)>>8u;
}
""")


class Adapt(Processor):
    """An exponential trace of code values, with separate histories per eye."""

    id = "example.adapt"
    stateful = True
    accepts = (dict(semantic="gray", dtype="uint8", color_space="sRGB"),)

    def __init__(self, alpha=0.25):
        if not 0 < alpha <= 1:
            raise ValueError("Use a response fraction in (0, 1].")
        super().__init__(alpha=alpha)

    def declare(self, inputs):
        return inputs[0].with_changes(
            dtype="float32",
            unit="relative code",
            semantic="temporal_mean",
            color_space="none",
            bounds=(0, 1),
        )

    def run(self, values, context, state):
        x = values[0].astype("f4") / 255
        old = state.get("mean", x)
        state["mean"] = old + self.config["alpha"] * (x - old)
        return state["mean"]

    def wgsl(self, inputs):
        return WGSL(
            """
fn evaluate(i:u32)->f32{
    let x=f32(input0(i))/255.;
    if !has_previous(){return x;}
    let old=previous(i);
    return old+parameter(0u)*(x-old);
}
""",
            (self.config["alpha"],),
        )


class Spiral(Sampling):
    """A mathematical spiral in the authorized image plane."""

    id = "example.spiral"

    def __init__(self, count=128):
        if type(count) is not int or not 1 <= count <= 65536:
            raise ValueError("Request 1 to 65536 directions.")
        super().__init__(count=count)

    def plan(self, camera):
        w, h = camera.calibration["size_px"]
        fx, fy, cx, cy = camera.calibration["intrinsics"][0]
        n = self.config["count"]
        i = np.arange(n)
        t = i * np.pi * (3 - np.sqrt(5))
        r = 0.44 * (i + 0.5) / n
        x = (w * (0.5 + r * np.cos(t)) - cx) / fx
        z = (cy - h * (0.5 + r * np.sin(t))) / fy
        return ReceptorArray(np.stack([x, np.ones(n), z], axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    world = World().add_sphere("ball", position=(-0.1, 1, 1.1), velocity_m_s=(0.7, 0, 0))
    obs = Observer.stereo(resolution=(96, 64))
    gray = obs.pipeline().encode(Gray(), name="gray")
    gray.export()
    gray.branch().process(Adapt(), name="trace", processing_ticks=40).export()
    sparse = Observer.stereo(resolution=(96, 64)).use(Spiral(), name="rays")
    for o in (obs, sparse):
        with Scene(world, o).run(
            output="numpy", devices=Devices(physics="cpu", rendering=args.device)
        ) as env:
            env.advance(frames=2)
            signals = env.read()
            print(
                {
                    k: (s.values.shape, str(s.values.dtype), s.timing[-1].tolist())
                    for k, s in signals.items()
                }
            )
            if o is obs:
                with env.fork() as branch:
                    first = env.advance(frames=1).read()["trace"]
                    replay = branch.advance(frames=1).read()["trace"]
                    np.testing.assert_array_equal(first.values, replay.values)
                    np.testing.assert_array_equal(first.timing, replay.timing)
                    print("Restored adaptation history and pending output agree.")


if __name__ == "__main__":
    main()
