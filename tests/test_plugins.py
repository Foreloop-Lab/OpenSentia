"""End-to-end coverage of plugin boundaries, delivery and restoration."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from groups import gpu

from examples.perception import Adapt, Gray, Spiral
from opensentia import Body, Devices, Observer, Recording, Scene, SentiaError, Session, World
from opensentia.devices import cuda, device_info
from opensentia.plugins import Encoder, Layout, Preset, Transducer, processor


def world(backend="reference"):
    return World(backend=backend, gravity=(0, 0, 0)).add(
        "ball", Body("sphere", (-0.04, 1, 1.1), velocity_m_s=(0.7, 0, 0))
    )


def chain():
    o = Observer.stereo(resolution=(65, 49))
    gray = o.pipeline().encode(Gray(), name="gray")
    gray.export()
    gray.branch().process(Adapt(), name="trace", processing_ticks=80).export()
    return o


@processor("test.identity")
def identity(x):
    return x


class ExtensionTests(unittest.TestCase):
    def test_history_authorization_and_identity(self):
        o = chain()
        env = Scene(world(), o).run(device="cpu")
        self.assertEqual(set(env.port().calibration["streams"]), {"gray", "trace"})
        self.assertEqual(len(env.manifest()["observers"]["default"]["flow"]["plan"]["nodes"]), 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.osr"
            with env.record(path):
                first = env.read()
                self.assertEqual(set(first), {"gray"})
                env.advance(frames=1)
                state = env.snapshot()
                live = env.advance(steps=2).read()
            self.assertEqual(Recording(path).verify()["samples"], {"gray": 2, "trace": 2})
            self.assertNotIn("example.adapt", str(Recording(path).calibration))
        np.testing.assert_array_equal(live["trace"].timing, [[0, 0, 80, 80], [800, 800, 880, 880]])
        with self.assertRaises(SentiaError):
            Session.restore(state)

        class Changed(Adapt):
            version = "99"

        with self.assertRaises(SentiaError):
            Session.restore(state, plugins=[Gray, Changed])
        restored = Session.restore(state, plugins=[Gray, Adapt])
        np.testing.assert_array_equal(
            restored.advance(steps=2).read()["trace"].values, live["trace"].values
        )
        restored.close()
        with self.assertRaises(SentiaError):
            restored.advance(frames=1)

    def test_join_and_multiple_outputs(self):
        class Pair(Encoder):
            id = "test.pair"

            def declare(self, inputs):
                scalar = Layout(
                    ("feature",), (1,), "float32", "code", "brightness", bounds=(0, 255)
                )
                return {"lo": scalar, "hi": scalar}

            def run(self, values, context, state):
                return {
                    k: np.array([v.mean()], "f4") for k, v in zip(("lo", "hi"), values, strict=True)
                }

        class PairPreset(Preset):
            id = "test.preset"

            def expand(self, pipeline):
                return pipeline.encode(
                    Pair(),
                    joint=True,
                    names={"lo": "a", "hi": "b"},
                    processing_ticks=80,
                    delay_ticks=40,
                )

        o = Observer().add_camera("left", resolution=(32, 32), delay="20ticks")
        o.add_camera("right", resolution=(48, 48), processing_ticks=60, delay="80ticks")
        o.use(PairPreset(), target=("left", "right"))
        e = Scene(world(), o).run(device="cpu")
        self.assertFalse(e.advance(steps=6).read())
        result = e.advance(steps=1).read()
        self.assertEqual(set(result), {"a", "b"})
        np.testing.assert_array_equal(result["a"].timing[0], [0, 0, 220, 260])
        with self.assertRaises(SentiaError):
            Scene(world(), o.configure("right", phase_ticks=40)).run(device="cpu")

    def test_sampling_and_shared_branch(self):
        class Light(Transducer):
            id = "test.light"
            accepts = (dict(semantic="light_response", color_space="linear"),)

            def run(self, values, context, state):
                return values[0]

        o = Observer.stereo(resolution=(80, 64))
        root = o.pipeline().sampling(Spiral(12), name="rays").process(Light(), name="linear")
        root.branch().process(identity, name="a").export()
        root.branch().process(identity, name="b").export()
        e = Scene(world(), o).run(device="cpu")
        self.assertFalse(e.manifest()["observers"]["default"]["frame_resources"])
        plan = e.manifest()["observers"]["default"]["flow"]
        self.assertEqual(plan["plan"]["sampling"]["rgb"]["rays"], 24)
        self.assertEqual(plan["timings"]["linear"]["submissions"], 1)
        signals = e.read()
        self.assertEqual(signals["a"].values.shape, (1, 2, 12, 3))
        np.testing.assert_array_equal(signals["a"].values, signals["b"].values)
        self.assertEqual(set(e.fork().advance(frames=1).read()), {"a", "b"})

    def test_rejects_invalid_graph_and_output(self):
        @processor("test.invalid")
        def invalid(x):
            return x.astype("f4")

        loop = Observer.mono()
        loop.pipeline("b").process(identity, name="a").process(identity, name="b").export()
        for o in (
            loop,
            Observer.mono().use(invalid),
            Observer.mono().use(Adapt()),
            Observer.mono().use(identity, target="missing"),
        ):
            with self.assertRaises(SentiaError):
                Scene(world(), o).run(device="cpu")
        group = Observer()
        for k in range(4):
            group.add_camera("view" + str(k), group="ring", resolution=(32, 32))
        e = Scene(world(), group.use(Gray(), target="ring")).run(device="cpu")
        self.assertEqual(e.read()["node1"].values.shape, (1, 4, 32, 32, 1))

    @gpu
    def test_device_policy(self):
        if not device_info()["available"]:
            self.skipTest("No wgpu adapter")
        opts = dict(output="numpy", devices=Devices(physics="cpu", rendering="gpu"))
        with self.assertRaises(SentiaError):
            Scene(world(), Observer.mono().use(identity)).run(**opts)
        e = Scene(world(), Observer.mono().use(identity, policy="mixed")).run(**opts)
        flow = e.manifest()["observers"]["default"]["flow"]["plan"]
        self.assertEqual(flow["nodes"][0]["transfers"][0]["source"], "gpu")
        self.assertEqual(e.read()["node1"].values.ndim, 4)

    @gpu
    def test_device_delivery_and_batch_state(self):
        if not find_spec("mujoco_warp"):
            self.skipTest("No CUDA physics")
        try:
            wp, _, _ = cuda()
        except SentiaError:
            self.skipTest("No matching CUDA adapter")
        spec = chain()
        w = world("mujoco")
        s = Scene(w, spec).run(device="gpu", output="numpy")
        b = Scene(w, spec).batch(2, output="dlpack")
        self.assertFalse(b.plugin_report()["plan"]["transfers"])
        lease = None
        for _ in range(2):
            signals = s.read()
            for row in b.drain():
                v = row["values"]
                self.assertEqual(row["worlds"], (0, 1))
                if lease is None:
                    lease = wp.from_dlpack(v.reshape((v.nbytes,)))
                    self.assertEqual(lease.ptr, v._owner.map())
                    first = lease.numpy().copy()
                np.testing.assert_array_equal(signals[row["stream"]].values[0], v.numpy()[0])
            s.advance(frames=1)
            b.advance(frames=1)
        np.testing.assert_array_equal(lease.numpy(), first)
        child = b.fork()
        for a, c in zip(b.advance(frames=1).drain(), child.advance(frames=1).drain(), strict=True):
            np.testing.assert_array_equal(a["values"].numpy(), c["values"].numpy())
        child.reset([1])
        rows = list(child.advance(frames=1).drain())
        self.assertEqual(rows[0]["worlds"], (0,))
        child.copy_world(0, [1])
        list(child.advance(frames=1).drain())
        for row in child.advance(frames=1).drain():
            np.testing.assert_array_equal(*row["values"].numpy())


if __name__ == "__main__":
    unittest.main()
