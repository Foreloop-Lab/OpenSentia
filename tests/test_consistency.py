"""Small regressions for causal movement, immutable delivery and host-only identity."""

import math
import unittest
import warnings

import numpy as np

from opensentia import Body, Drive, Joint, Observer, Scene, SentiaError, Session, World, ticks
from opensentia.plugins import processor
from opensentia.rendering.config import capabilities


def world():
    return World(backend="reference", gravity=(0, 0, 0)).add("ball", Body("sphere", (0, 1, 1.1)))


def transform(divisor, offset=0, bias=0):
    @processor("test.scale")
    def scale(x, shift=offset, *, level=bias):
        return (x // divisor + shift + level).astype("uint8")

    return scale


class ConsistencyTests(unittest.TestCase):
    def test_passive_sampling_and_limit_reversal(self):
        joint = Joint.rotation(
            ("yaw",),
            velocity=(2.0,),
            limits=((-1.0, 0.001),),
            drive=Drive(max_speed=3, max_acceleration=240),
        )
        rig = Observer.stereo(resolution=(128, 96), joint=joint).add_joint_sensor(
            "sense", "head", frequency=60
        )
        samples = []
        for count, imu in ((20, False), (1, False), (20, True)):
            config = rig.copy()
            if imu:
                config.add_imu("imu", frame="head", frequency=240)
            with Scene(world(), config).run(device="cpu") as env:
                env.read()
                env.act(head=[-2.0])
                for _ in range(20 // count):
                    env.advance(steps=count)
                samples.append(env.read())
        hit = (2 - math.sqrt(4 - 2 * 240 * 0.001)) / 240
        expected = 0.001 - 2 * (1 / 60 - hit) + 2 / 240
        np.testing.assert_allclose(samples[0]["sense"].values[-1], [expected, -2.0])
        for row in samples[1:]:
            for key in ("rgb", "sense"):
                np.testing.assert_array_equal(row[key].values, samples[0][key].values)

    def test_buffer_and_pending_branches(self):
        for delay in (0, 80):
            rig = Observer.stereo(resolution=(64, 48), delay=ticks(delay))
            with Scene(world(), rig).run(device="cpu", mode="buffer") as env:
                snapshot = env.snapshot()
                with env.fork() as child, Session.restore(snapshot) as restored:
                    for branch in (env, child, restored):
                        branch.advance(steps=delay // 40)
                        origin = branch.oldest_cursor()
                        port = branch.port()
                        row = port.read(since=origin)["rgb"]
                        before = branch.snapshot()
                        values, timing = row.values.copy(), row.timing.copy()
                        for array in (row.values, row.timing):
                            with self.assertRaises(ValueError):
                                array.setflags(write=True)
                            self.assertIsInstance(array.base, bytes)
                        # Exercise the in-place setters while NumPy still supports them.
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore",
                                "Setting the (shape|dtype) on a NumPy array",
                                DeprecationWarning,
                            )
                            row.values.shape = (1, 2, 64, 48, 3)
                            row.values.dtype = "i1"
                            row.timing.shape = (4,)
                            row.timing.dtype = "u8"
                        again = port.read(since=origin)["rgb"]
                        self.assertEqual(
                            tuple(port.calibration["streams"]["rgb"]["shape"]),
                            again.values.shape[1:],
                        )
                        for old, new, expected in (
                            (row.values, again.values, values),
                            (row.timing, again.timing, timing),
                        ):
                            self.assertTrue(np.shares_memory(old, new))
                            self.assertEqual(new.dtype, expected.dtype)
                            np.testing.assert_array_equal(new, expected)
                        self.assertEqual(before, branch.snapshot())
                with env.fork() as later, Session.restore(env.snapshot()) as saved:
                    self.assertEqual(env.snapshot(), later.snapshot())
                    self.assertEqual(env.snapshot(), saved.snapshot())

    def test_function_identity(self):
        def rig(op):
            return Observer.stereo(resolution=(64, 48)).use(op, name="filtered")

        with Scene(world(), rig(transform(1))).run(device="cpu") as env:
            snapshot = env.snapshot()
            for changed in (transform(2), transform(1, 1), transform(1, 0, 1)):
                with self.assertRaises(SentiaError) as err:
                    Session.restore(snapshot, plugins=[changed])
                self.assertEqual(err.exception.details["code"], "PLUGIN_MISMATCH")
            with Session.restore(snapshot, plugins=[transform(1)]) as branch:
                self.assertEqual(branch.plan().digest, env.plan().digest)
            with self.assertRaises(SentiaError):
                rig(transform([1])).describe(world(), device="cpu")

    def test_same_id_distinct_implementations(self):
        a, b = transform(1), transform(2)

        def stereo():
            return Observer.stereo(resolution=(64, 48))

        paired = stereo().use(a, name="g1").use(b, name="g2")
        for rigs in (
            {"single": paired},
            {"one": stereo().use(a, name="g1"), "two": stereo().use(b, name="g2")},
        ):
            with Scene(world(), observers=rigs).run(device="cpu") as env:
                for name in rigs:
                    env.port(name).read()
                state = env.snapshot()
                with self.assertRaises(SentiaError) as missing:
                    Session.restore(state, plugins=[a])
                self.assertEqual(missing.exception.details["code"], "PLUGIN_MISMATCH")
                with env.fork() as child, Session.restore(state, plugins=[b, a]) as restored:
                    results = []
                    for branch in (env, child, restored):
                        branch.advance(frames=1)
                        results.append(
                            {
                                k: v.values
                                for name in rigs
                                for k, v in branch.port(name).read().items()
                            }
                        )
                    self.assertFalse(np.array_equal(results[0]["g1"], results[0]["g2"]))
                    for other in results[1:]:
                        for key, values in results[0].items():
                            np.testing.assert_array_equal(other[key], values)
        short = paired.to_dict()
        short["flow"]["nodes"][0]["plugin"] = a.id
        with self.assertRaises(SentiaError) as ambiguous:
            Observer.parse(short, plugins=[a, b])
        self.assertEqual(ambiguous.exception.details["code"], "PLUGIN_AMBIGUOUS")

    def test_ordered_delivery_snapshot(self):
        for delay in (0, 80):
            rig = Observer()
            for name, x in (("z", 0), ("a", 0.25)):
                rig.add_camera(
                    name, position_m=(x, 0, 1.1), resolution=(64, 48), delay=ticks(delay)
                )
            with Scene(world(), rig).run(device="cpu") as env:
                state = env.snapshot()
                with Session.restore(state) as restored:
                    self.assertEqual(state, restored.snapshot())
                    for steps in (delay // 40, 20, 20):
                        a, b = (branch.advance(steps=steps).read() for branch in (env, restored))
                        self.assertEqual(tuple(a), ("z", "a"))
                        self.assertEqual(tuple(a), tuple(b))
                        for key in a:
                            np.testing.assert_array_equal(a[key].values, b[key].values)
                            np.testing.assert_array_equal(a[key].timing, b[key].timing)
                        self.assertEqual(env.snapshot(), restored.snapshot())

    def test_private_definition_and_capabilities(self):
        rig = Observer.stereo(resolution=(64, 48))
        moved = rig.copy().configure("head", position_m=(1, 0, 1.1))
        with (
            Scene(world(), rig).run(device="cpu") as a,
            Scene(world(), moved).run(device="cpu") as b,
        ):
            self.assertEqual(a.port().calibration, b.port().calibration)
            self.assertNotEqual(a.definition_id, b.definition_id)
            self.assertNotEqual(a.plan().digest, b.plan().digest)
            self.assertNotIn("host", a.port().calibration)
            self.assertNotIn(a.plan().definition_id, str(a.port().calibration))
            self.assertEqual(a.plan().describe(), rig.describe(world(), device="cpu"))
        report = capabilities()
        report["profiles"]["pbr"].clear()
        report["defaults"]["sampling"]["spp"] = 99
        fresh = capabilities()
        self.assertEqual(fresh["profiles"]["pbr"]["integrator"], "pbr")
        self.assertEqual(fresh["defaults"]["sampling"]["spp"], 1)
