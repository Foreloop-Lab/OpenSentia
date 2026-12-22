"""Public actions, time selection, target validation and paired delivery checks."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from groups import gpu

from opensentia import (
    Actuator,
    Drive,
    Joint,
    Observer,
    Recording,
    Scene,
    SentiaError,
    World,
    compare_signals,
)


def example(hz=1200, *, delay="5ms"):
    world = World(physics_hz=hz, gravity=np.zeros(3)).add_sphere(
        "ball", position=np.array([0, 1, 1.1]), radius=np.float32(0.05), mass_kg=np.float64(1)
    )
    rig = Observer.stereo(
        resolution=np.array([64, 48]),
        delay=delay,
        joint=Joint.rotation(("yaw",), drive=Drive(delay="1ms")),
        frequency=np.int32(60),
    )
    rig.add_joint_sensor("angle", "head", frequency=120).add_echo("command", "head")
    return Scene(
        world,
        rig,
        actuators={"push": Actuator("ball", "force", np.float32(2), "10ms", delay="5ms")},
    )


class ResearchAPI(unittest.TestCase):
    def test_action_units_numpy_and_limits(self):
        for hz in (1200, 2400):
            scene = example(np.int32(hz))
            plan = scene.validate(device="cpu")["plans"]["default"]
            self.assertEqual(plan["action_timing"]["push"]["active_steps"], hz // 100)
            with scene.run(device="cpu") as env:
                for bad in (True, np.float32(np.inf), np.array([1], dtype=object), np.ones((1, 1))):
                    with self.assertRaises(SentiaError):
                        env.act(head={"yaw": bad})
                env.act(push=np.array([1, 0, 0]), head={"yaw": np.float32(0.125)})
                self.assertEqual(env.read()["command"].values.item(), 0.125)
                env.advance(ms=20)
                self.assertAlmostEqual(env.engine.state("ball").velocity[0], 0.01)
        scene.actuators["push"] = Actuator("ball", "force", 1, "1ms")
        with self.assertRaises(SentiaError) as error:
            scene.validate(device="cpu")
        self.assertEqual(error.exception.details["code"], "TIMING_ERROR")
        with self.assertRaises(SentiaError):
            Observer.stereo(resolution=np.array([64.0, 48.0]))

    def test_deadline_windows_and_receipts(self):
        with TemporaryDirectory() as folder, example().run(device="cpu") as env:
            path = Path(folder) / "rows.osr"
            with env.record(path):
                env.advance(ms=200)
                a = env.read()
                self.assertEqual(a["rgb"].latest().exposure_end, 8800)
                self.assertEqual(a["rgb"].missing, 0)
                self.assertEqual(len(a["rgb"].window("50ms")), 3)
                self.assertIsNone(a["rgb"].between(9000, 9600))
                env.advance(ms=5)
                b = env.read()
                self.assertNotIn("rgb", b.until(9600))
                self.assertEqual(b["rgb"].between(9600, 9600).latest().arrival, 9840)
                self.assertIsNone(b["rgb"].between(9600, 9600, by="arrival"))
                self.assertFalse(a.until(9400, by="read"))
                self.assertTrue(a.until(9400))
                self.assertFalse(env.read())
            record = Recording(path)
            self.assertFalse(list(record.until(9400)))
            self.assertTrue(list(record.until(9400, by="release")))
            self.assertEqual(sum(len(x["rgb"]) for _, x in record.until(9600) if "rgb" in x), 12)
            self.assertTrue(compare_signals(record, Recording(path))["equal"])

    def test_target_and_definition_diff(self):
        s = example()
        with TemporaryDirectory() as tmp:
            other = Scene.load(s.save(Path(tmp) / "sample.yaml"))
        s.diff(other).require_only()
        other.world = other.world.change("ball", friction=(0.4, 0.005, 0.0001))
        s.diff(other).require_only("world.objects.ball.friction")
        other.observer.configure("rgb", delay="10ms")
        with self.assertRaises(SentiaError):
            s.diff(other).require_only("world.objects.ball.friction")
        report = s.validate(device="cpu", capacity=1, read_interval="100ms")
        self.assertFalse(report["checks"]["solver_initialized"])
        self.assertEqual(report["checks"]["warnings"][0]["code"], "QUEUE_PRESSURE_RISK")
        touch = Scene(
            World(backend="mujoco").add_box("table", position=(0, 0, 0)),
            Observer().add_touch("hand", "table", position_m=(0, 0, 0)),
        )
        with self.assertRaises(SentiaError) as error:
            touch.validate(target="batch", count=2)
        self.assertEqual(error.exception.details["code"], "UNSUPPORTED_BATCH")

    def test_signal_diff(self):
        with example().run(device="cpu") as env:
            values = env.advance(ms=50).read()
            angle = values["angle"]
            changed = angle.values.copy()
            changed[-1, 0] += 1e-5
            b = replace(angle, values=changed)
            result = compare_signals(angle, b)["streams"]["angle"]
            self.assertEqual(result["first_difference"]["exposure_end"], 2400)
            self.assertEqual(result["changed"], 1)
            self.assertTrue(compare_signals(angle, b, atol=2e-5)["equal"])
            self.assertFalse(compare_signals(values, {"angle": angle})["equal"])
            trimmed = angle.between(400, 2400)
            self.assertEqual(
                compare_signals(angle, trimmed)["streams"]["angle"]["missing_right"], 1
            )
            self.assertTrue(compare_signals(values, values)["equal"])

    @gpu
    def test_batch_plan_and_device_window(self):
        s = example()
        s.world = World(backend="mujoco").add_sphere("ball", position=(0, 1, 1))
        report = s.validate(target="batch", count=2)
        self.assertFalse(
            any(t["channel"] == "rgb" for t in report["checks"]["queues"]["default"]["transfers"])
        )
        with s.batch(2) as env:
            self.assertEqual(env.plan().digest, report["plans"]["default"]["digest"])
            env.act(head=[{"yaw": np.float32(0.25)}, {"yaw": np.float32(-0.25)}])
            replies = next(x for x in env.drain() if x["stream"] == "command")
            np.testing.assert_array_equal(replies["values"].numpy().ravel(), [0.25, -0.25])
        with s.run(device="gpu", output="device") as session:
            rgb = session.advance(ms=50).read()["rgb"]
            short = rgb.window("20ms")
            self.assertEqual(len(short), 2)
            with self.assertRaises(SentiaError):
                compare_signals(short, short)
            self.assertTrue(compare_signals(short, short, readback=True)["equal"])
