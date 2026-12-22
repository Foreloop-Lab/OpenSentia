"""Regression cases for experiment ownership, routes and safe retry."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.perception import Gray
from opensentia import (
    Body,
    Connector,
    Observer,
    Recording,
    Scene,
    SentiaError,
    World,
    compare_rgb,
    connect,
    inspect_exposure,
    inspect_frame,
    rgb_frame,
)
from opensentia.plugins import Processor, processor


@processor("test.copy")
def passthrough(x):
    return x.copy()


class Sink(Connector):
    id = "probe"
    kinds = ("camera", "imu")

    def send(self, packet):
        self.sample = packet.numpy()


def world():
    return World(backend="reference", gravity=(0, 0, 0)).add(
        "ball", Body("sphere", (0, 1, 1.1), velocity_m_s=(0.13, 0, 0))
    )


class ContractTests(unittest.TestCase):
    def test_ownership_and_close(self):
        render = {"profile": "lit3d", "postprocess": {"exposure_ev": 0}}
        with Scene(world(), Observer.stereo(resolution=(64, 48)), render=render).run(
            device="cpu"
        ) as env:
            port = env.port()
            before = env.snapshot()
            render["postprocess"]["exposure_ev"] = 1
            env.manifest()["execution"]["deterministic"] = False
            env.execution["deterministic"] = False
            env.render["postprocess"]["exposure_ev"] = 2
            self.assertEqual(before, env.snapshot())
            with env.fork() as child:
                np.testing.assert_array_equal(
                    env.advance(frames=1).read()["rgb"].values,
                    child.advance(frames=1).read()["rgb"].values,
                )
        env.close()
        for method in (lambda: env.advance(steps=1), port.read, env.snapshot):
            with self.assertRaises(SentiaError):
                method()

    def test_echo_retry(self):
        rig = (
            Observer.head_eyes(resolution=(64, 48))
            .add_echo("echo", "left_eye", noise_std=0.1)
            .add_joint_sensor("eye_pos", "left_eye", frequency=60)
        )
        with Scene(world(), rig).run(device="cpu", capacity=1) as env:
            action = {"left_eye": [0.2, 0]}
            before = env.snapshot()
            with self.assertRaises(SentiaError) as exc:
                env.act(**action)
            self.assertEqual(exc.exception.details["code"], "BACKPRESSURE")
            self.assertEqual(env.snapshot(), before)
            env.read()
            env.act(**action)
            self.assertIn("echo", env.read())
            env.advance(frames=1)
            self.assertAlmostEqual(env.read()["eye_pos"].values[-1, 2], 0.2)

    def test_plugin_echo_retry(self):
        rig = (
            Observer.head_eyes(resolution=(64, 48))
            .add_echo("echo", "left_eye", noise_std=0.1)
            .use(passthrough, target="echo", name="copy")
            .export("rgb", "copy")
        )
        with Scene(world(), rig).run(device="cpu", capacity=1) as env:
            before = env.snapshot()
            action = {"left_eye": [0.2, 0]}
            with self.assertRaises(SentiaError) as exc:
                env.act(**action)
            self.assertEqual(exc.exception.details["code"], "BACKPRESSURE")
            self.assertEqual(env.snapshot(), before)
            env.read()
            env.act(**action)
            self.assertEqual(set(env.read()), {"copy"})

    def test_compiled_camera_provenance(self):
        options = dict(device="cpu")
        render = {"profile": "lit3d", "camera": {"radial": [0.03, 0]}}
        for transform in (Gray(), passthrough):
            rig = (
                Observer.stereo(resolution=(64, 48))
                .add_imu("imu")
                .use(transform, name="display")
                .export("display", "imu")
            )
            preview = rig.describe(world(), render=render, **options)
            self.assertEqual(preview["default_camera"], "display")
            self.assertNotIn("rgb", preview["streams"])
            with (
                Scene(world(), rig, render=render).run(inspection_capacity=3, **options) as env,
                TemporaryDirectory() as tmp,
            ):
                self.assertEqual(preview, env.plan().describe())
                path = Path(tmp) / "example.osr"
                with env.record(path):
                    streams = env.advance(frames=1).read()
                with connect(Sink(), calibration=env.calibration, stream="imu") as link:
                    self.assertTrue(
                        link.wait_ready() and link.publish(streams["imu"]) and link.flush()
                    )
                recorded = Recording(path)
                sample = recorded.rgb_at(800).select("right_eye")
                self.assertEqual(sample.binding, streams["display"].binding)
                self.assertEqual(
                    inspect_frame(recorded, sample)["provenance"],
                    inspect_frame(env, sample)["provenance"],
                )
                self.assertIn("distortion", preview["streams"]["display"])
                self.assertIn("optics", preview["streams"]["display"])
                self.assertTrue(compare_rgb(sample, inspect_exposure(env, sample))["identical"])

    def test_history_cannot_be_recreated_from_one_exposure(self):
        class Previous(Processor):
            id = "test.previous"
            stateful = True

            def run(self, values, context, state):
                previous = state.get("prior", values[0])
                state["prior"] = values[0].copy()
                return previous.copy()

        rig = Observer.stereo(resolution=(64, 48)).use(Previous(), name="previous")
        with Scene(world(), rig).run(device="cpu", inspection_capacity=2) as env:
            frame = rgb_frame(env.advance(frames=1).read()["previous"])
            self.assertEqual(
                inspect_frame(env, frame)["provenance"]["recompute"], "history_required"
            )
            with self.assertRaises(SentiaError) as exc:
                inspect_exposure(env, frame)
            self.assertEqual(exc.exception.details["code"], "RECOMPUTE_UNAVAILABLE")

    def test_first_packet_is_bound(self):
        def make(baseline):
            return Scene(world(), Observer.stereo(resolution=(64, 48), baseline=baseline)).run(
                device="cpu", inspection_capacity=1
            )

        with (
            make(0.064) as env,
            make(0.1) as other,
            connect(Sink(), calibration=env.port().calibration) as c,
        ):
            self.assertTrue(c.wait_ready())
            with self.assertRaises(SentiaError):
                c.publish(other.read()["rgb"])
            frame = rgb_frame(env.read()["rgb"]).select("right_eye", "left_eye")
            self.assertTrue(compare_rgb(frame, inspect_exposure(env, frame))["identical"])
            self.assertTrue(c.publish(frame) and c.flush())
        with self.assertRaises(SentiaError):
            Observer().add_imu("imu", resolution=(64, 48))
        with self.assertRaises(SentiaError):
            Observer.mono(vfov_deg=67, focal_px=(40, 40))
