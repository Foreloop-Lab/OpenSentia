"""Short checks of host handoff, explicit permissions and sensor-clock identity."""

import unittest
from dataclasses import replace
from threading import Event

import numpy as np

from opensentia import (
    Actuator,
    Body,
    Connector,
    Observer,
    Scene,
    SentiaError,
    World,
    connect,
    inspect_exposure,
    inspect_views,
    rgb_frame,
)
from opensentia.connectors import exposure_poses


def scene():
    world = World(backend="reference", gravity=(0, 0, 0))
    world.add("marker", Body("sphere", (0, 1, 1.1), velocity_m_s=(0.2, 0, 0)))
    rig = Observer.head_eyes(resolution=(64, 48)).add_imu("imu")
    return Scene(world, observers={"pilot": rig}).run(device="cpu", inspection_capacity=4)


class Probe(Connector):
    id = "probe"
    modes = ("observe", "inspect", "interact")
    kinds = ("camera", "imu", "echo")

    def open(self, context):
        self.context = context
        self.seen = []

    def send(self, packet):
        self.seen.append((packet, packet.numpy()))


class ConnectorTests(unittest.TestCase):
    def test_slow_sink_and_selected_views(self):
        entered, release = Event(), Event()

        class Slow(Probe):
            def send(self, packet):
                entered.set()
                release.wait(3)
                super().send(packet)

        env, sink = scene(), Slow()
        with connect(
            sink, calibration=env.calibration, observer="pilot", views=("right_eye",)
        ) as c:
            self.assertTrue(c.wait_ready())
            self.assertEqual(set(sink.context.calibration["links"]), {"right_eye", "head"})
            self.assertEqual(set(sink.context.calibration["streams"]), {"rgb"})
            self.assertFalse(sink.context.actions)
            try:
                for i in range(3):
                    row = env.read()["rgb"]
                    self.assertTrue(c.publish(row))
                    if i == 0:
                        self.assertTrue(entered.wait(2))
                    env.advance(frames=1)
                self.assertEqual(c.stats()["replaced"], 1)
                before = env.snapshot()
            finally:
                release.set()
            self.assertTrue(c.flush())
            self.assertEqual(before, env.snapshot())
            self.assertEqual([p.key.end_tick for p, _ in sink.seen], [0, 1600])
            np.testing.assert_array_equal(sink.seen[-1][1], row.values[-1, 1:])
            self.assertFalse(sink.seen[-1][1].flags.writeable)
            with self.assertRaises(SentiaError):
                c.publish(replace(row, observer="nobody"))
            with self.assertRaises(SentiaError):
                sink.context.request_action({"head": [0, 0, 0]}, key=sink.seen[-1][0].key)
        self.assertFalse(c.publish(row))
        self.assertEqual(c.stats()["retained_bytes"], 0)

    def test_exposure_and_inspection_permissions(self):
        env, sink = scene(), Probe()
        first = rgb_frame(env.read()["rgb"])
        env.act(left_eye=[0.5, 0])
        env.advance(frames=1)
        last = rgb_frame(env.read()["rgb"])
        relative = exposure_poses(env, first)
        self.assertAlmostEqual(relative.positions_m[1][0], 0.064)
        self.assertNotEqual(relative.orientations, exposure_poses(env, last).orientations)
        rerender = inspect_exposure(env, first)
        host = inspect_views(env, exposure_tick=first)[0]
        with connect(sink, calibration=env.calibration, observer="pilot", allow_poses=True) as c:
            self.assertTrue(c.wait_ready())
            for frame, poses in (
                (last, relative),
                (first, exposure_poses(env, first, space="world")),
            ):
                with self.assertRaises(SentiaError):
                    c.publish(frame, poses=poses)
            with self.assertRaises(SentiaError):
                c.publish_inspection(host)
            self.assertTrue(c.publish(first, poses=relative) and c.flush())
            self.assertEqual(sink.seen[0][0].poses, relative)
        with connect(sink, calibration=env.calibration, observer="pilot", mode="inspect") as c:
            self.assertTrue(c.wait_ready())
            for view in (rerender, host):
                self.assertTrue(c.publish_inspection(view) and c.flush())
            self.assertEqual([p.source for p, _ in sink.seen], ["rerender", "host_view"])
            for packet, _ in sink.seen:
                self.assertEqual(packet.timing, (0, 0, None, None))
                self.assertEqual(packet.checked_at_tick, env.tick)
                self.assertIsNone(packet.read_tick)

    def test_selected_diagnostic_geometry(self):
        sink = Probe()
        with (
            scene() as env,
            connect(
                sink,
                calibration=env.calibration,
                observer="pilot",
                views=("right_eye",),
                mode="inspect",
            ) as link,
        ):
            self.assertTrue(link.wait_ready())
            frame = rgb_frame(env.read()["rgb"])
            for image in (frame, frame.select("right_eye"), frame.select("right_eye", "left_eye")):
                self.assertTrue(
                    link.publish_inspection(inspect_exposure(env, image)) and link.flush()
                )
                packet, pixels = sink.seen[-1]
                self.assertEqual(packet.poses.key, packet.key)
                self.assertAlmostEqual(packet.poses.positions_m[0][0], 0.032)
                np.testing.assert_array_equal(pixels, frame.numpy()[1:])
            other = Observer.stereo(resolution=(64, 48), baseline=0.1)
            host = inspect_views(env, [other])[0]
            self.assertTrue(link.publish_inspection(host) and link.flush())
            packet, pixels = sink.seen[-1]
            self.assertEqual(packet.poses.space, "world")
            self.assertEqual(packet.calibration["views"], ("right_eye",))
            self.assertAlmostEqual(packet.poses.positions_m[0][0], 0.05)
            np.testing.assert_array_equal(pixels, host["view"].rgb[1:])

    def test_force_copy_has_no_mount(self):
        scene = World(backend="reference").add("dot", Body("sphere", (0, 1, 1)))
        rig = Observer().add_echo("reply", "push")
        sink = Probe()
        with (
            Scene(scene, rig, actuators={"push": Actuator("dot", "force", 1, duration="10ms")}).run(
                device="cpu"
            ) as env,
            connect(sink, calibration=env.calibration, stream="reply") as link,
        ):
            self.assertTrue(link.wait_ready())
            env.act(push=[1, 0, 0])
            self.assertTrue(link.publish(env.read()["reply"]) and link.flush())
            self.assertEqual(sink.context.calibration["links"], {})
            self.assertEqual(sink.context.calibration["streams"]["reply"]["command"], "push")
            np.testing.assert_array_equal(sink.seen[-1][1], [1, 0, 0])

    def test_host_action_grant_and_expiry(self):
        env, sink = scene(), Probe()
        env.advance(frames=1)
        imu = env.read()["imu"]
        with connect(
            sink,
            calibration=env.calibration,
            observer="pilot",
            stream="imu",
            mode="interact",
            actions=("left_eye",),
        ) as c:
            self.assertTrue(c.wait_ready() and c.publish(imu) and c.flush())
            key = sink.seen[0][0].key
            request = sink.context.request_action
            with self.assertRaises(SentiaError):
                request({"right_eye": [0.2, 0]}, key=key)
            before = env.snapshot()
            for target, accepted in ((env.fork(), False), (env, True)):
                self.assertTrue(request({"left_eye": [0.2, 0]}, key=key))
                self.assertEqual(before, env.snapshot())
                self.assertEqual(c.apply_pending(target, max_age_ticks=0), accepted)
            self.assertNotEqual(before, env.snapshot())
            env.advance(frames=1)
            self.assertTrue(request({"left_eye": [0.2, 0]}, key=key))
            self.assertFalse(c.apply_pending(env, max_age_ticks=1))

    def test_worker_error_is_local(self):
        class Broken(Probe):
            def send(self, packet):
                raise OSError("Offline")

        env = scene()
        row = env.read()["rgb"]
        with connect(Broken(), calibration=env.calibration, observer="pilot") as c:
            self.assertTrue(c.wait_ready() and c.publish(row))
            self.assertFalse(c.flush())
            self.assertIsInstance(c.error, OSError)
            self.assertFalse(c.publish(row))
        env.advance(frames=1)
        self.assertEqual(env.tick, 800)
