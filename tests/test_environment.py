"""Focused checks of sensor delivery, physical inputs and local resources."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from groups import gpu

from opensentia import (
    Actuator,
    Body,
    Devices,
    MeshAsset,
    Observer,
    Port,
    Recording,
    Scene,
    SentiaError,
    World,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def scene():
    return World(backend="reference", gravity=(0, 0, 0)).add(
        "ball", Body("sphere", (0, 1, 1.1), mass_kg=1)
    )


class EnvironmentTests(unittest.TestCase):
    def test_port_arrival_boundary(self):
        rig = Observer.head_eyes(resolution=(64, 48), delay="80ticks")
        with Scene(scene(), rig).run(device="cpu", mode="buffer") as env:
            port: Port = env.port()
            port.act(left_eye={"pitch": 0.0, "yaw": 0.2})
            env.advance(steps=1)
            self.assertFalse(port.read())
            env.advance(steps=1)
            rows = port.read(since=None)
            end = rows.cursor
            self.assertEqual(rows["rgb"].read_tick, 80)
            self.assertEqual(rows["rgb"].timing.tolist(), [[0, 0, 0, 80]])
            self.assertFalse(port.read())
            again = port.read(since=port.oldest_cursor())
            cursor = again.cursor
            self.assertEqual(cursor, end)
            np.testing.assert_array_equal(again["rgb"].values, rows["rgb"].values)

    def test_delay_and_branch(self):
        env = Scene(
            scene(), observer=Observer.stereo(resolution=(64, 48), delay="80ticks", noise_std=1)
        ).run(device="cpu")
        port = env.port()
        empty = port.read()
        cursor = empty.cursor
        self.assertFalse(empty)
        env.advance(steps=1)
        other = env.fork()
        with self.assertRaises(SentiaError):
            other.read(since=cursor)
        frame = env.advance(steps=1).read(since=cursor)["rgb"]
        np.testing.assert_array_equal(frame.timing, [[0, 0, 0, 80]])
        np.testing.assert_array_equal(frame.values, other.advance(steps=1).read()["rgb"].values)
        self.assertEqual(frame.values.shape, (1, 2, 48, 64, 3))
        self.assertFalse(frame.values.flags.writeable)
        self.assertEqual(env.stats()["retained_bytes"], 0)

    def test_commands_replace_active_force(self):
        env = Scene(
            scene(),
            observer=Observer().add_echo("push_copy", "push"),
            actuators={"push": Actuator("ball", "force", 2, duration="400ticks", delay="40ticks")},
        ).run(device="cpu")
        port = env.port()
        self.assertNotIn("body", port.actions["push"])
        with self.assertRaises(SentiaError):
            port.act(push=(3, 0, 0))
        port.act(push=(2, 0, 0))
        env.advance(steps=1)
        self.assertEqual(env.engine.state("ball").velocity[0], 0)
        port.act(push=(2, 0, 0))
        env.advance(steps=2)
        self.assertAlmostEqual(env.engine.state("ball").velocity[0], 4 / 1200)
        self.assertEqual(len(port.read()["push_copy"].values), 2)

    def test_explicit_overflow(self):
        env = Scene(scene()).run(device="cpu", capacity=1)
        with self.assertRaises(SentiaError) as caught:
            env.advance(steps=1)
        self.assertEqual(caught.exception.details["code"], "BACKPRESSURE")
        self.assertEqual(env.tick, 0)
        env = Scene(scene()).run(device="cpu", capacity=1, overflow="drop")
        env.advance(frames=1)
        with self.assertRaises(SentiaError):
            env.read()
        self.assertEqual(env.stats()["dropped_batches"], 1)
        self.assertEqual(env.read(since=env.oldest_cursor())["rgb"].timing[0, 3], 800)

    def test_recording(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "capture.osr"
            env = Scene.load(EXAMPLES.parent / "src/opensentia/demos/flight.yaml").run(device="cpu")
            with env.record(path):
                env.advance(frames=2)
            self.assertEqual(Recording(path).verify()["samples"], {"rgb": 2})
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(SentiaError):
                Recording(path).verify()

    def test_local_mesh(self):
        bridge = MeshAsset.load(EXAMPLES / "assets/bridge.obj")
        self.assertEqual(bridge.manifest["triangles"], 36)
        moment = bridge.mass_properties(mass_kg=0.29)
        self.assertAlmostEqual(moment["volume_m3"], 0.001536)
        self.assertAlmostEqual(moment["center_of_mass_m"][2], 1 / 48)
        np.testing.assert_allclose(np.ptp(bridge.vertices, axis=0), [0.28, 0.08, 0.14])
        with TemporaryDirectory() as folder:
            obj = Path(folder) / "unsafe.obj"
            obj.write_text("mtllib ../external.mtl\n", encoding="utf-8")
            with self.assertRaises(SentiaError):
                MeshAsset.load(obj)

    @unittest.skipUnless(find_spec("mujoco"), "Requires physics extra")
    def test_compound_body(self):
        from opensentia.inspection import physics

        env = Scene.load(EXAMPLES / "bridge.yaml").run(device="cpu")
        env.advance(steps=72)
        info = physics(env)
        self.assertAlmostEqual(info["bodies"]["gate"]["mass_kg"], 0.29)
        self.assertTrue(info["contacts"])
        self.assertLess(info["bodies"]["gate"]["max_boundary_difference_m"], 1e-6)

    def test_same_tick_inspection(self):
        from opensentia import Trajectory, inspect_views, inspect_visibility

        world = scene().add(
            "bar",
            Body(
                "box",
                (0, 0.5, 1.1),
                mobility="fixed",
                parameters={"width_m": 0.12, "height_m": 0.24, "depth_m": 0.05},
            ),
        )
        env = Scene(
            world, Observer.stereo(trajectory=Trajectory((0, 800), ((0, 0, 1.1), (0.25, 0, 1.1))))
        ).run(device="cpu")
        self.assertEqual(
            [v["status"] for v in inspect_visibility(env, "ball")["eyes"]], ["occluded"] * 2
        )
        env.advance(frames=1)
        state = env.snapshot()
        views = inspect_views(env, (None, Observer.stereo(position_m=(2, 0, 1.1))))
        np.testing.assert_allclose(
            np.mean([p["position"] for p in views[0]["poses"]], axis=0), [0.25, 0, 1.1]
        )
        self.assertEqual(inspect_visibility(env, "ball")["eyes"][0]["status"], "visible")
        self.assertEqual(
            inspect_visibility(env, "ball", Observer.stereo(position_m=(2, 0, 1.1)))["eyes"][0][
                "status"
            ],
            "out_of_view",
        )
        self.assertEqual(state["sha256"], env.snapshot()["sha256"])
        self.assertFalse(hasattr(env.port(), "engine"))

    @gpu
    def test_device_delivery(self):
        from opensentia.devices import device_info

        if not device_info()["available"]:
            self.skipTest("Hardware adapter unavailable")
        env = Scene(
            scene(),
            Observer.stereo(delay="80ticks", resolution=(64, 48)),
            render={"profile": "lit3d", "camera": {"shutter_ticks": 40, "time_samples": 2}},
        ).run(output="device", devices=Devices(physics="cpu", rendering="gpu"))
        self.assertFalse(env.read())
        env.advance(frames=1)
        fork = env.fork()
        a = env.advance(steps=2).read()["rgb"]
        b = fork.advance(steps=2).read()["rgb"]
        np.testing.assert_array_equal(a.timing, [[0, 0, 0, 80], [760, 800, 800, 880]])
        np.testing.assert_array_equal(a.values.numpy(), b.values.numpy())
        self.assertEqual(a.values.shape, (2, 2, 48, 64, 3))

    @gpu
    def test_soft_shadow_tracks_subtexel_position(self):
        from opensentia.devices import device_info

        if not device_info()["available"]:
            self.skipTest("Hardware adapter unavailable")

        # A 45-degree light casts a straight shadow to x=0.21 m on the floor.
        # At this magnification one shadow texel spans about 10 camera pixels.
        world = World(backend="reference").add(
            "block",
            Body(
                "box",
                (0, 1.4, 0.08),
                mobility="fixed",
                parameters={"width_m": 0.1, "depth_m": 0.16, "height_m": 0.16},
            ),
        )
        sensor = Observer.mono(
            position_m=(0, 1.4, 0.6), resolution=(192, 96), yaw_pitch_roll_rad=(0, -np.pi / 2, 0)
        )
        render = dict(
            profile="lit3d",
            projection="orthographic",
            ortho_width_m=0.6,
            lighting=[dict(kind="directional", direction=[-1, 0, 1], power=4)],
            shadows="soft",
            raster=dict(shadow_resolution=256, pcf_radius=1),
        )
        env = Scene(world, sensor, render=render).run(
            output="numpy", devices=Devices(physics="cpu", rendering="gpu")
        )
        row = env.port().read()["rgb"].values[0, 48, 128:, 1].astype(int)
        contrast = row[-1] - row[0]
        self.assertGreater(contrast, 40)
        self.assertGreater(len(np.unique(row)), 10)
        self.assertLess(np.abs(np.diff(row)).max(), contrast / 5)

    @gpu
    def test_lit_crease_and_cast_shadow(self):
        from opensentia.devices import device_info

        if not device_info()["available"]:
            self.skipTest("Hardware adapter unavailable")
        world = World(backend="reference").add(
            "block",
            Body(
                "box",
                (0, 0.34, 0.046),
                mobility="fixed",
                parameters={"width_m": 0.068, "depth_m": 0.03, "height_m": 0.092},
            ),
        )
        sensor = Observer.stereo(
            resolution=(192, 144),
            position_m=(0, 0.02, 0.24),
            yaw_pitch_roll_rad=(0, -0.39, 0),
            vfov_deg=46.4,
        )

        def capture(mode):
            render = dict(
                profile="realtime",
                shadows=mode,
                raster=dict(shadow_resolution=1024),
                lighting=[dict(kind="directional", direction=[-0.54, -0.64, 0.91], power=3.55)],
            )
            env = Scene(world, sensor, render=render).run(
                output="numpy", devices=Devices(physics="cpu", rendering="gpu")
            )
            base = [env.camera().project((0, 0.325, 0), i) for i in range(2)]
            return env.port().read()["rgb"].values[0].astype(int), np.rint(base).astype(int)

        # Both faces meeting at the front crease see the light. The block
        # still occludes the floor behind it toward positive X and Y.
        reference, base = capture("off")
        for mode in ("hard", "soft"):
            image, _ = capture(mode)
            for eye, (x, y) in enumerate(base):
                with self.subTest(mode=mode, eye=eye):
                    loss = reference[eye] - image[eye]
                    self.assertLessEqual(abs(loss[y - 6 : y + 6, x - 8 : x + 8]).max(), 1)
                    self.assertGreater(loss[y - 20 : y, x + 18 : x + 45].max(), 40)
