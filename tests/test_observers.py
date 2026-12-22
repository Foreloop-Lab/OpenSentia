"""Independent stereo motion, causal delivery and trusted inspection."""

import gc
import unittest
from importlib.util import find_spec

import numpy as np
from groups import gpu

from opensentia import (
    Batch,
    Body,
    Devices,
    Drive,
    Joint,
    Observer,
    ReceptorArray,
    Scene,
    SentiaError,
    Trajectory,
    World,
    compare_rgb,
    inspect_exposure,
    inspect_views,
    inspect_visibility,
    rgb_frame,
    ticks,
)
from opensentia.devices import DeviceArray, cuda


def world(backend):
    return World(backend=backend, gravity=(0, 0, 0)).add(
        "ball", Body("sphere", (0, 1, 1.1), parameters={"radius_m": 0.09}, mass_kg=0.12)
    )


class TrajectoryTests(unittest.TestCase):
    def test_incoming_rates_at_keyframes(self):
        path = Trajectory(
            (0, 480, 960),
            ((0, 0, 1), (0.01, 0, 1), (0.01, 0, 1)),
            ((0, 0, 0), (0.02, 0, 0), (0, 0, 0)),
        )
        np.testing.assert_array_equal(path.sample(0)[1], np.zeros(6))
        pose, rates = path.sample(480)
        np.testing.assert_array_equal(pose, [0.01, 0, 1, 0.02, 0, 0])
        np.testing.assert_allclose(rates, [1, 0, 0, 2, 0, 0])
        np.testing.assert_allclose(path.sample(960)[1], [0, 0, 0, -2, 0, 0])
        np.testing.assert_array_equal(path.sample(961)[1], np.zeros(6))

    def test_imu_changes_only_after_shared_motion(self):
        for sign in (-1, 1):
            path = Trajectory(
                (0, 400, 800),
                ((0, 0, 1), (0.01, 0, 1), (0.02, 0, 1 + sign * 0.005)),
            )
            spec = Observer().add_imu("imu", frequency=240, delay="40ticks", trajectory=path)
            env = Scene(world("reference"), spec).run(device="cpu")
            env.advance(steps=10)
            child = env.fork()
            samples = env.advance(steps=16).read()["imu"]
            replay = child.advance(steps=16).read()["imu"]
            np.testing.assert_array_equal(samples.timing, replay.timing)
            np.testing.assert_array_equal(samples.values, replay.values)
            np.testing.assert_array_equal(samples.timing[:, 1], [200, 400, 600, 800, 1000])
            np.testing.assert_array_equal(samples.timing[:, 3], samples.timing[:, 1] + 40)
            # Uniform start, then a vertical speed change and finally a stop.
            expected = np.zeros((5, 6))
            expected[2, 2] = sign * 144
            expected[4, :3] = [-288, 0, -sign * 144]
            np.testing.assert_allclose(samples.values, expected)


class InspectionTests(unittest.TestCase):
    def test_causal_replay_and_expiry(self):
        spec = Observer.stereo(
            resolution=(64, 48), processing_ticks=40, delay="80ticks", noise_std=2
        )
        path = Trajectory((0, 1600), ((0, 0, 1.1), (0.2, 0, 1.1)))
        env = Scene(
            world("reference"),
            spec.configure("head", trajectory=path),
            render={
                "profile": "lit3d",
                "camera": {"shutter_ticks": 40, "temporal_aa": 0.3, "auto_exposure": True},
            },
        ).run(device="cpu", inspection_capacity=2)
        port = env.port()
        self.assertFalse(port.read())
        env.advance(frames=1).advance(steps=4)
        rgb = port.read()["rgb"]
        before = env.snapshot()["sha256"]
        replay = inspect_exposure(env, 800)
        report = compare_rgb(rgb, replay)
        self.assertTrue(report["identical"] and report["same_interval"])
        self.assertEqual(
            report["left"],
            dict(
                source="delivered",
                start_tick=760,
                end_tick=800,
                completion_tick=840,
                arrival_tick=920,
                read_tick=960,
                branch_id=env.branch_id,
                world=0,
                generation=0,
            ),
        )
        self.assertEqual(report, compare_rgb(rgb_frame(rgb), replay))
        self.assertEqual(report["right"]["checked_at_tick"], 960)
        quiet = inspect_exposure(env, 800, disable=["noise"])
        diff = compare_rgb(rgb, quiet, difference=True)
        self.assertFalse(diff["identical"])
        self.assertEqual(diff["difference"].shape, (2, 48, 64, 3))
        self.assertFalse(compare_rgb(rgb, rgb, left_index=0)["same_interval"])
        views = inspect_views(env, (None, spec), exposure_tick=rgb.timing[-1, 1])
        self.assertAlmostEqual(views[0]["poses"][0]["position"][0], 0.1 - 0.032)
        self.assertEqual(views[1]["tick"], 800)
        self.assertEqual(inspect_visibility(env, "ball", exposure_tick=800)["tick"], 800)
        self.assertEqual(before, env.snapshot()["sha256"])
        child = env.fork()
        env.advance(frames=1)
        self.assertTrue(compare_rgb(rgb, inspect_exposure(child, 0), left_index=0)["identical"])
        with self.assertRaises(SentiaError) as missing:
            inspect_views(env, exposure_tick=0)
        self.assertEqual(missing.exception.details["code"], "EXPOSURE_UNAVAILABLE")
        with self.assertRaises(SentiaError):
            inspect_exposure(env, 2400)
        self.assertFalse(hasattr(port, "_inspection"))
        self.assertTrue(
            compare_rgb(env.read()["rgb"], child.advance(frames=1).read()["rgb"])["identical"]
        )

    @gpu
    def test_hidden_shadow(self):
        from opensentia.devices import device_info

        if not device_info()["available"]:
            self.skipTest("Hardware adapter unavailable")
        received, controls = [], []
        for y in (1.29, 1.41):
            scene = World(backend="reference", floor_z_m=0, gravity=(0, 0, 0))
            scene.add("ball", Body("sphere", (0, y, 0.12), parameters={"radius_m": 0.06}))
            scene.add(
                "screen",
                Body(
                    "box",
                    (0, 0.95, 0.15),
                    mobility="fixed",
                    parameters={"width_m": 0.14, "depth_m": 0.035, "height_m": 0.3},
                ),
            )
            env = Scene(
                scene,
                Observer.stereo(position_m=(0, 0, 0.23), resolution=(160, 120), vfov_deg=44),
                render="realtime",
            ).run(inspection_capacity=1, devices=Devices(physics="cpu", rendering="gpu"))
            received.append(env.read()["rgb"])
            self.assertTrue(
                all(e["status"] == "occluded" for e in inspect_visibility(env, "ball")["eyes"])
            )
            controls.append(inspect_exposure(env, 0, disable=["shadows"]))
        self.assertFalse(compare_rgb(*received)["identical"])
        self.assertTrue(compare_rgb(*controls)["identical"])


@gpu
class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not find_spec("mujoco_warp"):
            raise unittest.SkipTest("MuJoCo Warp unavailable")
        try:
            cuda()
        except SentiaError as exc:
            raise unittest.SkipTest("No matching CUDA adapter") from exc

    def test_partial_reads_and_echo_capacity(self):
        rig = Observer.head_eyes(resolution=(64, 48)).add_echo("echo", "left_eye")
        with Scene(world("mujoco"), rig).batch(2, output="numpy", capacity=1) as b:
            command = {"left_eye": [[0.2, 0]]}
            row = b.read([1])
            self.assertEqual(row["worlds"], (1,))
            self.assertTrue(compare_rgb(row, rgb_frame(row, world=1))["identical"])
            unbound = dict(row)
            del unbound["bindings"]
            with self.assertRaises(SentiaError):
                rgb_frame(unbound, world=1)
            with self.assertRaises(SentiaError):
                compare_rgb(row, unbound)
            before = b.snapshot()
            with self.assertRaises(SentiaError):
                b.act(worlds=[0], **command)
            self.assertEqual(b.snapshot(), before)
            self.assertEqual(b.read()["worlds"], (0,))
            b.act(worlds=[0], **command)
            self.assertEqual(b.read()["stream"], "echo")
            b.advance(steps=1)
            self.assertEqual(b.world_ticks, (40, 40))
        with self.assertRaises(SentiaError):
            b.advance(frames=1)

    def test_in_flight_capacity_and_row_plans(self):
        from examples.perception import Gray

        for plugin in (False, True):
            rig = Observer.stereo(resolution=(64, 48), delay=ticks(800 if plugin else 1600))
            if plugin:
                rig.use(Gray(), name="gray", processing_ticks=400, delay_ticks=400)
            moved = rig.copy().configure("head", position_m=(0.12, 0, 1.1))
            with Scene(world("mujoco")).batch(
                2, capacity=1, output="numpy", rigs=[rig, moved]
            ) as b:
                first, second = b.plan(0), b.plan(1)
                self.assertNotEqual(first.definition_id, second.definition_id)
                b.advance(frames=1)
                self.assertFalse(b.read())
                b.advance(frames=1)
                with self.assertRaises(SentiaError) as err:
                    b.advance(steps=1)
                self.assertEqual(err.exception.details["code"], "BACKPRESSURE")
                self.assertEqual(
                    b.read()["timing"][0].tolist(), [0, 0, 1200 if plugin else 0, 1600]
                )
                b.advance(frames=1)
                self.assertEqual(b.read()["release_tick"], 2400)
                b.copy_world(0, [1])
                copied = b.plan(1)
                self.assertEqual(first.definition_id, copied.definition_id)
                self.assertEqual(copied.describe()["row"], dict(world=1, generation=1))
                self.assertEqual(copied.describe()["seeds"], b.seed_report()[1])
                if plugin:
                    self.assertEqual(
                        copied.describe()["flow"]["nodes"][0]["seeds"],
                        first.describe()["flow"]["nodes"][0]["seeds"],
                    )
                with Batch.restore(b.snapshot(), plugins=[Gray]) as restored:
                    self.assertEqual(restored.plan(1).digest, copied.digest)
                    self.assertEqual(restored.definition_id, b.definition_id)
                    restored.reset([1])
                    self.assertEqual(restored.plan(1).definition_id, second.definition_id)
                    self.assertEqual(restored.plan(1).describe()["row"]["generation"], 2)
                    self.assertEqual(restored.world_ticks, (2400, 0))

    def test_connector_device_row(self):
        from opensentia import Connector, connect

        wp, _, _ = cuda()

        class Capture(Connector):
            id = "capture"

            def send(self, packet):
                self.key = packet.key
                self.row = wp.from_dlpack(packet)

        spec = Observer.stereo(resolution=(64, 48), noise_std=2)
        batch = Scene(world("mujoco"), spec).batch(2, output="dlpack")
        rows, sink = batch.read(), Capture()
        with connect(
            sink, calibration=batch.calibration_for(1), world=1, views=("right_eye",)
        ) as c:
            self.assertTrue(c.wait_ready() and c.publish(rows))
            self.assertTrue(c.flush(), c.error)
        self.assertEqual((sink.key.world, sink.key.views), (1, ("right_eye",)))
        self.assertEqual(sink.row.ptr, rows["values"]._owner.map() + 3 * 64 * 48 * 3)
        expected = rows["values"].read_row(1)[1:]
        del rows
        batch.advance(frames=1).read()
        np.testing.assert_array_equal(sink.row.numpy(), expected)

    def test_shared_mapping_survives_cyclic_lease(self):
        def cycle():
            lease = DeviceArray((172,), shared=True)
            lease._owner.map()
            refs = [lease]
            refs.append(refs)

        cycle()
        gc.collect()
        recycled = DeviceArray((172,), shared=True)
        self.assertFalse(gc.is_finalized(recycled._owner))

    def test_paired_streams_and_recovery(self):
        scene = world("mujoco")
        path = Trajectory((0, 800, 3200), ((0, 0, 1.1), (0.02, 0, 1.1), (0.08, 0, 1.1)))
        joint = Joint.rotation(
            ("yaw",), drive=Drive(delay="520ticks", noise_std=0.035, max_speed=1)
        )
        o = Observer.stereo(
            trajectory=path,
            eye_joint=joint,
            resolution=(64, 48),
            phase_ticks=80,
            processing_ticks=13,
            delay="81ticks",
            noise_std=3,
        )
        o.configure("left_eye", seed=0)
        o.add_joint_sensor(
            "axis", "left_eye", phase_ticks=40, seed=19, noise_std=0.002, quantization=0.001
        )
        o.add_echo(
            "echo", "left_eye", delay="940ticks", noise_std=0.01, seed=23, quantization=0.001
        )
        o.add_imu(
            "imu",
            frame="left_eye",
            phase_ticks=40,
            processing_ticks=11,
            delay="22ticks",
            seed=32,
            noise_std=0.1,
        )
        o.add_receptors(
            "array", ReceptorArray.dome(24), frame="right_eye", noise_std=0.012, seed=11
        )
        b = Scene(scene, o).batch(2, output="numpy")
        reports = b.seed_report()
        self.assertNotEqual(reports[0]["sensors"], reports[1]["sensors"])
        singles = [
            Scene(scene, o).run(device="gpu", output="numpy", stream_seed=r["stream_seed"])
            for r in reports
        ]
        for i, e in enumerate(singles):
            self.assertEqual(e.seed_report(), reports[i])
            self.assertEqual(e.calibration, b.calibration_for(i))
        self.assertEqual(singles[0].calibration, b.calibration)
        for e in singles:
            e.act(left_eye=[0.4])
        b.act(left_eye=[[0.4], [0.4]])
        for step in range(3):
            if step == 2:
                b = b.fork()
            blocks = list(b.advance(frames=1).drain())
            for i, e in enumerate(singles):
                streams = e.advance(frames=1).read()
                self.assertEqual(set(streams), {r["stream"] for r in blocks})
                for key, s in streams.items():
                    rows = [r for r in blocks if r["stream"] == key]
                    self.assertEqual(s.eyes, rows[0]["eyes"])
                    np.testing.assert_array_equal(s.timing, [r["timing"][i] for r in rows])
                    actual = np.stack([r["values"][i] for r in rows])
                    if key == "imu":
                        # The two float32 kernels may fuse multiply-adds differently.
                        np.testing.assert_allclose(actual, s.values, atol=1e-6, rtol=1e-6)
                    else:
                        np.testing.assert_array_equal(actual, s.values)
                if step == 0:
                    self.assertNotIn("echo", streams)
                    np.testing.assert_array_equal(streams["rgb"].timing[0], [80, 80, 93, 174])
                elif step == 1:
                    np.testing.assert_array_equal(streams["echo"].timing[0], [0, 0, 0, 940])
        b.copy_world(0, [1])
        for block in b.advance(frames=1).drain():
            np.testing.assert_array_equal(*block["values"])
        b.reset([1])
        self.assertEqual(b.seed_report(), reports)

    def test_per_world_projection(self):
        scene = world("mujoco")
        paths = [
            Trajectory((0, 1600), ((0, 0, 1.1), (a, 0, 1.1)), ((0, 0, 0), (a / 2, a / 3, a)))
            for a in (-0.16, -0.04, 0.04, 0.16)
        ]
        spec = Observer.stereo(resolution=(96, 64))
        render = {"profile": "realtime", "raster": {"reflection": 0.2, "shadow_resolution": 256}}
        options = dict(
            output="numpy",
        )
        batch = Scene(scene, render=render).batch(
            4, **options, rigs=[spec.copy().configure("head", trajectory=t) for t in paths]
        )
        frames = [batch.read(), batch.advance(frames=1).read(), batch.advance(frames=1).read()]
        self.assertEqual(len({v.tobytes() for v in frames[2]["values"]}), 4)
        for i, path in enumerate(paths):
            single = Scene(
                scene, spec.copy().configure("head", trajectory=path), render=render
            ).run(device="gpu", **options)
            self.assertEqual(batch.calibration, single.calibration)
            for j, frame in enumerate(frames):
                if j:
                    single.advance(frames=1)
                row = single.read()["rgb"]
                np.testing.assert_array_equal(frame["values"][i], row.values[0])
                np.testing.assert_array_equal(frame["timing"][i], row.timing[0])
            np.testing.assert_array_equal(batch.graphs[i].local, single._receiver().graph.local)
        batch.copy_world(1, [2])
        child = batch.fork()
        self.assertNotEqual(batch.branch_id, child.branch_id)
        child.reset([2])
        child.advance(frames=1)
        self.assertEqual(child.world_ticks, (2400, 2400, 800, 2400))
        self.assertEqual(child.graphs[2].spec.frames["head"].trajectory, paths[2])
        self.assertEqual(batch.graphs[2].spec.frames["head"].trajectory, paths[1])

    def test_delayed_actuation_and_branch(self):
        spec = Observer.stereo(
            joint=Joint.free(drive=Drive(max_speed=1.8, delay="950ticks")),
            delay="80ticks",
            resolution=(64, 48),
            noise_std=1,
        )
        batch = Scene(world("mujoco"), spec).batch(4, output="numpy")
        self.assertFalse(batch.read())
        rate = [0.5, 0, 0, 0.4, 0.1, 0.2]
        with self.assertRaises(SentiaError):
            batch.act(worlds=[0, 2], head=[rate, [5, 0, 0, 0, 0, 0]])
        self.assertFalse(batch.graphs[0].motors["head"].queue)
        batch.act(worlds=[0], head=[rate])
        batch.advance(frames=1)
        self.assertEqual(batch.graphs[0].motors["head"].q[0], 0)
        batch.copy_world(0, [1])
        batch.reset([2])
        child = batch.fork()
        for env in (batch, child):
            self.assertEqual(env.read()["worlds"], (0, 3))
            self.assertEqual(env.advance(frames=1).read()["worlds"], (0, 3))
            self.assertGreater(env.graphs[1].motors["head"].q[0], 0)
            self.assertEqual(env.graphs[2].motors["head"].q[0], 0)
        a, b = batch.advance(frames=1).read(), child.advance(frames=1).read()
        reset = rgb_frame(a, world=2)
        self.assertEqual(
            reset.key,
            (
                batch.branch_id,
                2,
                1,
                800,
                ("left_eye", "right_eye"),
                "default",
                "rgb",
                "delivered",
                800,
            ),
        )
        self.assertEqual(reset.read_tick, 1600)
        self.assertEqual(batch.generations, (0, 1, 1, 0))
        np.testing.assert_array_equal(reset.numpy(), a["values"][2])
        self.assertNotEqual(reset.key, rgb_frame(b, world=2).key)
        np.testing.assert_array_equal(a["values"], b["values"])
        np.testing.assert_array_equal(a["values"][0], a["values"][1])
        self.assertTrue(compare_rgb(a, b, left_index=0, right_index=1)["identical"])
        np.testing.assert_array_equal(a["timing"][:, 1], [1600, 1600, 800, 1600])
        np.testing.assert_array_equal(a["read_ticks"], [2400, 2400, 1600, 2400])
        self.assertEqual(batch.tick, 2400)
