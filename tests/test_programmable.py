"""Small regression scenes for programmable observation and independent delivery."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from groups import gpu

from opensentia import (
    Body,
    Devices,
    Drive,
    Joint,
    Observer,
    ReceptorArray,
    Recording,
    Scene,
    SentiaError,
    World,
    compare_rgb,
    inspect_exposure,
    inspect_observer,
    rgb_frame,
)
from opensentia.devices import device_info
from opensentia.storage import recipe_yaml


def scene():
    return World(backend="reference", floor_z_m=None, gravity=(0, 0, 0)).add(
        "ball", Body("sphere", (0, 1, 1.1), rgb=(255, 15, 0), parameters={"radius_m": 0.08})
    )


class ObserverTests(unittest.TestCase):
    def test_declared_views_and_default_track(self):
        views = ["front", "left", "back", "right"]
        sensors = {
            name: dict(
                kind="camera",
                group="ring",
                resolution=[64, 48],
                position_m=[0, 0, 1.1],
                principal_px=[22 + 6 * i, 24],
            )
            for i, name in enumerate(views)
        }
        sensors["aux"] = dict(kind="camera", resolution=[32, 32])
        cfg = dict(sensors=sensors)
        spec = dict(
            schema="opensentia.scene/0.0.1alpha0",
            world=dict(backend="reference", floor_z_m=None),
            objects=dict(ball=dict(kind="sphere", position_m=[0, 1, 1.1])),
            observer=cfg,
        )
        o = Observer.parse(cfg)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paths = [folder / "test.json", folder / "test.yaml"]
            paths[0].write_text(json.dumps(spec), encoding="utf8")
            paths[1].write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf8")
            envs = [Scene.load(p).run(device="cpu") for p in paths]
            w = envs[0].engine.world
            envs += [Scene(w, a).run(device="cpu") for a in (o, Observer.parse(o.to_dict()))]
            record = folder / "sample.osr"
            with envs[1].record(record):
                live = [rgb_frame(e.read()["ring"]) for e in envs]
            replay = Recording(record)
            self.assertEqual(replay.stream, "ring")
            pixels = live[0].numpy()
            self.assertEqual(len({x.tobytes() for x in pixels}), 4)
            for frame in [*live, replay.rgb_at(0)]:
                self.assertEqual(frame.eyes, tuple(views))
                np.testing.assert_array_equal(frame.numpy(), pixels)
            cfg["order"] = ["aux", *reversed(views)]
            paths[1].write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf8")
            reverse = Scene.load(paths[1]).run(device="cpu")
            self.assertEqual(reverse.calibration["default_camera"], "aux")
            np.testing.assert_array_equal(reverse.read()["ring"].values[0], pixels[::-1])
        for data in ("x: .inf", "x: .nan", "x: 1\nx: 2"):
            with self.assertRaises(SentiaError):
                recipe_yaml(data)

    def test_scoped_sensor_seeds(self):
        def imu(root, seed=None):
            return Observer(seed=root).add_imu("imu", seed=seed, noise_std=0.1)

        specs = {
            "a": imu(1, 17),
            "b": imu(1, 29),
            "c": imu(2, 17),
            "d": imu(1),
            "e": imu(1),
            "f": imu(1, 0),
        }
        env = Scene(scene(), observers=specs).run(device="cpu")
        env.advance(steps=5)
        rows = {k: env.read(observer=k)["imu"].values for k in specs}
        self.assertFalse(np.array_equal(rows["a"], rows["b"]))
        self.assertFalse(np.array_equal(rows["d"], rows["e"]))
        np.testing.assert_array_equal(rows["a"], rows["c"])
        self.assertEqual(env.seed_report("f")["sensors"]["imu"], 0)
        self.assertNotIn("seeds", env.port("a").calibration)
        child = env.fork()
        for e in (env, child):
            e.advance(steps=5)
        np.testing.assert_array_equal(
            env.read(observer="a")["imu"].values,
            child.read(observer="a")["imu"].values,
        )
        with self.assertRaises(SentiaError):
            imu(1, -1)
        with self.assertRaises(SentiaError):
            o = Observer.stereo().configure("left_eye", seed=3).configure("right_eye", seed=5)
            Scene(scene(), o).run(device="cpu")

    def test_head_and_eye_motion(self):
        o = Observer.head_eyes(resolution=(80, 60)).add_imu("head_imu", parent="head")
        o.add_joint_sensor("angle", "left_eye").add_echo("copy", "left_eye")
        e = Scene(scene(), o).run(device="cpu", inspection_capacity=2)
        p = e.port()
        first = p.read()["rgb"].values[0]
        with self.assertRaises(SentiaError):
            p.act(left_eye=[1, 0], head=[100, 0, 0])
        self.assertFalse(p.read())
        p.act(left_eye=[1, 0])
        samples = e.advance(frames=2).read()
        np.testing.assert_array_equal(samples["copy"].values, [[1, 0]])
        self.assertGreater(samples["angle"].values[-1, 0], 0)
        self.assertFalse(samples["head_imu"].values.any())
        last = samples["rgb"].values[-1]
        np.testing.assert_array_equal(first[1], last[1])
        self.assertTrue(np.any(first[0] != last[0]))
        self.assertTrue(compare_rgb(samples["rgb"], inspect_exposure(e, 1600))["identical"])
        self.assertNotIn("target_px", str(p.calibration))
        self.assertIsNotNone(
            inspect_observer(e, target_m=(0, 1, 1.1))["sensors"]["left_eye"]["target_px"]
        )

    def test_off_axis_imu_and_isolation(self):
        a = Observer().add_frame("head", joint=Joint.rotation(("yaw",), velocity=(1.0,)))
        a.add_imu("offset", parent="head", position_m=(0.07, 0, 0), pivot_m=(0.03, 0, 0))
        b = Observer.mono(
            resolution=(48, 32), joint=Joint.translation(("x",), drive=Drive(delay="80ticks"))
        )
        e = Scene(scene(), observers={"a": a, "b": b}).run(device="cpu")
        x, y = e.port("a"), e.port("b")
        with self.assertRaises(SentiaError):
            x.act(rgb=[0.1])
        y.act(rgb=[0.1])
        e.advance(frames=1)
        samples = x.read()
        cursor = samples.cursor
        self.assertEqual(set(samples), {"offset"})
        np.testing.assert_allclose(samples["offset"].values[-1], [-0.1, 0, 0, 0, 0, 1], atol=3e-4)
        with self.assertRaises(SentiaError):
            y.read(since=cursor)
        self.assertEqual(y.read()["rgb"].values.shape, (2, 32, 48, 3))

    def test_named_exposures_and_replay(self):
        o = Observer()
        for i in range(4):
            o.add_camera(
                "view" + str(i),
                group="ring",
                resolution=(64, 48),
                position_m=(0, 0, 1.1),
                principal_px=(30 + i, 24),
            )
        o.add_camera("slow", frequency=30, color="mono", resolution=(48, 32), delay="80ticks")
        e = Scene(scene(), o).run(device="cpu")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "named.osr"
            with e.record(path):
                x = e.advance(frames=2).read()
            self.assertEqual(x["slow"].values.shape, (1, 32, 48, 1))
            self.assertEqual(Recording(path, stream="slow").rgb_ticks, (0,))
            live = rgb_frame(x["ring"]).select("view3", "view0")
            stored = Recording(path, stream="ring").rgb_at(1600).select("view3", "view0")
            np.testing.assert_array_equal(stored.numpy(), live.numpy())
        with self.assertRaises(SentiaError):
            o.configure("view2", delay="40ticks").describe(scene())

    def test_compound_rays_and_shutter(self):
        self.check_compound("cpu")

    @gpu
    def test_gpu_compound(self):
        if not device_info()["available"]:
            self.skipTest("No compatible GPU")
        self.check_compound("gpu")

    def check_compound(self, device):
        d = ((0, 1, 0), (0, 1, 0))
        with self.assertRaises(SentiaError):
            ReceptorArray(d, origins_m=((0, 0, 0), (0.2, 0, 0)), method="environment")
        a = ReceptorArray(
            d,
            origins_m=((0, 0, 0), (0.2, 0, 0)),
            samples=3,
            acceptance_deg=2,
            exposure_ticks=(120, 40),
        )
        e = Scene(scene(), Observer.compound(receptors=a)).run(
            output="numpy", devices=Devices(physics="cpu", rendering=device)
        )
        e.advance(steps=19)
        child = e.fork()
        first = e.advance(steps=1).read()["compound"]
        second = child.advance(steps=1).read()["compound"]
        np.testing.assert_array_equal(first.values, second.values)
        self.assertEqual(first.timing[-1].tolist(), [680, 800, 800, 800])
        self.assertGreater(first.values[-1, 0, 0], 0.99)
        self.assertLess(first.values[-1, 1, 0], 0.1)
