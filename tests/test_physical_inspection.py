"""Synthetic geometry, delivery provenance and isolated cue checks."""

import math
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from groups import gpu

from opensentia import (
    Body,
    Collider,
    Devices,
    MeshAsset,
    Observer,
    Recording,
    Scene,
    SentiaError,
    World,
    inspect_cues,
    inspect_frame,
    inspect_views,
    rgb_frame,
)
from opensentia.devices import device_info
from opensentia.inspection import physics


class PhysicalInspectionTests(unittest.TestCase):
    def test_metric_primitives_and_risk(self):
        world = World(backend="reference", gravity=(0, 0, 0))
        world.add(
            "table",
            Body(
                "box",
                (0, 1, 0.8),
                mobility="fixed",
                parameters=dict(width_m=1.0, depth_m=0.636, height_m=0.044),
            ),
        )
        world.add(
            "panel", Body("box", (0, 1, 1.2), mobility="fixed", parameters=dict(depth_m=0.005))
        )
        world.add("ball", Body("sphere", (0, 1.3, 1.2), velocity_m_s=(0, -8, 0)))
        env = Scene(world, Observer.stereo(resolution=(48, 32))).run(device="cpu")
        report = physics(env)
        np.testing.assert_allclose(
            np.ptp(report["bodies"]["table"]["shape_bounds_m"], axis=0), [1, 0.636, 0.044]
        )
        self.assertIn("STEP_TRAVEL_REACHES_THICKNESS", [w["code"] for w in report["warnings"]])
        with self.assertRaises(SentiaError):
            world.add("bad", Body("box", (0, 1, 0), parameters=dict(width_m=0)))
        with self.assertRaises(SentiaError):
            Observer.stereo(resolution=(4097, 768))

    @unittest.skipUnless(find_spec("mujoco"), "Requires physics extra")
    def test_off_center_mesh(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "marker.obj"
            mesh = "v 0 0 0\nv 0.12 0 0\nv 0 0.08 0\nv 0 0 0.04\nf 1 3 2\nf 1 2 4\nf 2 3 4\n"
            path.write_text(mesh, encoding="ascii")
            shell = MeshAsset.load(path, origin="source")
            path.write_text(mesh + "f 3 1 4\n", encoding="ascii")
            solid = MeshAsset.load(path, origin="source")
        world = World(backend="mujoco")
        world.add_mesh("fixed", solid, (0, 1, 1), angles_rad=(0, 0, math.pi / 2), contact=False)
        world.add_mesh("open", shell, (0.2, 1, 1), contact=False)
        world.add_mesh(
            "free",
            solid,
            (-0.2, 1, 1),
            mobility="free",
            collision=Collider("box", (0.12, 0.08, 0.04)),
            inertia_from_mesh=True,
        )
        env = Scene(world, Observer.stereo(resolution=(48, 32))).run(device="cpu")
        rows = physics(env)["bodies"]
        fixed = rows["fixed"]
        np.testing.assert_allclose(fixed["visual_bounds_center_world_m"], [-0.04, 1.06, 1.02])
        np.testing.assert_allclose(fixed["visual_centroid_world_m"], [-0.02, 1.03, 1.01])
        self.assertIsNone(fixed["center_of_mass_world_m"])
        self.assertIsNone(fixed["mass_properties_source"])
        self.assertIsNone(rows["open"]["visual_centroid_world_m"])
        self.assertTrue(rows["open"]["visual_centroid_reason"])
        self.assertEqual(rows["free"]["mass_properties_source"], "uniform_visual_mesh")
        np.testing.assert_allclose(rows["free"]["center_of_mass_world_m"], [-0.17, 1.02, 1.01])

    def test_recorded_trace_and_host_view(self):
        world = World(backend="reference").add("ball", Body("sphere", (0, 1, 1.1)))
        observer = Observer.stereo(resolution=(48, 32), delay="80ticks")
        env = Scene(world, observer, render="lit3d").run(device="cpu", inspection_capacity=2)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.osr"
            with env.record(path):
                f = rgb_frame(env.advance(frames=1).read()["rgb"])
            trace = inspect_frame(env, f)
            capture = Recording(path)
            saved = inspect_frame(capture, capture.rgb_at(0))
        self.assertEqual(trace["render_reference"], saved["render_reference"])
        self.assertEqual((trace["arrival_tick"], trace["read_tick"]), (80, 800))
        (view,) = inspect_views(env, exposure_tick=f)
        self.assertEqual((trace["source"], view["source"]), ("delivered", "host_view"))
        self.assertNotEqual(trace["render_reference"], view["render_reference"])
        self.assertEqual(view["tick"], 0)
        self.assertFalse(hasattr(env.port(), "renderer"))

    @gpu
    def test_indirect_controls_and_mismatch(self):
        if not device_info()["available"]:
            self.skipTest("Hardware adapter unavailable")
        pairs = []
        for depth in (1.29, 1.41):
            scene = World(backend="reference", gravity=(0, 0, 0))
            scene.add("ball", Body("sphere", (0, depth, 0.12), parameters=dict(radius_m=0.06)))
            scene.add(
                "screen",
                Body(
                    "box",
                    (0, 0.95, 0.15),
                    mobility="fixed",
                    parameters=dict(width_m=0.14, depth_m=0.005, height_m=0.3),
                ),
            )
            env = Scene(
                scene,
                Observer.stereo(position_m=(0, 0, 0.23), resolution=(160, 120), vfov_deg=44),
                render=dict(
                    profile="realtime",
                    raster=dict(screen_occlusion=0.3, reflection=0.2),
                    camera=dict(auto_exposure=True, temporal_aa=0.3),
                ),
            ).run(inspection_capacity=2, devices=Devices(physics="cpu", rendering="gpu"))
            env.read()
            pairs.append((env, rgb_frame(env.advance(frames=1).read()["rgb"])))
        before = env.snapshot()["sha256"]
        report = inspect_cues("ball", *pairs)
        self.assertTrue(report["replay_verified"])
        self.assertEqual(
            set(report["controls"]),
            {
                "shadows",
                "environment_reflection",
                "screen_reflection",
                "screen_occlusion",
                "auto_exposure",
                "history",
            },
        )
        self.assertTrue(
            all(e["visible_pixels"] == 0 for v in report["visibility"] for e in v["eyes"])
        )
        self.assertFalse(report["delivered"]["identical"])
        self.assertEqual(before, env.snapshot()["sha256"])
        changed = replace(pairs[1][1], _values=np.zeros((1, 2, 120, 160, 3), np.uint8))
        failed = inspect_cues("ball", pairs[0], (env, changed))
        self.assertEqual(failed["skipped"], "REPLAY_MISMATCH")
        self.assertFalse(failed["controls"])
        with self.assertRaises(SentiaError) as error:
            from opensentia.rendering.sizing import frame_resources

            cfg = env.plan().describe()["resources"]["rgb"]["render"]["settings"]
            frame_resources(cfg, (4096, 4096), 2, 128, diagnostic=False, integrated=True)
        self.assertEqual(error.exception.details["code"], "FRAME_LIMIT")
