"""Small independent references in metres, seconds, pixels and clock ticks."""

import json
import math
import struct
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from groups import gpu, transport

from opensentia import Body, Devices, MeshAsset, Observer, Scene, World, inspect_views
from opensentia.devices import device_info


def target():
    return World(backend="reference", floor_z_m=None, gravity=(0, 0, 0)).add(
        "ball", Body("sphere", (0, 1, 1.1), parameters={"radius_m": 0.08}, rgb=(200, 90, 70))
    )


def eyes(**opts):
    return Observer.stereo(resolution=(96, 64), focal_px=(80, 80), baseline=0.1, **opts)


class ScienceTests(unittest.TestCase):
    def test_projectile(self):
        world = World(backend="reference", floor_z_m=None).add(
            "ball", Body("sphere", (0, 1, 1), velocity_m_s=(1, 0, 2))
        )
        sim = world.build()
        sim.step(240)
        state = sim.state("ball")
        t = 0.2
        np.testing.assert_allclose(
            state.position, (t, 1, 1 + 2 * t - 4.905 * t * t), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(state.velocity, (1, 0, 2 - 9.81 * t), atol=1e-12, rtol=0)

    @unittest.skipUnless(find_spec("mujoco"), "Requires the physics extra.")
    def test_rigid_motion_and_floor(self):
        errors = []
        for hz in (1200, 2400):
            world = World(backend="mujoco", physics_hz=hz).add(
                "ball",
                Body(
                    "sphere",
                    (0, 1, 0.3),
                    parameters={"radius_m": 0.05},
                    angular_rad_s=(0, 0, 2),
                    profile="damped",
                ),
            )
            sim = world.build()
            sim.step(hz // 10)
            sample = sim.state("ball")
            err = abs(sample.position[2] - (0.3 - 4.905 * 0.1**2))
            # Semi-implicit Euler has a half-step gravity bias in free flight.
            self.assertLessEqual(err, 9.81 * 0.1 / (2 * hz) + 1e-8)
            errors.append(err)
            self.assertAlmostEqual(sample.velocity[2], -0.981, places=6)
            self.assertAlmostEqual(2 * math.acos(abs(sample.orientation[0])), 0.2, places=5)
            heights = []
            for _ in range(hz):
                sim.step(1)
                heights.append(sim.state("ball").position[2])
            self.assertGreater(min(heights), 0.04)
            self.assertLess(max(heights[np.argmin(heights) :]), 0.08)
            self.assertLess(abs(heights[-1] - 0.05), 0.001)
        self.assertLessEqual(errors[1], errors[0] * 0.51 + 1e-8)

    def test_stereo_and_occlusion(self):
        with Scene(target(), eyes()).run(device="cpu") as env:
            cam = env.camera()
            xy = [cam.project((0, 1, 1.1), i) for i in range(2)]
            np.testing.assert_allclose(xy, [[52, 32], [44, 32]], rtol=0, atol=1e-6)
            self.assertAlmostEqual(xy[0][0] - xy[1][0], 80 * 0.1 / 1, places=6)
            view = inspect_views(env)[0]["view"]
            # Ray through pixel centre intersects the front of a sphere.
            d = np.array([4.5 / 80, 1, -0.5 / 80])
            c = np.array([0.05, 1, 0])
            z = (c @ d - math.sqrt((c @ d) ** 2 - (d @ d) * (c @ c - 0.08**2))) / (d @ d)
            self.assertAlmostEqual(view.depth_m[0, 32, 52], z, places=6)
        world = target().add(
            "slab",
            Body(
                "box",
                (0, 0.51, 1.1),
                mobility="fixed",
                parameters={"width_m": 0.12, "depth_m": 0.02, "height_m": 0.3},
            ),
        )
        with Scene(world, eyes()).run(device="cpu") as env:
            view = inspect_views(env)[0]["view"]
            # Front face at 0.50 m spans x = [-0.06,0.06], straddling both pupils.
            for i, eye in enumerate((-0.05, 0.05)):
                x = eye + (np.arange(96) + 0.5 - 48) * 0.5 / 80
                np.testing.assert_array_equal(
                    view.instance[i, 32] == view.names.index("slab"), abs(x) < 0.06
                )
                self.assertAlmostEqual(view.depth_m[i, 32, 48], 0.50, places=6)

    def test_noise_and_delay(self):
        rig = Observer().add_imu(
            "imu", frequency=1200, noise_std=0.1, seed=23, processing_ticks=7, delay="61ticks"
        )
        with Scene(target(), rig).run(device="cpu", capacity=256) as env:
            self.assertFalse(env.advance(steps=2).read())
            env.advance(steps=1)
            row = env.read()["imu"]
            np.testing.assert_array_equal(row.timing, [[40, 40, 47, 108]])
            self.assertEqual(row.read_tick, 120)
            with env.fork() as branch:
                values = env.advance(steps=192).read()["imu"].values
                np.testing.assert_array_equal(
                    values, branch.advance(steps=192).read()["imu"].values
                )
            # Five nominal standard errors for Gaussian mean and standard deviation.
            self.assertLess(abs(values.mean()), 0.5 / math.sqrt(values.size))
            self.assertLess(abs(values.std() - 0.1), 0.5 / math.sqrt(2 * values.size))

    def test_gltf_and_glb_triangle(self):
        xyz = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
        recipe = dict(
            asset=dict(version="2.0"),
            buffers=[dict(byteLength=len(xyz))],
            bufferViews=[dict(buffer=0, byteLength=len(xyz))],
            accessors=[dict(bufferView=0, componentType=5126, count=3, type="VEC3")],
            scenes=[dict(nodes=[0])],
            nodes=[dict(mesh=0)],
            meshes=[dict(primitives=[dict(attributes=dict(POSITION=0))])],
        )
        data = json.dumps(recipe).encode()
        data += b" " * (-len(data) % 4)
        chunks = (
            struct.pack("<I4s", len(data), b"JSON")
            + data
            + struct.pack("<I4s", len(xyz), b"BIN\0")
            + xyz
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.glb").write_bytes(
                struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks
            )
            recipe["buffers"][0]["uri"] = "a.bin"
            (root / "a.bin").write_bytes(xyz)
            (root / "a.gltf").write_text(json.dumps(recipe), encoding="utf8")
            for name in ["a.glb", "a.gltf"]:
                self.assertEqual(MeshAsset.load(root / name).manifest["triangles"], 1)

    @transport
    @unittest.skipUnless(find_spec("mitsuba"), "Requires the transport extra.")
    def test_short_transport(self):
        with Scene(
            target(),
            Observer.mono(resolution=(32, 32)),
            render=dict(profile="pathtraced", sampling=dict(spp=2)),
        ).run(device="cpu") as env:
            frame = env.read()["rgb"]
            self.assertGreater(int(np.ptp(frame.values)), 0)
            self.assertTrue(np.all(frame.timing == 0))

    @transport
    @unittest.skipUnless(find_spec("mitsuba"), "Requires the transport extra.")
    def test_mixed_transport(self):
        if not device_info()["available"]:
            self.skipTest("Requires a hardware adapter.")
        from opensentia.rendering.transport import engine

        def raster():
            with Scene(target(), eyes()).run(
                output="numpy", devices=Devices(physics="cpu", rendering="gpu")
            ) as env:
                return env.read()["rgb"]

        before = raster()
        mi = engine("cpu")
        with patch.object(mi, "load_dict", wraps=mi.load_dict) as load:
            for materials in ({}, {"ball": {"emissive": [0.05, 0.02, 0.01]}}):
                with Scene(
                    target(),
                    Observer.stereo(resolution=(32, 32)),
                    render=dict(profile="pathtraced", sampling=dict(spp=2), materials=materials),
                ).run(device="cpu") as env:
                    frame = env.read()["rgb"]
                    self.assertGreater(int(np.ptp(frame.values)), 0)
                    np.testing.assert_array_equal(frame.timing, before.timing)
        # Enforce the loading policy even when a parallel cold start happens to succeed.
        kinds = {call.args[0]["type"] for call in load.call_args_list}
        self.assertTrue({"principled", "area", "scene", "perspective"} <= kinds)
        for call in load.call_args_list:
            self.assertIs(call.kwargs.get("parallel"), False)
        after = raster()
        np.testing.assert_array_equal(after.values, before.values)
        np.testing.assert_array_equal(after.timing, before.timing)

    @gpu
    def test_gpu_flat_interior(self):
        if not device_info()["available"]:
            self.skipTest("Requires a hardware adapter.")
        samples = []
        for renderer in ("cpu", "gpu"):
            with Scene(target(), eyes()).run(
                output="numpy", devices=Devices(physics="cpu", rendering=renderer)
            ) as env:
                samples.append(env.read()["rgb"].values)
        # Exclude silhouette coverage. Allow one code for normalized colour rounding.
        for i, u in enumerate((52, 44)):
            a, b = [x[0, i, 30:34, u - 2 : u + 2].astype(int) for x in samples]
            self.assertLessEqual(abs(a - b).max(), 1)
