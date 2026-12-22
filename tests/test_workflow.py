"""Public installation examples, units and CLI parity."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from groups import gpu

import opensentia as sentia
from opensentia.cli import main


class WorkflowTests(unittest.TestCase):
    def test_edit_save_run_and_deliver(self):
        scene = sentia.Scene.example("flight")
        scene.observer.configure(delay=sentia.ticks(240))
        scene.render.shadows = False
        self.assertEqual(scene.world.backend, sentia.World().backend)
        plan = scene.validate(device="cpu")["plans"]["default"]
        with TemporaryDirectory() as folder:
            for ext in ("yaml", "json"):
                path = scene.save(Path(folder) / f"flight.{ext}")
                self.assertEqual(
                    sentia.Scene.load(path).validate(device="cpu")["plans"]["default"], plan
                )
        with scene.run(device="cpu") as env:
            self.assertEqual(env.plan().digest, plan["digest"])
            for invalid in ({}, {"ms": 1}, {"steps": 1, "frames": 1}):
                with self.assertRaises(sentia.SentiaError):
                    env.advance(**invalid)
            self.assertEqual(env.tick, 0)
            env.advance(ms=100)
            rows = env.port().read()
            self.assertIsInstance(rows, sentia.Observation)
            self.assertEqual(rows["rgb"].shape, (6, 2, 144, 256, 3))
            last = rows["rgb"].latest()
            self.assertEqual((last.exposure_end, last.arrival, last.read_time), (4000, 4240, 4800))
            np.testing.assert_array_equal(last.eye("left_eye"), rows["rgb"].values[-1, 0])
            self.assertFalse(env.read(since=rows.cursor))

    def test_cli_matches_python(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "capture"
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(
                    main(["demo", "flight", "--frames", "6", "--out", str(dest), "--json"]), 0
                )
            report = json.loads(out.getvalue())
            self.assertEqual(report["pending_samples"], {"rgb": 1})
            with sentia.Scene.example().run(device="cpu") as env:
                env.advance(seconds=0.1)
                last = env.read()["rgb"].latest()
                self.assertEqual(report["tick"], env.tick)
                np.testing.assert_array_equal(
                    sentia.Recording(report["recording"]).rgb_at(last.exposure_end).numpy(),
                    last.values,
                )
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(main(["--json", "rn"]), 2)
            self.assertIn("opensentia run", json.loads(err.getvalue())["remedy"])

    @gpu
    def test_device_eye_selection(self):
        with sentia.Scene.example().run(
            devices=sentia.Devices(physics="cpu", rendering="gpu"), output="device"
        ) as env:
            rgb = env.advance(ms=50).read()["rgb"]
            eye = rgb.latest().eye("right_eye")
            self.assertIsInstance(eye, sentia.DeviceArray)
            selected = sentia.rgb_frame(rgb).select("right_eye")
            np.testing.assert_array_equal(eye.numpy(), selected.numpy()[0])
