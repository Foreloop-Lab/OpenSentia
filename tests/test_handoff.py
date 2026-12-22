"""Calibrated RGB handoff, exact exposure lookup and application read evidence."""

import json
import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from groups import gpu

from opensentia import (
    Body,
    Devices,
    Observer,
    Recording,
    RGBMailbox,
    Scene,
    SentiaError,
    World,
    compare_rgb,
    inspect_exposure,
    inspect_views,
    rgb_frame,
)
from opensentia.devices import device_info, upload


def scene():
    return World(backend="reference", gravity=(0, 0, 0), background_rgb=(0, 0, 0)).add(
        "marker",
        Body(
            "sphere",
            (0, 1, 1.1),
            parameters={"radius_m": 0.032},
            rgb=(220, 30, 30),
            velocity_m_s=(0.15, 0, 0),
        ),
    )


class HandoffTests(unittest.TestCase):
    def test_stereo_marker(self):
        spec = Observer.stereo(
            resolution=(512, 384), vfov_deg=math.degrees(2 * math.atan(192 / 448))
        )
        env = Scene(scene(), spec, render="flat3d").run(device="cpu")
        frame = rgb_frame(env.read()["rgb"])
        self.assertEqual(frame.eyes, ("left_eye", "right_eye"))
        self.assertAlmostEqual(env.calibration["streams"]["rgb"]["intrinsics"][0][0], 448)
        for sign, eye in zip((1, -1), frame.numpy(), strict=True):
            y, x = np.where(eye[:, :, 0] > 130)
            self.assertAlmostEqual(x.mean() + 0.5, 256 + sign * 448 * 0.032, delta=0.5)
            self.assertAlmostEqual(y.mean() + 0.5, 192, delta=0.5)

    def test_receipts_and_exact_lookup(self):
        spec = Observer.stereo(resolution=(64, 48), processing_ticks=40, delay="80ticks")
        env = Scene(scene(), spec).run(device="cpu", mode="buffer", inspection_capacity=4)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "samples.osr"
            with env.record(path):
                empty = env.read()
                start = empty.cursor
                self.assertFalse(empty)
                env.advance(frames=2)
                sample = rgb_frame(env.read()["rgb"])
                env.advance(steps=1).read(since=start)
                env.advance(frames=1)
            record = Recording(path)
            self.assertEqual(record.verify(index_rgb=True)["read_events"], 2)
            self.assertEqual(record.rgb_ticks, (0, 800, 1600))
            self.assertEqual([r.tick for r in record.read_receipts], [1600, 1640])
            self.assertEqual([f.read_tick for f in record.rgb_frames()], [1600, 1600, None])
            saved = record.rgb_at(800)
            self.assertEqual(saved.key, sample.key)
            self.assertEqual(saved.timing, (800, 800, 840, 920))
            self.assertEqual(saved.release_tick, 920)
            self.assertTrue(compare_rgb(sample, saved)["identical"])
            self.assertTrue(compare_rgb(saved, inspect_exposure(env, saved))["identical"])
            (view,) = inspect_views(env, exposure_tick=saved)
            self.assertEqual(
                (view["source"], view["tick"], view["checked_at_tick"]),
                ("host_view", 800, env.tick),
            )
            with self.assertRaises(SentiaError):
                inspect_views(env.fork(), exposure_tick=saved)
            with self.assertRaises(SentiaError):
                record.rgb_at(801)
            raw = path.read_bytes()
            header, body = raw.split(b"\n", 1)
            missing = json.loads(header)
            del missing["calibration"]["default_camera"]
            path.write_bytes(json.dumps(missing).encode() + b"\n" + body)
            with self.assertRaises(SentiaError) as rejected:
                Recording(path)
            self.assertEqual(rejected.exception.details["code"], "RECORD_DAMAGED")
            path.write_bytes(raw.replace(b'"read":[0,2]', b'"read":[1,2]', 1))
            with self.assertRaises(SentiaError):
                Recording(path).verify()
            # Consecutive exposures can be byte-identical. Target the timed row.
            stamps = np.asarray(saved.timing, dtype="<i8").tobytes()
            offset = raw.index(stamps + saved.numpy().tobytes()) + len(stamps)
            broken = bytearray(raw)
            broken[offset] ^= 1
            path.write_bytes(broken)
            with self.assertRaises(SentiaError):
                record.rgb_at(800)

    def test_slow_consumer_never_advances_a_port(self):
        env = Scene(scene(), Observer.stereo(resolution=(64, 48))).run(device="cpu")
        control = env.fork()
        box = RGBMailbox()
        for _ in range(4):
            data = env.read()
            frame = rgb_frame(data["rgb"])
            self.assertTrue(box.offer(frame))
            self.assertTrue(compare_rgb(frame, control.read()["rgb"])["identical"])
            env.advance(frames=1)
            control.advance(frames=1)
        self.assertEqual(box.replaced, 3)
        self.assertEqual(env.snapshot(), control.snapshot())
        held = box.take()
        self.assertEqual(
            held.key,
            (
                env.branch_id,
                0,
                0,
                2400,
                ("left_eye", "right_eye"),
                "default",
                "rgb",
                "delivered",
                2400,
            ),
        )
        self.assertFalse(held.numpy().flags.writeable)
        self.assertFalse(RGBMailbox(max_bytes=1).offer(held))
        box.close()
        self.assertFalse(box.offer(frame))
        self.assertIsNone(box.take())

    @gpu
    def test_gpu_worker_reads_only_one_unaligned_row(self):
        if not device_info()["available"]:
            self.skipTest("Hardware adapter unavailable")
        with Scene(scene(), Observer.stereo(resolution=(35, 33))).run(
            output="device", devices=Devices(physics="cpu", rendering="gpu")
        ) as env:
            stream = env.advance(frames=2).read()["rgb"]
            pixels = stream.values.numpy()
        self.assertEqual(pixels.shape, (3, 2, 33, 35, 3))
        np.testing.assert_array_equal(stream.values.read_row(-1), pixels[-1])
        with self.assertRaises(SentiaError):
            stream.values.read_row(3)
        frame = rgb_frame(stream, index=1)
        del stream
        other = upload(np.zeros_like(pixels))
        with ThreadPoolExecutor(max_workers=1) as worker:
            values = worker.submit(frame.numpy).result(timeout=10)
        self.assertEqual(frame.retained_bytes, other.nbytes)
        np.testing.assert_array_equal(values, pixels[1])
        self.assertEqual(values.base.nbytes, pixels[1].nbytes)
