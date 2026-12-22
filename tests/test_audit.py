"""Focused checks for definition fidelity, exposure semantics and consumer isolation."""

import gc
import unittest
import weakref
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from groups import gpu

from opensentia import (
    Body,
    Devices,
    Joint,
    MeshAsset,
    Observer,
    Recording,
    Scene,
    SentiaError,
    Session,
    World,
    compare_rgb,
    inspect_cues,
    inspect_exposure,
    inspect_frame,
    inspect_observer,
    inspect_views,
    inspect_visibility,
    rgb_frame,
)
from opensentia.plugins import Encoder, Layout, Processor, ReceptorArray

ASSETS = Path(__file__).resolve().parents[1] / "examples" / "assets"


def scene():
    return World(backend="reference", gravity=(0, 0, 0)).add("dot", Body("sphere", (0, 1, 1.1)))


def rig(**kwargs):
    return Observer.stereo(resolution=(64, 48), **kwargs)


def inherited(divisor, bias=0):
    class Base(Processor):
        def run(self, values, context, state, *, offset=bias):
            return (values[0] // divisor + offset).astype("uint8")

    class Filter(Base):
        id = "test.inherited"

        def declare(self, inputs):
            return inputs[0]

    return Filter()


class Definitions(unittest.TestCase):
    def test_inherited_implementation(self):
        self.check_pair(inherited(1), inherited(2), inherited(2, 1))

    def test_helper_and_class_constant_identity(self):
        class Base(Processor):
            id = "test.helper"

            @staticmethod
            def function(x):
                return x

            def run(self, values, context, state):
                return self.function(values[0])

        class Child(Base):
            def run(self, values, context, state):
                return self.function(values[0]) // 2

        def make(c):
            class Parent(Processor):
                scale = c

                def run(self, values, context, state):
                    return values[0] // self.scale

            class Filter(Parent):
                id = "test.constant"

            return Filter()

        self.check_pair(Base(), Child(), Base())
        self.check_pair(make(1), make(2), make(3))
        with self.assertRaises(SentiaError):
            rig().use(make([])).describe(scene(), device="cpu")
        obs = rig().use(make(1), name="out")
        with self.assertRaises(SentiaError) as error:
            Observer.parse(obs.to_dict(), plugins=[make(1), make(1)])
        self.assertEqual(error.exception.details["code"], "PLUGIN_AMBIGUOUS")

    def check_pair(self, a, b, wrong):
        with Scene(scene(), rig().use(a, name="lo").use(b, name="hi")).run(device="cpu") as env:
            env.read()
            state = env.snapshot()
            with env.fork() as child, Session.restore(state, plugins=[b, a]) as restored:
                for branch in (env, child, restored):
                    branch.advance(frames=1)
                expected = env.read()
                self.assertFalse(np.array_equal(expected["lo"].values, expected["hi"].values))
                for branch in (child, restored):
                    rows = branch.read()
                    for key in expected:
                        np.testing.assert_array_equal(expected[key].values, rows[key].values)
            with self.assertRaises(SentiaError):
                Session.restore(state, plugins=[a, wrong])

    def test_asset_ownership(self):
        asset = MeshAsset.load(ASSETS / "bridge.obj")
        world = scene().add_mesh("bridge", asset, (0, 0.55, 1.1), contact=False)
        with Scene(world, rig(), render="pbr").run(device="cpu", inspection_capacity=2) as env:
            frame = rgb_frame(env.read()["rgb"])
            material = asset.parts_at(0)[0][1]
            material["base_color"] = [255, 0, 0]
            self.assertTrue(compare_rgb(frame, inspect_exposure(env, frame))["identical"])
            for key in ("emissive", "repeat", "maps"):
                self.assertIsNot(material[key], asset.parts_at(0)[0][1][key])

    def test_axis_canonicalization(self):
        for axis in product(range(4), repeat=3):
            if any(axis):
                spec = rig(joint=Joint.rotation((axis,))).to_dict()
                self.assertEqual(spec, Observer.parse(spec).to_dict())
        with Scene(scene(), rig(joint=Joint.rotation(((1, 1, 0),)))).run(device="cpu") as env:
            state = env.snapshot()
            with env.fork() as child, Session.restore(state) as restored:
                for other in (child, restored):
                    self.assertEqual(state, other.snapshot())
                    self.assertEqual(env.plan().digest, other.plan().digest)


class Compilation(unittest.TestCase):
    def test_array_render(self):
        for method in ("direct", "environment"):
            obs = Observer.compound(receptors=ReceptorArray.grid(4, 2, method=method, face_px=32))
            for render in ("pathtraced", "pbr", {"profile": "flat3d", "typo": True}):
                with self.assertRaises(SentiaError):
                    obs.describe(scene(), device="cpu", render=render)
            with Scene(scene(), obs).run(device="cpu") as env:
                report = env.manifest()["observers"]["default"]["render"]["compound"]
                self.assertEqual(report["method"], method)
                self.assertEqual(report["profile"], "flat3d")
                self.assertEqual(report["backend"], "cpu")
                self.assertEqual(report, env.plan().describe()["resources"]["compound"]["render"])

    def test_exposure_prefix(self):
        for shutter, rolling in ((80, 0), (40, 80)):
            cfg = {
                "profile": "lit3d",
                "camera": {"shutter_ticks": shutter, "rolling_ticks": rolling},
            }
            with self.assertRaises(SentiaError):
                rig(phase_ticks=40).describe(scene(), device="cpu", render=cfg)
            end = shutter + rolling
            with Scene(scene(), rig(phase_ticks=end), render=cfg).run(device="cpu") as env:
                np.testing.assert_array_equal(
                    env.advance(steps=end // 40).read()["rgb"].timing, [[0, end, end, end]]
                )

    def test_image_semantics(self):
        class Codes(Encoder):
            id = "test.codes"

            def declare(self, inputs):
                return Layout(
                    ("patch", "index", "code"), (3, 4, 3), "uint8", "symbol", "categorical"
                )

            def run(self, values, context, state):
                return values[0][:3, :4].copy()

        with Scene(scene(), rig().use(Codes(), name="codes")).run(device="cpu") as env:
            codes = env.read()["codes"]
            for fn in (lambda: rgb_frame(codes), lambda: compare_rgb(codes, codes)):
                with self.assertRaises(SentiaError):
                    fn()

    def test_spatial_codes_are_not_cameras(self):
        class Labels(Encoder):
            id = "test.labels"

            def declare(self, inputs):
                x = inputs[0]
                return x.with_changes(
                    semantic="categorical",
                    unit="class_id",
                    color_space="none",
                    shape=(*x.shape[:-1], self.config["channels"]),
                )

            def run(self, values, context, state):
                return (values[0][..., : self.config["channels"]] > 100).astype("uint8")

        for obs in (Observer.mono(resolution=(64, 48)), rig()):
            for channels in (1, 3):
                spec = obs.copy().use(Labels(channels=channels), name="labels")
                with TemporaryDirectory() as tmp, Scene(scene(), spec).run(device="cpu") as env:
                    path = Path(tmp) / "labels.osr"
                    with env.record(path):
                        live = env.read()["labels"]
                    record = Recording(path)
                    self.assertIsNone(record.stream)
                    self.assertEqual(record.calibration["streams"]["labels"]["kind"], "signal")
                    saved = next(iter(record))[1]["labels"]
                    self.assertEqual(saved.eyes, live.eyes)
                    np.testing.assert_array_equal(saved.values, live.values)
                    for sample in (live, saved):
                        with self.assertRaises(SentiaError):
                            rgb_frame(sample)

    def test_malformed_calibration(self):
        class Wrong(Processor):
            id = "test.wrong"

            def declare(self, inputs):
                return inputs[0].with_changes(
                    calibration={"size_px": (64, 48), "intrinsics": [[0], [0]]}
                )

            def run(self, values, context, state):
                return values[0]

        with self.assertRaises(SentiaError):
            rig().use(Wrong(), name="bad").describe(scene(), device="cpu")


class Host(unittest.TestCase):
    def test_camera_lifetime(self):
        with Scene(scene(), rig()).run(device="cpu", inspection_capacity=2) as env:
            camera, port = env.camera(), env.port()
            engine = weakref.ref(env.engine)
            self.assertFalse(hasattr(camera, "capture"))
            before = env.snapshot()
            inspect_visibility(camera, "dot")
            self.assertEqual(before, env.snapshot())
        for f in (
            lambda: inspect_visibility(camera, "dot"),
            port.read,
            lambda: inspect_exposure(camera, 0),
        ):
            with self.assertRaises(SentiaError):
                f()
        gc.collect()
        self.assertIsNone(engine())

    def test_inspection_geometry(self):
        joint = Joint.rotation(("yaw",), initial=(0.2,))
        with Scene(scene(), rig(joint=joint)).run(device="cpu", inspection_capacity=2) as env:
            frame = rgb_frame(env.read()["rgb"]).select("right_eye")
            env.advance(frames=1)
            pose = inspect_observer(env)["frames"]["head"]
            self.assertEqual(pose["position"], [0, 0, 1.1])
            self.assertEqual(pose["joint_position"], [0.2])
            view = inspect_views(env, ["rgb"], exposure_tick=frame)[0]
            self.assertEqual(view["tick"], 0)
            self.assertEqual(view["calibration"]["views"], frame.eyes)
            mask = inspect_visibility(env, "dot", camera="rgb", exposure_tick=frame)
            report = inspect_cues("dot", (env, frame), (env, frame))
            for visible in [mask, *report["visibility"]]:
                self.assertEqual([v["sensor"] for v in visible["eyes"]], list(frame.eyes))
            with self.assertRaises(SentiaError):
                inspect_views(env, ["unknown"], exposure_tick=frame)

    def test_capture_membership_and_order(self):
        obs = Observer()
        for name in ("z", "a"):
            obs.add_camera(name, position_m=(0, 0, 1.1), resolution=(64, 48))
        with TemporaryDirectory() as tmp, Scene(scene(), obs).run(device="cpu") as env:
            path = Path(tmp) / "sample.osr"
            with env.record(path):
                rows = env.read()
            rec = Recording(path)
            self.assertEqual(tuple(next(iter(rec))[1]), tuple(rows))
            first = rgb_frame(rows["z"])
            info = inspect_frame(rec, first)
            info["render_reference"]["profile"] = "pathtraced"
            rec.render_reference["z"]["profile"] = "pbr"
            rec.calibration["streams"]["z"]["intrinsics"][0][0] = 999
            self.assertTrue(rec.verify()["integrity"])
            again = inspect_frame(rec, rec.rgb_at(0))
            again["calibration"].verify(0)
            self.assertEqual(again["calibration"], Recording(path).calibration)
            self.assertEqual(again["render_reference"]["profile"], "flat3d")
            with self.assertRaises(SentiaError):
                inspect_frame(rec, replace(first, _values=np.zeros_like(first._values)))
            later = rgb_frame(env.advance(frames=1).read()["z"])
            with self.assertRaises(SentiaError):
                inspect_frame(rec, later)

    def test_unselected_duplicate_exposure(self):
        obs = Observer()
        for name in ("z", "a"):
            obs.add_camera(name, position_m=(0, 0, 1.1), resolution=(64, 48))
        with TemporaryDirectory() as tmp, Scene(scene(), obs).run(device="cpu") as env:
            path = Path(tmp) / "repeat.osr"
            with env.record(path):
                sample = env.read()["a"]
                # Inject a duplicate with an intact digest chain into the second stream.
                env._receiver().delivery.writer.append(0, {"a": sample})
            for selected in ("z", "a"):
                with self.assertRaises(SentiaError) as error:
                    Recording(path, stream=selected).verify()
                self.assertEqual(error.exception.details["code"], "RECORD_DAMAGED")

    def test_sampling_belongs_to_scheduler(self):
        obs = Observer().add_imu("imu", position_m=(0, 0, 1), frequency=60)
        with Scene(scene(), obs).run(device="cpu") as env:
            self.assertFalse(hasattr(env, "receiver") or hasattr(env, "receivers"))
            env.observer_definition().sensors.clear()
            self.assertEqual(env.observer_branches["default"], env.branch_id)
            for tick in (800, 1600):
                rows = env.advance(frames=1).read()["imu"]
                np.testing.assert_array_equal(rows.timing[:, 1], [tick])
                self.assertEqual(env.stats()["pending_bytes"], 0)

    def test_metadata_limit_before_creation(self):
        class Large(Processor):
            id = "test.large"

            def declare(self, inputs):
                image = inputs[0]
                return image.with_changes(calibration=dict(image.calibration, note="x" * (1 << 20)))

            def run(self, values, context, state):
                return values[0]

        with (
            TemporaryDirectory() as tmp,
            Scene(scene(), rig().use(Large(), name="big")).run(device="cpu") as env,
        ):
            path = Path(tmp) / "large.osr"
            with self.assertRaises(SentiaError) as err, env.record(path):
                pass
            self.assertEqual(err.exception.details["code"], "RECORD_LIMIT")
            self.assertFalse(path.exists())


class DeviceDelivery(unittest.TestCase):
    @gpu
    def test_history_lease(self):
        with Scene(scene(), rig()).run(
            output="device", mode="buffer", devices=Devices(physics="cpu", rendering="gpu")
        ) as env:
            port = env.port()
            cursor = port.oldest_cursor()
            values = port.read(since=cursor)["rgb"].values
            data = values.numpy()
            with self.assertRaises(AttributeError):
                values.shape = (1, 2, 64, 48, 3)
            with self.assertRaises(SentiaError):
                values.reshape(values.shape).write(np.zeros_like(data))
            with self.assertRaises(SentiaError):
                values.buffer.upload(data.tobytes())
            writable = values.copy()
            writable.write(np.zeros_like(data))
            again = port.read(since=cursor)["rgb"].values
            self.assertIsNot(again, values)
            self.assertIs(again._owner, values._owner)
            np.testing.assert_array_equal(again.numpy(), data)
        np.testing.assert_array_equal(values.numpy(), data)

    @gpu
    def test_deferred_physics_status(self):
        world = World(backend="mujoco").add("dot", Body("sphere", (0, 1, 1)))
        obs = Observer().add_imu("imu", position_m=(0, 0, 1))
        with Scene(world, obs).batch(2) as b:
            b.advance(frames=1)
            # Inject only the status word, without creating an unsafe simulation.
            b.engine.failure.fill_(1)
            for operation in (b.snapshot, b.read, lambda: b.reset([0])):
                with self.assertRaises(SentiaError) as failed:
                    operation()
                self.assertEqual(failed.exception.details["code"], "PHYSICS_OVERFLOW")
        with Scene(world, obs).run(device="gpu") as env:
            env.advance(steps=1)
            env.engine.failure.fill_(1)
            with self.assertRaises(SentiaError):
                env.advance(frames=1)
            self.assertTrue(env.closed)


class ScientificContracts(unittest.TestCase):
    def test_delayed_output_estimate(self):
        obs = rig().use(inherited(1), name="delayed", delay_ticks=8000)
        with Scene(scene(), obs).run(device="cpu", capacity=1) as env:
            plan = env.plan().describe()["signal_resources"]["channels"]["delayed"]
            self.assertEqual(plan["samples_in_flight_per_world"], 10)
            self.assertEqual(plan["in_flight_payload_bytes"], 184320)
            self.assertEqual(
                env.advance(frames=9).stats()["pending_bytes"],
                plan["in_flight_payload_bytes"] + plan["in_flight_clock_bytes"],
            )

    @unittest.skipUnless(find_spec("mujoco"), "MuJoCo is optional")
    def test_local_spin_and_world_velocities(self):
        from opensentia.inspection import physics

        world = World(backend="mujoco", gravity=(0, 0, 0)).add(
            "offset",
            Body(
                "sphere",
                (0, 1, 1.1),
                angles_rad=(0, 0, np.pi / 2),
                angular_rad_s=(1, 0, 0),
                center_of_mass_m=(0, 0.01, 0),
            ),
        )
        with Scene(world, rig()).run(device="cpu") as env:
            body = physics(env)["bodies"]["offset"]
            np.testing.assert_allclose(body["angular_rad_s"], [0, 1, 0], atol=1e-12)
            np.testing.assert_allclose(body["velocity_m_s"], 0, atol=1e-12)
            np.testing.assert_allclose(
                body["center_of_mass_velocity_world_m_s"], [0, 0, 0.01], atol=1e-12
            )
