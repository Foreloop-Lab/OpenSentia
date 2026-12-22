"""The initial alpha uses distinct product, package and on-disk identities."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from opensentia import (
    Connector,
    Observer,
    Recording,
    Scene,
    SentiaError,
    Session,
    World,
    connect,
)
from opensentia.connectors import API_VERSION as CONNECTOR_API
from opensentia.plugins import API_VERSION, FLOW_VERSION, Processor, discover
from opensentia.version import RELEASE, SCHEMAS, Release, native_module, version_info


class VersionTests(unittest.TestCase):
    def test_release_forms_and_native_guard(self):
        for value in (RELEASE.product, RELEASE.python, RELEASE.cargo):
            self.assertEqual(Release.parse(value), RELEASE)
        self.assertLess(Release.parse("0.0.1alpha9"), Release.parse("0.0.1a10"))
        self.assertLess(Release.parse("0.0.1-beta.1"), Release.parse("0.0.1rc0"))
        self.assertLess(Release.parse("0.0.1rc1"), Release.parse("0.0.1"))
        with self.assertRaises(ValueError):
            Release.parse("0.0.1-alpha")
        native_module.cache_clear()
        with patch("opensentia.version.import_module", return_value=SimpleNamespace(VERSION="old")):
            self.assertFalse(version_info()["native_matches"])
            with self.assertRaises(SentiaError) as err:
                native_module()
            self.assertEqual(err.exception.details["code"], "NATIVE_MISMATCH")

    def test_recorded_contracts_and_rejected_revisions(self):
        rig = Observer.stereo(resolution=(64, 48))
        with (
            TemporaryDirectory() as tmp,
            Scene(World(backend="reference"), rig).run(device="cpu") as env,
        ):
            path = Path(tmp) / "new.osr"
            with env.record(path):
                env.read()
            rec = Recording(path)
            self.assertEqual(rec.schema, SCHEMAS["recording"])
            self.assertEqual(rec.calibration["schema"], SCHEMAS["observer"])
            self.assertTrue(rec.verify()["integrity"])
            state = env.snapshot()
            self.assertEqual(state["schema"], SCHEMAS["environment"])
            self.assertEqual(state["world"]["schema"], SCHEMAS["world-state"])
            self.assertEqual(state["world"]["world"]["schema"], SCHEMAS["world"])
            report = env.manifest()
            self.assertEqual(report["schema"], SCHEMAS["execution"])
            report["versions"]["schemas"].clear()
            self.assertEqual(env.manifest()["versions"]["schemas"], dict(SCHEMAS))
            with self.assertRaises(SentiaError) as error:
                Session.restore(dict(state, schema="opensentia.environment/v7"))
            self.assertEqual(error.exception.details["witness"]["expected"], SCHEMAS["environment"])
            path.write_text('{"schema":"opensentia.recording/v5"}\n', encoding="utf8")
            with self.assertRaises(SentiaError) as error:
                Recording(path)
            self.assertEqual(error.exception.details["witness"]["expected"], rec.schema)

    def test_scene_and_extension_contracts(self):
        class LegacyProcessor(Processor):
            id = "test.legacy"
            api = 1

        class LegacyConnector(Connector):
            id = "legacy"
            api = 1

            def send(self, packet):
                raise AssertionError("An incompatible connector must never receive a packet.")

        with TemporaryDirectory() as tmp:
            scene = Path(tmp) / "invalid.json"
            for body in ({}, {"schema": "opensentia.scene/v1"}):
                scene.write_text(json.dumps(body), encoding="utf8")
                with self.assertRaises(SentiaError) as error:
                    Scene.load(scene).run(device="cpu")
                self.assertEqual(error.exception.details["witness"]["expected"], SCHEMAS["scene"])
            scene.write_text('{"api":1,"plugins":[]}', encoding="utf8")
            with self.assertRaises(SentiaError):
                discover(scene)
        for value in (API_VERSION, FLOW_VERSION, CONNECTOR_API):
            self.assertIsInstance(value, str)
        with self.assertRaises(SentiaError):
            Observer.parse({"flow": {"version": 1, "exports": [], "nodes": []}})
        with self.assertRaises(SentiaError):
            Observer.stereo().use(LegacyProcessor())
        with Scene(World(backend="reference")).run(device="cpu") as env:
            with self.assertRaises(SentiaError) as error:
                connect(LegacyConnector(), calibration=env.calibration)
            self.assertEqual(error.exception.details["code"], "CONNECTOR_INVALID")
