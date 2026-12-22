"""Public recipe discovery and platform boundary checks."""

import ctypes as ct
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opensentia import Scene, SentiaError, scene_schema
from opensentia.devices import _External, _import_memory


class PreflightTests(unittest.TestCase):
    def test_preflight_without_samples(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            recipe = scene_schema()["example"]
            rig = recipe.pop("observer")
            recipe["observers"] = {"main": rig, "slow": dict(rig, frequency=30)}
            path.write_text(json.dumps(recipe), encoding="utf8")
            with patch("opensentia.sensing.session.Session.__init__", side_effect=AssertionError):
                report = Scene.load(path).validate(device="cpu", output="numpy")
            with Scene.load(path).run(device="cpu", output="numpy") as env:
                for name, count in (("main", 4), ("slow", 2)):
                    self.assertEqual(env.plan(name).digest, report["plans"][name]["digest"])
                    if name == "main":
                        env.advance(frames=4)
                    self.assertEqual(len(env.read(observer=name)["rgb"].values), count)

    def test_fd_transfer_on_success_only(self):
        raw = SimpleNamespace(export=lambda: 23, allocation=4096)
        driver = Mock()
        with (
            patch("opensentia.devices.sys.platform", "linux"),
            patch("opensentia.devices.os.close") as close,
        ):
            for status in (0, 1):

                def receive(_, desc, code=status):
                    info = ct.cast(desc, ct.POINTER(_External)).contents
                    self.assertEqual(
                        (info.kind, info.handle, info.size, info.flags), (1, 23, 4096, 1)
                    )
                    return code

                driver.cuImportExternalMemory.side_effect = receive
                if status:
                    with self.assertRaises(SentiaError):
                        _import_memory(raw, driver, ct.c_void_p())
                    close.assert_called_once_with(23)
                else:
                    _import_memory(raw, driver, ct.c_void_p())
                    close.assert_not_called()
