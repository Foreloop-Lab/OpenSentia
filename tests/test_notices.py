"""Native inventory regression tests that do not require a Rust toolchain."""

import unittest
from unittest.mock import patch

from tools import notices


class NoticeTests(unittest.TestCase):
    def test_active_build_edges_and_proc_macros(self):
        packages = [
            {"id": name, "name": name, "version": "1.0.0", "source": "registry"}
            for name in ("derive", "build", "dev", "inactive")
        ]
        packages.append({"id": "root", "source": None})
        edges = [
            {"pkg": name, "dep_kinds": [{"kind": kind}]}
            for name, kind in (("derive", None), ("build", "build"), ("dev", "dev"))
        ]
        nodes = [{"id": "root", "deps": edges}, {"id": "build", "deps": edges[:1]}]
        nodes.append({"id": "derive", "deps": []})
        metadata = {"packages": packages, "resolve": {"root": "root", "nodes": nodes}}
        expected = {("derive", "1.0.0"), ("build", "1.0.0")}
        self.assertEqual(notices.resolved_packages(metadata), expected)
        output = (
            "root v1.0.0 (workspace)\n"
            "derive v1.0.0 (proc-macro)\n"
            "build v1.0.0\n"
            "derive v1.0.0 (proc-macro) (*)\n"
        )
        with patch.object(notices, "cargo", return_value=output):
            self.assertEqual(notices.audit_tree("target"), expected)

    def test_matching_but_incorrect_notice_and_generator_still_fail(self):
        wrong = notices.INTRO + "- | derive | 1.0.0 | MIT\n"
        with (
            patch.object(notices, "generate", return_value=wrong),
            patch.object(notices, "locked", return_value={("derive", "1.0.0"): "digest"}),
            patch.object(
                notices, "cargo", return_value="root v1.0.0\nderive v1.0.0 (proc-macro)\n"
            ),
            patch.object(notices, "FILE") as file,
        ):
            file.read_text.return_value = wrong
            with self.assertRaisesRegex(ValueError, "Wrong flags.*derive"):
                notices.verify()
            with self.assertRaisesRegex(ValueError, "Wrong flags.*derive"):
                notices.verify(write=True)
            file.write_text.assert_not_called()
