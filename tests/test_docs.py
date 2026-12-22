"""Verify the plain Markdown entry points in a source tree or an installed wheel."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import opensentia
from opensentia.cli import main


class DocumentationTests(unittest.TestCase):
    def test_local_reference(self):
        package = Path(opensentia.__file__).resolve().parent
        directory = package / "docs"
        index = directory / "INDEX.md"
        for args, expected in (([], index), (["--path"], directory)):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["docs", *args]), 0)
            self.assertEqual(Path(output.getvalue().strip()), expected)
        listing = index.read_text(encoding="utf8")
        for name in opensentia.__all__:
            self.assertIn(f"[`{name}`]", listing)
        self.assertIn(f"opensentia=={opensentia.__version__}", listing)
        for file in ("cli.md", "config.md", "interfaces.md", "observers.md"):
            self.assertTrue((directory / file).is_file())
        for file in ("stereo.py", "fork.py"):
            self.assertTrue((package / "examples" / file).is_file())

    def test_json_path(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["docs", "--path", "--json"]), 0)
        directory = Path(json.loads(output.getvalue())["path"])
        self.assertTrue(directory.is_absolute())
        self.assertTrue((directory / "INDEX.md").is_file())
