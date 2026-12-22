"""Enforce package boundaries, including imports inside functions."""

import ast
import unittest
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "opensentia"
LOW = {"errors", "specs", "storage", "version"}
ALLOWED = {
    "core": LOW | {"devices"},
    "devices": LOW,
    "geometry": LOW,
    "worlds": LOW | {"geometry", "core", "devices"},
    "rendering": LOW | {"geometry", "core", "devices"},
}


def dependencies(source):
    package = ".".join(source.relative_to(ROOT.parent).parent.parts)
    for node in ast.walk(ast.parse(source.read_text(encoding="utf8"))):
        if isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), package)
            if name == "opensentia":
                yield from (a.name for a in node.names)
            elif name.startswith("opensentia."):
                yield name.removeprefix("opensentia.")
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.startswith("opensentia."):
                    yield item.name.removeprefix("opensentia.")


class LayerTests(unittest.TestCase):
    def test_dependency_directions(self):
        graph = {}

        for path in ROOT.rglob("*.py"):
            parts = path.relative_to(ROOT).with_suffix("").parts
            owner = parts[0]
            graph[".".join(parts)] = deps = set(dependencies(path))
            for name in deps:
                target = name.split(".")[0]
                if owner in ALLOWED:
                    self.assertIn(target, ALLOWED[owner] | {owner}, (path, name))
                if owner in {"batch", "plugins"}:
                    self.assertNotIn(name, ("sensing.session", "connectors"), (path, name))
                if owner == "connectors":
                    self.assertNotEqual(target, "plugins", (path, name))
                if ".".join(parts) in {"sensing.arrays", "sensing.modalities"}:
                    self.assertIn(
                        target,
                        LOW
                        | {"core", "geometry"}
                        | ({"sensing"} if name == "sensing.arrays" else set()),
                        (path, name),
                    )
        # Includes lazy imports. Report the concrete path on any regression.
        TopologicalSorter(graph).prepare()
