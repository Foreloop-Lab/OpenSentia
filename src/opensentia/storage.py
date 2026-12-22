"""Portable, fail-closed local records. A digest is not an external signature."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from .errors import SentiaError, require


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("ascii")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "json", "Remove duplicate keys.", "INVALID_JSON")
    return obj


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Only finite numbers are supported.")
    return number


def decode(data):
    try:
        return json.loads(
            data,
            object_pairs_hook=unique,
            parse_float=_finite,
            parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)),
        )
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise SentiaError("INVALID_JSON", "json", "Supply finite, valid JSON.") from exc


def recipe_yaml(data):
    """Allow a JSON-compatible YAML subset with no object tags or references."""
    import yaml

    class RecipeLoader(yaml.SafeLoader):
        def compose_node(self, parent, index):
            event = self.peek_event()
            if (
                self.check_event(yaml.AliasEvent)
                or getattr(event, "anchor", None)
                or getattr(event, "tag", None)
            ):
                raise SentiaError(
                    "INVALID_YAML", "recipe", "Use plain values without tags, anchors or aliases."
                )
            return super().compose_node(parent, index)

        def construct_mapping(self, node, deep=False):
            pairs = self.construct_pairs(node, deep=deep)
            require(
                all(type(k) is str for k, _ in pairs), "recipe", "Use string keys.", "INVALID_YAML"
            )
            return unique(pairs)

    try:
        obj = yaml.load(data, Loader=RecipeLoader)
        # Validate the JSON subset without sorting the declaration order of sensors.
        return decode(json.dumps(obj, allow_nan=False))
    except (ValueError, TypeError, yaml.YAMLError, RecursionError) as exc:
        raise SentiaError(
            "INVALID_YAML", "recipe", "Use finite JSON-compatible YAML values."
        ) from exc


def read(path):
    file = Path(path)
    data = file.read_bytes()
    return recipe_yaml(data) if file.suffix.lower() in (".yaml", ".yml") else decode(data)


def fresh(path):
    path = Path(path)
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise SentiaError(
            "OUTPUT_EXISTS",
            "out",
            "Choose a new directory. Existing work was preserved.",
            retry=True,
        ) from exc
    return path


def put(path, data, *, replace=False):
    if not isinstance(data, bytes):
        data = canonical(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace:
        require(not path.exists(), path.name, "Choose a new output.", "OUTPUT_EXISTS")
    digest = sha(data)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        require(
            sha(temp.read_bytes()) == digest, path.name, "Check the disk and rerun.", "WRITE_FAILED"
        )
        if replace:
            temp.replace(path)
        elif os.name == "nt":
            temp.rename(path)
        else:
            # Atomic create-if-missing on the same filesystem. No check/replace race.
            os.link(temp, path)
    except FileExistsError as exc:
        raise SentiaError("OUTPUT_EXISTS", path.name, "Choose a new output.") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return digest
