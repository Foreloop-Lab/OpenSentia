"""Copy-on-resume checkpoints for independent scalar path-tracing tiles."""

import re
from pathlib import Path

import numpy as np

from ..errors import SentiaError, require
from ..specs import fields, number
from ..storage import fresh, put, read, sha
from ..version import SCHEMAS, check_version

SCHEMA = SCHEMAS["transport-tiles"]


class Tiles:
    def __init__(self, out, *, prior=None, limit=None):
        self.folder = fresh(out)
        self.source = None if prior is None else Path(prior)
        self.index = {}
        self.accepted = {}
        self.reused = 0
        self.computed = 0
        self.limit = None if limit is None else number(limit, "limit", 0, 10**8, integer=True)
        self.binding = None

    def bind(self, digest):
        require(
            self.binding is None,
            "binding",
            "Use one checkpoint per exposure.",
            "CHECKPOINT_MISMATCH",
        )
        self.binding = digest
        if self.source is not None:
            require(
                self.source.is_dir()
                and not self.source.is_symlink()
                and not (self.source / "checkpoint.json").is_symlink()
                and not self.folder.resolve().is_relative_to(self.source.resolve()),
                "prior",
                "Use an independent original tile directory.",
                "CHECKPOINT_MISMATCH",
            )
            old = read(self.source / "checkpoint.json")
            if isinstance(old, dict):
                check_version(old.get("schema"), SCHEMA, "prior.schema", "CHECKPOINT_MISMATCH")
            fields(old, ("schema", "binding", "tiles", "reused", "computed", "status"), "prior")
            require(
                old["binding"] == digest and isinstance(old["tiles"], dict),
                "binding",
                "Match the exposure, assets, renderer, settings and random stream.",
                "CHECKPOINT_MISMATCH",
            )
            self.index = dict(old["tiles"])
        self._record("running")

    def _record(self, status):
        put(
            self.folder / "checkpoint.json",
            dict(
                schema=SCHEMA,
                binding=self.binding,
                tiles=self.accepted,
                computed=self.computed,
                reused=self.reused,
                status=status,
            ),
            replace=True,
        )

    @staticmethod
    def _key(index, rect, seed):
        x, y, w, h = rect
        return f"eye-{index}-x{x}-y{y}-{w}x{h}-s{seed}.f32"

    def read(self, index, rect, seed):
        key = self._key(index, rect, seed)
        if key not in self.index:
            if self.limit is not None and self.computed >= self.limit:
                self._record("paused")
                raise SentiaError(
                    "BUDGET_EXHAUSTED",
                    "tiles",
                    "Resume the validated tiles in a new directory.",
                    retry=True,
                )
            return None
        digest = self.index.pop(key)
        path = self.source / key
        size = rect[2] * rect[3] * 12
        require(
            path.is_file()
            and not path.is_symlink()
            and path.resolve().parent == self.source.resolve()
            and path.stat().st_size == size,
            "tile",
            "Restore the expected tile size and location.",
            "INTEGRITY_ERROR",
        )
        raw = path.read_bytes()
        require(
            isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest) and sha(raw) == digest,
            "tile",
            "Restore the original tile bytes.",
            "INTEGRITY_ERROR",
        )
        array = np.frombuffer(raw, dtype="<f4").reshape(rect[3], rect[2], 3)
        require(np.isfinite(array).all(), "tile", "Use finite linear radiance.", "INTEGRITY_ERROR")
        self.accepted[key] = put(self.folder / key, raw)
        self.reused += 1
        self._record("running")
        return array

    def write(self, index, rect, seed, value):
        key = self._key(index, rect, seed)
        self.accepted[key] = put(
            self.folder / key, np.ascontiguousarray(value, dtype="<f4").tobytes()
        )
        self.computed += 1
        self._record("running")

    def finish(self):
        require(
            not self.index,
            "tiles",
            "Remove unexpected tile entries by restoring the prior checkpoint.",
            "INTEGRITY_ERROR",
        )
        self._record("complete")
