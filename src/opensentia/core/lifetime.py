"""Bounded ownership for a running environment and its resources."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import wraps
from typing import Generic, TypeVar

from ..errors import require


def initializing(init):
    @wraps(init)
    def start(self, *args, **kwargs):
        self._begin()
        with self.committing():
            init(self, *args, **kwargs)

    return start


_E = TypeVar("_E")


class Lifetime(Generic[_E]):
    _execution: dict
    _engine: _E | None = None

    @property
    def engine(self) -> _E:
        engine = self._engine
        if engine is None:
            self.guard()
            raise RuntimeError("Environment initialization is incomplete.")
        return engine

    @engine.setter
    def engine(self, engine: _E) -> None:
        self._engine = engine

    def _begin(self):
        self.closed = False
        self._cleanup = ExitStack()

    @property
    def execution(self):
        """A detached report of selected devices, policies and fallback reasons."""
        return deepcopy(self._execution)

    def guard(self):
        require(
            not self.closed,
            "environment",
            "Start a new environment or restore a valid snapshot.",
            "ENVIRONMENT_CLOSED",
        )

    @contextmanager
    def committing(self):
        """Preflight errors can be retried. Stop on partial external or device failures."""
        try:
            yield
        except BaseException:
            self.close()
            raise

    def own(self, resource):
        self._cleanup.callback(resource.close)
        return resource

    def close(self):
        """Release environment resources once. Later simulation calls fail. Outstanding leases survive."""
        if not self.closed:
            self.closed = True
            try:
                self._cleanup.close()
            finally:
                for name in ("_queue", "cameras", "arrays", "history", "_receivers"):
                    if hasattr(self, name):
                        getattr(self, name).clear()
                self._engine = None

    def __enter__(self):
        self.guard()
        return self

    def __exit__(self, *exc):
        self.close()
