"""Product identity and independently versioned OpenSentia formats."""

import re
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType, ModuleType

from .errors import SentiaError, require


@dataclass(frozen=True, order=True)
class Release:
    """Numeric ordering across Cargo, distribution and product spellings."""

    numbers: tuple[int, int, int]
    stage: str
    serial: int

    @classmethod
    def parse(cls, value: str) -> "Release":
        match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-?(alpha|beta|rc|a|b)\.?(\d+))?", value)
        if match is None:
            raise ValueError(f"Unsupported OpenSentia release {value!r}.")
        major, minor, patch, stage, serial = match.groups()
        stage = {"a": "alpha", "b": "beta"}.get(stage, stage or "stable")
        release = cls((int(major), int(minor), int(patch)), stage, int(serial or 0))
        if value not in (release.cargo, release.python, release.product):
            raise ValueError(f"Noncanonical OpenSentia release {value!r}.")
        return release

    @property
    def base(self) -> str:
        return ".".join(map(str, self.numbers))

    @property
    def product(self) -> str:
        return self.base if self.stage == "stable" else f"{self.base}{self.stage}{self.serial}"

    @property
    def python(self) -> str:
        label = {"alpha": "a", "beta": "b"}.get(self.stage, self.stage)
        return self.base if self.stage == "stable" else f"{self.base}{label}{self.serial}"

    @property
    def cargo(self) -> str:
        return self.base if self.stage == "stable" else f"{self.base}-{self.stage}.{self.serial}"


def _release() -> Release:
    source = Path(__file__).resolve()
    manifest = source.parents[2] / "Cargo.toml"
    if manifest.is_file() and manifest.parent / "src" / "opensentia" == source.parent:
        import tomllib

        return Release.parse(
            tomllib.loads(manifest.read_text(encoding="utf8"))["package"]["version"]
        )
    return Release.parse(version("opensentia"))


RELEASE = _release()
__version__ = RELEASE.python
PRODUCT_VERSION = RELEASE.product

# Contract revisions stay fixed across product releases until their semantics change.
_INITIAL = "0.0.1alpha0"
PERCEPTION_API = _INITIAL
FLOW_VERSION = _INITIAL
CONNECTOR_API = _INITIAL
DEFAULT_EXTENSION_VERSION = _INITIAL
PROCEDURAL_VERSION = _INITIAL
SCHEMAS = MappingProxyType(
    {
        name: f"opensentia.{name}/{_INITIAL}"
        for name in (
            "scene",
            "world",
            "world-state",
            "environment",
            "batch",
            "execution",
            "observer",
            "recording",
            "mesh",
            "surface-rgb",
            "render",
            "transport-tiles",
            "cli",
            "benchmark",
            "physics",
        )
    }
)
IMPLEMENTATIONS = MappingProxyType(
    {
        "reference": f"analytic/{_INITIAL}",
        "canvas": f"opensentia-canvas/{_INITIAL}",
        "cpu": f"opensentia-cpu/{_INITIAL}",
        "wgpu": f"opensentia-wgpu/{_INITIAL}",
        "mitsuba": f"opensentia-mitsuba/{_INITIAL}",
    }
)


def check_version(
    actual: object, expected: str, field: str, code: str = "UNSUPPORTED_SCHEMA"
) -> None:
    if type(actual) is str and actual == expected:
        return
    raise SentiaError(
        code,
        field,
        f"Use {expected} or open the original input in its matching environment.",
        expected=expected,
        actual=actual
        if actual is None or type(actual) in (str, int, bool)
        else type(actual).__name__,
    )


@cache
def native_module() -> ModuleType:
    """Validate the compiled extension before any GPU operation or capsule export."""
    module = import_module("opensentia._gpu")
    actual = getattr(module, "VERSION", None)
    require(
        actual == RELEASE.cargo,
        "native",
        "Install the matching OpenSentia wheel or rebuild the local extension.",
        "NATIVE_MISMATCH",
        expected=RELEASE.cargo,
        actual=actual,
    )
    return module


def version_info() -> dict:
    """Return detached host diagnostics without creating a GPU context."""
    try:
        native = getattr(import_module("opensentia._gpu"), "VERSION", None)
    except (ImportError, OSError):
        native = None
    return dict(
        opensentia=PRODUCT_VERSION,
        distribution=__version__,
        native=native,
        expected_native=RELEASE.cargo,
        native_matches=native == RELEASE.cargo,
        schemas=dict(SCHEMAS),
        implementations=dict(IMPLEMENTATIONS),
        perception_api=PERCEPTION_API,
        connector_api=CONNECTOR_API,
        flow=FLOW_VERSION,
        procedural=PROCEDURAL_VERSION,
        default_extension=DEFAULT_EXTENSION_VERSION,
    )
