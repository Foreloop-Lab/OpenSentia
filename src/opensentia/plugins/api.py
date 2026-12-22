"""Public perception API. Plugins operate only on explicitly routed signal rows."""

import inspect
import marshal
import math
import re
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..core.clock import CLOCK_HZ
from ..core.signals import OPTICS
from ..errors import require
from ..storage import canonical, decode, sha
from ..version import DEFAULT_EXTENSION_VERSION, PERCEPTION_API, check_version
from ..version import FLOW_VERSION as FLOW_VERSION

API_VERSION = PERCEPTION_API


def check(value, remedy, field="plugin", **details):
    require(value, field, remedy, "PLUGIN_INVALID", **details)


def plugin_id(value):
    check(
        isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_-]*(?:\.[a-z][a-z0-9_-]*)+", value),
        "Use a namespaced identifier such as lab.vision.gray.",
        "id",
    )
    return value


@dataclass(frozen=True)
class Layout:
    """One sample, without a time or world dimension. Bounds are inclusive."""

    axes: tuple
    shape: tuple
    dtype: str
    unit: str
    semantic: str
    color_space: str = "none"
    bounds: tuple | None = None
    views: tuple = ()
    calibration: dict | None = None

    def __post_init__(self):
        for k in ("axes", "shape", "views"):
            object.__setattr__(self, k, tuple(getattr(self, k)))
        check(
            1 <= len(self.axes) == len(self.shape) <= 4
            and all(isinstance(a, str) and a for a in self.axes)
            and len(set(self.axes)) == len(self.axes)
            and all(type(n) is int and n > 0 for n in self.shape)
            and math.prod(self.shape) <= 2**29,
            "Declare one to four distinct, fixed sample axes.",
        )
        check(
            self.dtype in ("uint8", "float32")
            and all(isinstance(x, str) and x for x in (self.unit, self.semantic, self.color_space)),
            "Specify dtype, unit, meaning and color space.",
        )
        if self.dtype == "uint8" and self.bounds is None:
            object.__setattr__(self, "bounds", (0, 255))
        if self.bounds is not None:
            a, b = self.bounds
            check(
                math.isfinite(a)
                and math.isfinite(b)
                and a <= b
                and (self.dtype != "uint8" or 0 <= a <= b <= 255),
                "Specify finite ordered bounds.",
            )
        check(
            "view" not in self.axes or self.axes[0] == "view" and len(self.views) == self.shape[0],
            "Match the leading view axis to named cameras.",
        )
        check(
            all(isinstance(x, str) and x for x in self.views)
            and len(set(self.views)) == len(self.views),
            "Use distinct named views.",
        )
        check(
            self.calibration is None or isinstance(self.calibration, dict),
            "Supply a calibration mapping.",
        )
        canonical(self.calibration)

    def with_changes(self, **kw):
        """Return a new validated layout with the specified field replacements."""
        return replace(self, **kw)

    @property
    def size(self):
        """Number of scalar components in one sample, including any view axis."""
        return math.prod(self.shape)

    @property
    def grouped(self):
        """Whether the leading sample axis is the view axis."""
        return self.axes[0] == "view"


@dataclass(frozen=True)
class Context:
    """Node-local sample interval in ticks, optional eye and derived seed. No world access."""

    tick: int
    start_tick: int
    eye: str | None
    seed: int
    clock_hz: int = CLOCK_HZ

    @property
    def seconds(self):
        """Sample end time in simulated seconds."""
        return self.tick / self.clock_hz

    def rng(self, stream=0):
        """Return a fresh NumPy generator keyed by node seed, sample end tick and stream number."""
        return np.random.default_rng([self.seed, self.tick, stream])


@dataclass(frozen=True)
class WGSL:
    """An evaluate(i:u32) function and optional immutable float32 constants."""

    source: str
    constants: tuple = ()


class Plugin:
    id = ""
    api = API_VERSION
    version = DEFAULT_EXTENSION_VERSION
    deterministic = True
    stateful = False
    resources: dict[str, bytes | str | Path] = {}
    requires = ()

    def __init__(self, **config):
        self.config = decode(canonical(config))

    def close(self):
        """Release private host resources when the environment closes."""


class Sampling(Plugin):
    """Replace camera acquisition with a local receptor plan before rendering."""

    kind = "sampling"

    def plan(self, camera):
        """Return a ReceptorArray in the local coordinate system of this camera."""
        raise NotImplementedError


class Processor(Plugin):
    """A trusted transform of authorized samples with optional explicit, scoped history."""

    kind = "processor"

    def declare(self, inputs):
        """Map input layouts to one layout or named layouts. The default preserves a single input."""
        check(len(inputs) == 1, "Declare the output layout of a multi-input node.")
        return inputs[0]

    def prepare(self, inputs):
        """Prepare immutable tables once for this execution plan."""

    def initial(self):
        """Create independent state for one history scope. The default is an empty mapping."""
        return {}

    def run(self, values, context, state):
        """Map read-only NumPy inputs, sample context and mutable state to declared CPU outputs."""
        raise NotImplementedError

    def wgsl(self, inputs):
        """Return a WGSL compute description for these input layouts or None for CPU-only support."""
        return None

    def reset(self, state):
        """Return replacement state for a reset scope. The default calls initial()."""
        return self.initial()

    def snapshot(self, state):
        """Return serializable history for one scope. The default returns the state itself."""
        return state

    def restore(self, saved):
        """Reconstruct one history scope from saved data. The default returns the supplied data."""
        return saved


class Encoder(Processor):
    """A processing node whose output can change shape, representation and calibration."""

    kind = "encoder"


class Transducer(Processor):
    """A processing node that maps a sampled stimulus to a sensory response."""

    kind = "transducer"


class Preset(Plugin):
    """A reusable graph expansion into ordinary pipeline nodes and exports."""

    kind = "preset"

    def expand(self, pipeline):
        """Build a chain using the same public pipeline methods."""
        raise NotImplementedError


class _FunctionProcessor(Processor):
    """Only the decorator adapts a Python function into an implementation."""

    def __init__(self, name, fn, version, deterministic):
        super().__init__()
        self.id = name
        self.version = version
        self.deterministic = deterministic
        self._function = fn

    def run(self, values, context, state):
        return self._function(values[0])


def processor(name, *, version=DEFAULT_EXTENSION_VERSION, deterministic=True):
    """Decorate a pure one-array NumPy function that preserves its input layout."""

    def wrap(fn):
        check(inspect.isfunction(fn), "Decorate a Python function.")
        return _FunctionProcessor(name, fn, version, deterministic)

    return wrap


def instance(op):
    if isinstance(op, type) and issubclass(op, Plugin):
        op = op()
    check(isinstance(op, (Processor, Sampling, Preset)), "Use a declared perception plugin.")
    plugin_id(op.id)
    check_version(op.api, API_VERSION, "plugin.api", "PLUGIN_INVALID")
    check(
        isinstance(op.version, str)
        and op.version
        and type(op.deterministic) is bool
        and type(op.stateful) is bool,
        "Use a plugin version string and boolean capability flags.",
        plugin=op.id,
    )
    from importlib.util import find_spec

    for package in op.requires:
        require(
            find_spec(package) is not None,
            "requires",
            "Install the optional plugin dependency in your environment.",
            "PLUGIN_MISSING",
            dependency=package,
        )
    return op


def _capture(value, stack):
    # Do not hash object identities, repr strings, globals or interpreter state.
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return ["float", value.hex()]
    if type(value) is bytes:
        return ["bytes", sha(value)]
    if type(value) is tuple:
        return ["tuple", [_capture(v, stack) for v in value]]
    if isinstance(value, type) and issubclass(value, Plugin):
        return ["plugin", _implementation(value, stack)]
    check(
        False,
        "Use immutable scalar or tuple captures and defaults. Declare other parameters as plugin configuration or resources.",
        "capture",
        type=type(value).__name__,
    )


def _implementation(target, stack=()):
    check(target not in stack, "Avoid recursive plugin captures.", "capture")
    stack = (*stack, target)
    bases = []
    constants = {}
    if inspect.isfunction(target):
        functions: list = [target]
    else:
        # Include user-defined parents in resolution order, including super() calls.
        # Framework method semantics are versioned by the plugin API.
        for base in target.__bases__:
            if base not in (object, Plugin, Sampling, Processor, Encoder, Transducer, Preset):
                bases.append(_implementation(base, stack))
        functions = []
        for name, member in vars(target).items():
            if isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            if isinstance(member, property):
                functions.extend(f for f in (member.fget, member.fset, member.fdel) if f)
            elif inspect.isfunction(member):
                functions.append(member)
            elif name == "accepts":
                constants[name] = sha(canonical(member))
            elif not name.startswith("__") and name not in ("resources", "requires"):
                # A class body may bind factory parameters without creating a closure.
                constants[name] = _capture(member, stack)
    try:
        source = inspect.getsource(target).encode()
    except (OSError, TypeError):
        check(
            functions or bases, "Provide inspectable Python code for a reproducible implementation."
        )
        source = b"".join(marshal.dumps(f.__code__.replace(co_filename="")) for f in functions)
    parameters = []
    for f in functions:
        closure = {}
        for key, cell in zip(f.__code__.co_freevars, f.__closure__ or (), strict=True):
            try:
                value = cell.cell_contents
            except ValueError:
                check(False, "Initialize all captured parameters.", "capture")
            if key == "__class__" and value is target:
                continue
            closure[key] = _capture(value, stack)
        if closure or f.__defaults__ or f.__kwdefaults__:
            parameters.append(
                [
                    f.__name__,
                    closure,
                    _capture(f.__defaults__, stack),
                    {k: _capture(v, stack) for k, v in (f.__kwdefaults__ or {}).items()},
                ]
            )
    return sha(canonical([target.__qualname__, sha(source), bases, constants, parameters]))


def implementation_target(op):
    """Only explicitly decorated functions bypass ordinary class inspection."""
    return op._function if type(op) is _FunctionProcessor else type(op)


def descriptor(op) -> dict:
    op = instance(op)
    if type(op) is not _FunctionProcessor:
        # Parameters belong to config. Prepared caches belong only to the runtime copy.
        for name, value in vars(op).items():
            if name not in {
                "config",
                "resources",
                "requires",
                "id",
                "api",
                "version",
                "kind",
                "deterministic",
                "stateful",
            }:
                check(
                    name in op.config and canonical(value) == canonical(op.config[name]),
                    "Declare constructor parameters in config and build caches in prepare().",
                    "config",
                    parameter=name,
                )
    implementation = _implementation(implementation_target(op))
    resources = {}
    for name, value in op.resources.items():
        check(re.fullmatch(r"[\w.-]+", name), "Give each resource a logical name.")
        data = value if isinstance(value, bytes) else Path(value).read_bytes()
        resources[name] = sha(data)
    return dict(
        id=op.id,
        api=op.api,
        version=op.version,
        kind=op.kind,
        config=deepcopy(op.config),
        deterministic=op.deterministic,
        stateful=op.stateful,
        implementation_sha256=implementation,
        resources=resources,
        requires=list(op.requires),
        capabilities=[
            k
            for k, active in (
                ("numpy", isinstance(op, Processor) and type(op).run != Processor.run),
                ("wgsl", isinstance(op, Processor) and type(op).wgsl != Processor.wgsl),
                ("rays", isinstance(op, Sampling)),
                ("expand", isinstance(op, Preset)),
            )
            if active
        ],
    )


def data_layout(spec, cal):
    kind = spec.kind
    common = dict(shape=tuple(cal["shape"]), dtype=cal["dtype"])
    if kind == "camera":
        return Layout(
            (("view",) if spec.group else ()) + ("y", "x", "channel"),
            unit="code",
            semantic="rgb" if spec.color == "rgb" else "gray",
            color_space="sRGB",
            views=tuple(cal["views"]),
            calibration={k: deepcopy(cal[k]) for k in OPTICS if k in cal},
            **common,
        )
    if kind == "receptors":
        return Layout(
            ("receptor", "channel"),
            unit="relative",
            semantic="light_response",
            color_space="linear",
            calibration=spec.receptors.calibration(),
            **common,
        )
    units = {
        "imu": "m/s^2,rad/s",
        "joint": "joint position,velocity",
        "echo": "command",
        "sound": "relative",
        "touch": "Pa",
        "vibration": "relative",
    }
    return Layout(("component",), unit=units[kind], semantic=kind, **common)
