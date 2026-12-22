"""Declarative wiring. Reconstruction requires an explicit list of trusted implementations."""

from copy import deepcopy
from inspect import signature

from ..core.identity import identifier
from ..errors import SentiaError, require
from ..specs import number
from ..storage import canonical
from ..version import check_version
from .api import (
    API_VERSION,
    FLOW_VERSION,
    Preset,
    Sampling,
    check,
    descriptor,
    implementation_target,
    instance,
)


def resolve(item, trusted):
    """Match the recorded descriptor, allowing shorthand only for a unique identity."""
    expected = {"id": item} if isinstance(item, str) else item
    name = expected["id"]
    if "api" in expected:
        check_version(expected["api"], API_VERSION, "plugin.api", "PLUGIN_MISMATCH")
    requested = canonical(expected)
    candidates = [impl for impl in trusted if getattr(impl, "id", None) == name]
    require(
        candidates,
        "plugin",
        "Supply the trusted plugin class or configured instance explicitly.",
        "PLUGIN_MISSING",
        plugin=name,
    )
    matches = {}
    for impl in candidates:
        if isinstance(impl, type):
            config = expected.get("config", {})
            try:
                signature(impl).bind(**config)
            except TypeError:
                continue
            op = impl(**config)
        else:
            op = impl
        if "config" in expected and op.config != expected["config"]:
            continue
        info = descriptor(op)
        if not expected.keys() <= info.keys():
            continue
        if canonical({k: info[k] for k in expected}) == requested:
            # Never resolve a tie between distinct trusted classes or functions by order.
            # Runtime identity is used only for ambiguity detection, never serialized.
            matches.setdefault((canonical(info), implementation_target(op)), op)
    require(
        matches,
        "plugin",
        "Use the recorded API, version, configuration, implementation and resources.",
        "PLUGIN_MISMATCH",
        plugin=name,
    )
    require(
        len(matches) == 1,
        "plugin",
        "Supply the full plugin descriptor or a single trusted implementation.",
        "PLUGIN_AMBIGUOUS",
        plugin=name,
    )
    return next(iter(matches.values()))


class Flow:
    def __init__(self, policy="native"):
        check(
            policy in ("native", "mixed"),
            "Select native execution or explicitly allow mixed execution.",
        )
        self.policy = policy
        self.nodes = []
        self.exports = []
        self.presets = []

    @property
    def trusted(self):
        return [op for _, op in self.nodes] + list(self.presets)

    def add(
        self,
        op,
        inputs,
        *,
        name=None,
        names=None,
        joint=False,
        processing_ticks=0,
        delay_ticks=0,
        device="auto",
        origin_radius_m=0,
    ):
        op = instance(op)
        check(not isinstance(op, Preset), "Expand presets through pipeline.use().")
        check(
            isinstance(inputs, (list, tuple)) and inputs and len(set(inputs)) == len(inputs),
            "Supply distinct, named inputs.",
        )
        sources = [identifier(k) for k in inputs]
        check(
            device in ("auto", "cpu", "gpu") and type(joint) is bool,
            "Select a valid node device and view scope.",
        )
        for k, v in (("processing_ticks", processing_ticks), ("delay_ticks", delay_ticks)):
            number(v, k, 0, 10**8, integer=True)
        number(origin_radius_m, "origin_radius_m", 0, 100)
        check(
            not origin_radius_m or isinstance(op, Sampling),
            "Only a sampler accepts an origin radius.",
        )
        if isinstance(op, Sampling):
            check(
                len(sources) == 1
                and not joint
                and (names is None or set(names) == {"out"})
                and not processing_ticks
                and not delay_ticks
                and device == "auto",
                "Sampling replaces a source. Configure its timing and device on the sensor.",
            )
            if name is None and names is None:
                name = sources[0]
        check(name is None or names is None, "Choose a single name or a mapping of outputs.")
        if names is None:
            names = {"out": name or f"node{len(self.nodes) + 1}"}
        check(isinstance(names, dict) and names, "Name at least one output.")
        names = {identifier(k): identifier(v) for k, v in names.items()}
        self.nodes.append(
            (
                dict(
                    inputs=sources,
                    names=names,
                    joint=joint,
                    processing_ticks=processing_ticks,
                    delay_ticks=delay_ticks,
                    device=device,
                    origin_radius_m=origin_radius_m,
                ),
                op,
            )
        )
        return tuple(names.values())

    def export(self, *keys):
        for key in keys:
            if identifier(key) not in self.exports:
                self.exports.append(key)

    def to_dict(self):
        return dict(
            version=FLOW_VERSION,
            policy=self.policy,
            exports=list(self.exports),
            presets=[descriptor(p) for p in self.presets],
            nodes=[dict(**deepcopy(opts), plugin=descriptor(op)) for opts, op in self.nodes],
        )

    @classmethod
    def parse(cls, data, trusted):
        try:
            check_version(data.get("version"), FLOW_VERSION, "flow.version", "PLUGIN_INVALID")
            check(
                set(data) <= {"version", "policy", "exports", "presets", "nodes"},
                "Supply supported flow fields.",
            )
            f = cls(data.get("policy", "native"))
            for p in data.get("presets", []):
                f.presets.append(resolve(p, trusted))
            for node in data["nodes"]:
                args = dict(node)
                op = resolve(args.pop("plugin"), trusted)
                f.add(op, **args)
            check(isinstance(data["exports"], list), "Specify the exported channel names.")
            f.export(*data["exports"])
            return f
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise SentiaError(
                "PLUGIN_INVALID", "flow", "Check plugin parameters and named connections."
            ) from exc


class Pipeline:
    """A cursor over named channels in an observer graph. Native policy disallows device transfers."""

    def __init__(self, observer, target, policy=None):
        self._owner = observer
        if observer._flow is None:
            observer._flow = Flow(policy or "native")
        self.flow = observer._flow
        check(policy is None or policy == self.flow.policy, "Use one transfer policy per observer.")
        self.keys = (target,) if isinstance(target, str) else tuple(target)

    def branch(self):
        """Return a separate cursor sharing the same observer, graph and current upstream samples."""
        return Pipeline(self._owner, self.keys)

    def use(self, op, **kw):
        """Append a node and move to its outputs, or expand a configured preset.

        Node options include name or names, joint (default false), processing_ticks
        and delay_ticks (default zero) and device (auto, cpu or gpu). Sampling accepts
        origin_radius_m for bounded offsets. process and encode share this interface.
        """
        op = instance(op)
        if isinstance(op, Preset):
            check(not kw, "Configure a preset on its instance.")
            self.flow.presets.append(op)
            return op.expand(self) or self
        self.keys = self.flow.add(op, self.keys, **kw)
        return self

    def sampling(self, op, **options):
        """Attach a Sampling node to a single camera source before image formation."""
        check(isinstance(instance(op), Sampling), "Select a Sampling plugin.")
        return self.use(op, **options)

    process = use
    encode = use

    def export(self):
        """Authorize the current outputs for port delivery and return the owning Observer."""
        self.flow.export(*self.keys)
        return self._owner
