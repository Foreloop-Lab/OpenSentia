"""A cooperative host-side consumer with no access to the simulation or its reader."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Condition, Thread, current_thread

from ..core.identity import FrameKey, identifier
from ..core.signals import Calibration, Source, select_calibration
from ..errors import require
from ..specs import number
from ..version import CONNECTOR_API, DEFAULT_EXTENSION_VERSION, SCHEMAS, check_version
from .packets import delivered

API_VERSION = CONNECTOR_API


class Connector:
    """Implement send on a trusted local consumer. Use finite timeouts for all external I/O."""

    id = ""
    version = DEFAULT_EXTENSION_VERSION
    api = API_VERSION
    kinds = ("camera",)
    modes = ("observe",)

    def open(self, context):
        """Acquire resources on the consumer thread."""

    def send(self, packet):
        """Consume one permitted Packet on the worker thread. Exceptions mark the connection failed."""
        raise NotImplementedError

    def close(self):
        """Release resources on the consumer thread."""


@dataclass(frozen=True)
class Context:
    """Public subscription, calibration, action permissions and request callback passed to open."""

    observer: str
    stream: str
    world: int
    views: tuple
    mode: str
    clock_hz: int
    calibration: dict
    actions: tuple
    binding: Source
    request_action: Callable = field(repr=False, compare=False)


@dataclass(frozen=True)
class ActionRequest:
    """A proposed command group tied to a specific exposure key, awaiting host action."""

    key: FrameKey
    commands: dict


def _route(plugin, cal, stream, observer, world, mode, views, actions):
    require(isinstance(plugin, Connector), "connector", "Supply a Connector instance.")
    check_version(plugin.api, API_VERSION, "connector.api", "CONNECTOR_INVALID")
    require(
        isinstance(plugin.id, str)
        and plugin.id
        and isinstance(plugin.version, str)
        and plugin.version
        and type(plugin).send != Connector.send,
        "connector",
        "Implement Connector.send and declare id and version.",
    )
    identifier(observer)
    number(world, "world", 0, 2**31 - 1, integer=True)
    require(
        mode in ("observe", "inspect", "interact") and mode in plugin.modes,
        "mode",
        "Choose a supported connector mode.",
        "CONNECTOR_DENIED",
    )
    require(isinstance(cal, Calibration), "calibration", "Supply a bound calibration.")
    check_version(cal.get("schema"), SCHEMAS["observer"], "calibration.schema")
    require(
        cal.get("observer") == observer and {"default_camera", "actions", "links"} <= cal.keys(),
        "calibration",
        "Supply public calibration for this observer.",
    )
    cal.verify(world)
    stream = cal["default_camera"] if stream is None else stream
    require(stream in cal["streams"], "stream", "Choose an authorized signal by name.")
    spec = cal["streams"][stream]
    require(spec["kind"] in plugin.kinds, "kind", "Select a stream supported by the connector.")
    names = tuple(spec.get("views", ()))
    selected = names if views is None else tuple(views)
    require(
        (selected or not names)
        and len(set(selected)) == len(selected)
        and set(selected) <= set(names)
        and (selected == names or spec["kind"] == "camera"),
        "views",
        "Select distinct synchronized camera views or keep the entire signal.",
    )
    allowed = tuple(actions)
    require(
        (bool(allowed) == (mode == "interact"))
        and len(allowed) == len(set(allowed))
        and set(allowed) <= cal["actions"].keys(),
        "actions",
        "Grant named actions only in interactive mode.",
        "CONNECTOR_DENIED",
    )
    scoped = deepcopy(spec) if selected == names else select_calibration(spec, selected)
    links = {}
    for k in scoped["frames"]:
        while k and k not in links:
            require(k in cal["links"], "frames", "Supply the complete local mounting chain.")
            link = links[k] = deepcopy(cal["links"][k])
            require(type(link.get("controlled")) is bool, "frames", "Use a calibrated frame.")
            k = link["parent"]
    public = dict(
        schema=cal["schema"],
        clock_hz=cal["clock_hz"],
        observer=observer,
        streams={stream: scoped},
        links=links,
        default_camera=stream if spec["kind"] == "camera" else None,
        actions={k: deepcopy(cal["actions"][k]) for k in allowed},
    )
    return stream, selected, allowed, public


class Connection:
    """One bound subscription, a latest-only queue, and a host-polled action mailbox."""

    def __init__(
        self,
        plugin,
        *,
        calibration,
        stream=None,
        observer="default",
        world=0,
        mode="observe",
        views=None,
        max_bytes=128 << 20,
        actions=(),
        allow_poses=False,
    ):
        stream, views, actions, public = _route(
            plugin, calibration, stream, observer, world, mode, views, actions
        )
        self.observer, self.stream, self.world, self.mode = observer, stream, world, mode
        self.binding = calibration.source
        self.spec = deepcopy(calibration["streams"][stream])
        self.views, self.actions = views, actions
        require(
            type(allow_poses) is bool, "allow_poses", "Use a boolean for relative pose consent."
        )
        self.allow_poses = allow_poses
        self.max_bytes = number(max_bytes, "max_bytes", 1, 2**63 - 1, integer=True)
        self._plugin = plugin
        self._condition = Condition()
        self._pending = self._active = self._action = self._last = None
        self._started = self._closing = self._closed = False
        self.error = None
        self._counts = dict(accepted=0, sent=0, replaced=0, rejected=0, actions=0)
        self._context = Context(
            observer,
            stream,
            world,
            views,
            mode,
            public["clock_hz"],
            public,
            actions,
            self.binding,
            self._request,
        )
        self._thread = Thread(target=self._run, name=f"connector-{plugin.id}", daemon=True)
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _run(self):
        cv = self._condition
        try:
            self._plugin.open(self._context)
            with cv:
                self._started = True
                cv.notify_all()
            while True:
                with cv:
                    cv.wait_for(lambda: self._pending is not None or self._closing)
                    if self._pending is None:
                        break
                    packet, self._pending = self._pending, None
                    self._active = packet
                    self._last = packet.key
                self._plugin.send(packet)
                with cv:
                    self._active = None
                    self._counts["sent"] += 1
                    cv.notify_all()
                del packet
        except Exception as exc:
            self.error = exc.with_traceback(None)
        finally:
            with cv:
                self._closing = True
                self._pending = self._active = self._action = None
                cv.notify_all()
            try:
                self._plugin.close()
            except Exception as exc:
                self.error = self.error or exc.with_traceback(None)
            with cv:
                self._closed = True
                cv.notify_all()

    def _offer(self, packet):
        cv = self._condition
        if packet.retained_bytes > self.max_bytes or not cv.acquire(False):
            self._counts["rejected"] += 1
            return False
        try:
            if self._closing or self.error:
                self._counts["rejected"] += 1
                return False
            if self._pending is not None:
                self._counts["replaced"] += 1
            self._pending = packet
            self._counts["accepted"] += 1
            cv.notify_all()
            return True
        finally:
            cv.release()

    def publish(self, sample, *, index=-1, poses=None):
        """Offer a row already obtained by the host. No device or network I/O here."""
        if sample is None or isinstance(sample, Mapping) and not sample:
            return False
        return self._offer(delivered(self, sample, index, poses))

    def publish_inspection(self, view):
        """Offer a host view or rerender to an inspection subscription, preserving provenance."""
        from .packets import diagnostic

        return self._offer(diagnostic(self, view))

    def wait_ready(self, timeout=5.0):
        """Wait up to timeout seconds and report whether the consumer has opened and is active."""
        with self._condition:
            self._condition.wait_for(lambda: self._started or self._closing, timeout)
            return self._started and not self._closing

    def flush(self, timeout=5.0):
        """Wait up to timeout seconds for a ready, idle worker. Return False on failure or timeout."""
        with self._condition:
            return (
                self._condition.wait_for(
                    lambda: (
                        self.error is not None
                        or (self._started and self._pending is None and self._active is None)
                    ),
                    timeout,
                )
                and self.error is None
            )

    def close(self, timeout=5.0):
        """Request shutdown and discard pending action requests. Return True after clean closure."""
        with self._condition:
            self._closing = True
            self._action = None
            self._condition.notify_all()
        if current_thread() != self._thread:
            self._thread.join(timeout)
        return self._closed and self.error is None

    def stats(self):
        """Return queue, delivery, error and retained byte counts under the connection lock."""
        with self._condition:
            return dict(
                self._counts,
                ready=self._started and not self._closing,
                pending=int(self._pending is not None),
                active=int(self._active is not None),
                closed=self._closed,
                failed=self.error is not None,
                retained_bytes=sum(
                    p.retained_bytes for p in (self._pending, self._active) if p is not None
                ),
            )

    def _request(self, commands, *, key):
        require(
            self.mode == "interact"
            and isinstance(commands, dict)
            and commands
            and commands.keys() <= set(self.actions),
            "actions",
            "Use only explicitly granted actions.",
            "CONNECTOR_DENIED",
        )
        request = ActionRequest(key, deepcopy(commands))
        with self._condition:
            if (
                self._closing
                or not isinstance(key, FrameKey)
                or key != self._last
                or key.source != "delivered"
            ):
                return False
            self._action = request
            self._counts["actions"] += 1
            return True

    def take_action(self):
        """Return only the latest request. Host must still authorize the current world and tick."""
        with self._condition:
            request, self._action = self._action, None
            return request if request and request.key == self._last else None

    def apply_pending(self, env, *, max_age_ticks):
        """Explicitly submit through the normal host actuator path on the simulation thread."""
        from ..batch import Batch

        number(max_age_ticks, "max_age_ticks", 0, 2**63 - 1, integer=True)
        request = self.take_action()
        if request is None:
            return False
        key = request.key
        if isinstance(env, Batch):
            i = key.world
            if (
                env.branch_id != key.branch_id
                or i >= env.count
                or env.generations[i] != key.generation
                or not 0 <= env.world_ticks[i] - key.end_tick <= max_age_ticks
            ):
                return False
            env.act(worlds=[i], **{k: [v] for k, v in request.commands.items()})
        else:
            if (
                key.world
                or key.generation
                or env.observer_branches.get(key.observer) != key.branch_id
                or not 0 <= env.tick - key.end_tick <= max_age_ticks
            ):
                return False
            env.port(key.observer).act(**request.commands)
        return True


def connect(plugin, **options) -> Connection:
    """Start a worker using connectors.Connection options. The host retains its port reader."""
    return Connection(plugin, **options)
