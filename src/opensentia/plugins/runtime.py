"""Compile static signal graphs and publish authorized outputs at their simulated deadlines."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict

import numpy as np

from ..core.clock import timing_columns
from ..core.signals import OPTICS, derive, valid_image
from ..core.state import readonly
from ..devices import DeviceArray, host, pick, upload
from ..errors import SentiaError, require
from ..storage import canonical, sha
from .api import API_VERSION, FLOW_VERSION, Sampling, check, data_layout
from .node import Node


def _signal(layout, clock):
    item = dict(clock, **asdict(layout), kind="signal")
    if (
        layout.semantic in ("rgb", "gray")
        and layout.axes[-3:] == ("y", "x", "channel")
        and layout.dtype == "uint8"
        and layout.views
    ):
        item.update(
            kind="camera",
            color="rgb" if layout.shape[-1] == 3 else "mono",
            grouped=layout.grouped,
            **{k: v for k, v in (layout.calibration or {}).items() if k in OPTICS},
        )
        check(
            valid_image(item),
            "Provide sRGB code axes, a projection and finite [fx, fy, cx, cy] per named view.",
        )
    return item


class Runtime:
    def __init__(self, graphs, calibration, execution, sampled, camera_devices=None):
        self.graphs = graphs
        g = graphs[0]
        flow = g.spec._flow
        self.definition = flow.to_dict()
        self.nodes = []
        self.failed = self.closed = False
        try:
            self._compile(g, graphs, execution, sampled, camera_devices, calibration, flow)
        except BaseException:
            self.close()
            raise

    def _compile(self, g, graphs, execution, sampled, camera_devices, calibration, flow):
        self.execution = execution
        self.exports = flow.exports
        check(
            not execution["deterministic"] or all(p.deterministic for p in flow.trusted),
            "Use deterministic plugins or explicitly opt out of deterministic execution.",
        )
        self.aliases = {k: v.output for k, v in sampled.items()}
        check(self.exports, "Explicitly export at least one authorized channel.")
        self.routes: dict[str, list[Node]] = {}
        self.sources = {}
        self.devices = {}
        layouts = {}
        clocks = {}
        domains = {}
        definitions = {}
        for k, s in g.outputs.items():
            source = k
            cal = calibration["streams"][k]
            layout = sampled[k].layout if k in sampled else data_layout(s, cal)
            if k in sampled:
                alias = sampled[k].output
                check(
                    (alias == k or alias not in g.outputs) and alias not in layouts,
                    "Give each sampling output a unique name.",
                )
                k = alias
            layouts[k] = layout
            clocks[k] = {
                x: cal[x] for x in ("hz", "phase_ticks", "processing_ticks", "delay_ticks")
            }
            domains[k] = (
                cal["hz"],
                cal["phase_ticks"],
                s.kind == "imu",
                s.frame if s.kind == "echo" else None,
            )
            definitions[k] = (
                _signal(layout, clocks[k]) if k in self.aliases.values() else deepcopy(cal)
            )
            dev = "cpu" if s.kind in ("joint", "echo") else execution["sensors"]
            dev = (camera_devices or {}).get(k, dev)
            self.devices[k] = dev
            self.sources[k] = dict(layout=asdict(layout), clock=clocks[k], device=dev)
            if source in sampled:
                derive([cal], definitions[k], sampled[source].plan, sampled=True)
        pending = [(opts, op) for opts, op in flow.nodes if not isinstance(op, Sampling)]
        used = set(layouts)
        for opts, _ in pending:
            for name in opts["names"].values():
                check(name not in used, "Use distinct channel names.", channel=name)
                used.add(name)
        check(all(k in used for k in self.exports), "Export existing streams only.")
        while pending:
            index = next(
                (
                    i
                    for i, (opts, _) in enumerate(pending)
                    if all(k in layouts for k in opts["inputs"])
                ),
                None,
            )
            if index is None:
                raise SentiaError(
                    "PLUGIN_INVALID",
                    "plugin",
                    "Resolve missing inputs and cycles before sampling.",
                    pending=[p["inputs"] for p, _ in pending],
                )
            opts, op = pending.pop(index)
            keys = opts["inputs"]
            domain = domains[keys[0]]
            check(
                all(domains[k] == domain for k in keys),
                "Join only synchronous inputs with identical sample phases and warmup.",
            )
            check(
                domain[0] is None or domain[0] <= g.world.physics_hz or len(keys) == 1,
                "Use one input for oversampled waveform nodes.",
            )
            check(
                not execution["deterministic"] or op.deterministic,
                "Use deterministic plugins or explicitly opt out of deterministic execution.",
            )
            node = Node(
                opts, op, layouts, self.devices, graphs, execution, flow.policy, self.exports
            )
            self.nodes.append(node)
            for k in keys:
                self.routes.setdefault(k, []).append(node)
            done = max(clocks[k]["processing_ticks"] + clocks[k]["delay_ticks"] for k in keys)
            for k, layout in node.layouts.items():
                domains[k] = domain
                clocks[k] = dict(
                    hz=domain[0],
                    phase_ticks=domain[1],
                    processing_ticks=done + opts["processing_ticks"],
                    delay_ticks=opts["delay_ticks"],
                )
                layouts[k] = layout
                self.devices[k] = node.device
                definitions[k] = _signal(layout, clocks[k])
                derive(
                    [definitions[name] for name in keys],
                    definitions[k],
                    node.info,
                    stateful=op.stateful,
                )
        self.clocks = clocks
        self.echoes = {k: domains[k][3] for k in self.exports if domains[k][3] is not None}
        self.calibration = deepcopy(calibration)
        self.calibration["streams"] = {k: definitions[k] for k in self.exports}
        self.views = {
            k: tuple(definitions[k].get("views", ()))
            for k in self.exports
            if definitions[k].get("views")
        }
        self.calibration["default_camera"] = next(
            (k for k in self.exports if definitions[k]["kind"] == "camera"), None
        )
        # Expose only the mounting chain of exported views, never a host pose.
        linked = {
            f
            for item in self.calibration["streams"].values()
            for f in item.get("frames", ())
            if f in calibration["links"]
        }
        for k, names in self.views.items():
            frames = [g.sensors[name].frame for name in names if name in g.sensors]
            check(len(frames) == len(names), "Name only existing authorized views.")
            self.calibration["streams"][k]["frames"] = frames
            linked.update(frames)
        for item in self.calibration["streams"].values():
            item["frames"] = [f for f in item.get("frames", ()) if f in calibration["links"]]
        for name in list(linked):
            while parent := calibration["links"][name]["parent"]:
                linked.add(parent)
                name = parent
        self.calibration["links"] = {
            k: v for k, v in self.calibration["links"].items() if k in linked
        }
        self.layout = layouts
        self.sampling = {k: v.plan for k, v in sampled.items()}
        self.gpu = any(n.kernel for n in self.nodes)
        self.target = "cpu" if execution["output"] == "numpy" else "gpu"
        self.transfers = [
            dict(channel=k, source=self.devices[k], destination=self.target)
            for k in self.exports
            if self.devices[k] != self.target
        ]

    def plan(self, *, world=None):
        return dict(
            api=API_VERSION,
            version=FLOW_VERSION,
            definition=self.definition,
            device=self.execution["adapter"],
            deterministic=self.execution["deterministic"],
            sources=self.sources,
            sampling=self.sampling,
            nodes=[
                dict(
                    **n.info,
                    seeds=(n.seeds if world is None else n.seeds[world : world + 1]).tolist(),
                    timing={k: self.clocks[k] for k in n.layouts},
                )
                for n in self.nodes
            ],
            exports=self.exports,
            output=self.execution["output"],
            transfers=self.transfers,
            validation_bytes_per_device_event=4 if self.gpu else 0,
        )

    def report(self):
        return deepcopy(
            dict(
                plan=self.plan(),
                timings={
                    n.id: dict(submissions=n.calls, host_submit_ns=n.elapsed) for n in self.nodes
                },
            )
        )

    def guard(self):
        require(
            not self.failed and not self.closed,
            "flow",
            "Discard the failed or closed runtime. Restore a valid snapshot.",
            "PLUGIN_STOPPED",
        )

    def feed(self, key, value, ends, mask, starts=None):
        self.guard()
        try:
            return self._feed(
                self.aliases.get(key, key), value, ends, mask, ends if starts is None else starts
            )
        except Exception as exc:
            self.failed = True
            if isinstance(exc, SentiaError):
                raise
            raise SentiaError(
                "PLUGIN_FAILED",
                key,
                "Check the plugin implementation and input layout.",
                reason=str(exc),
            ) from exc

    def _feed(self, key, value, ends, mask, starts):
        if key not in self.routes and key not in self.exports:
            return []
        check(
            value.shape == (len(ends), *self.layout[key].shape)
            and value.dtype == self.layout[key].dtype
            and isinstance(value, DeviceArray) == (self.devices[key] == "gpu"),
            "Match the compiled sensory layout.",
            channel=key,
        )
        ready = [(key, value, starts)]
        outputs = []
        flag = None
        for channel, values, start in ready:
            if channel in self.exports:
                outputs.append((channel, values, start))
            for node in self.routes.get(channel, ()):
                check(channel not in node.inbox, "An input missed the synchronization deadline.")
                node.inbox[channel] = (values, start, ends, mask)
                if len(node.inbox) != len(node.inputs):
                    continue
                parts = [node.inbox[k] for k in node.inputs]
                node.inbox.clear()
                check(
                    all(np.array_equal(ends, p[2]) and np.array_equal(mask, p[3]) for p in parts),
                    "Join only rows from the same world and sample time.",
                )
                earliest = np.minimum.reduce([p[1] for p in parts])
                if node.kernel and flag is None:
                    flag = upload(np.zeros(1, "u4"))
                result = node.execute([p[0] for p in parts], ends, earliest, mask, flag)
                ready.extend((k, v, earliest) for k, v in result.items())
        if flag is not None:
            check(
                not int(flag.numpy()[0]),
                "Correct out-of-range device access or invalid plugin output.",
            )
        result = []
        for k, v, start in outputs:
            if self.target == "cpu":
                v = readonly(host(v))
            elif not isinstance(v, DeviceArray):
                v = upload(v, self.execution["output"] == "dlpack")
            elif self.execution["output"] == "dlpack":
                check(v.shared, "Use an exportable device allocation.")
            c = self.clocks[k]
            result.append((k, v, timing_columns(c, ends, start)))
        return result

    def recompute(self, target, source, pixels, start, end):
        """Execute only the stateless ancestors of an image on fresh plugin instances."""
        route = self.calibration["streams"][target]["provenance"]
        require(
            route["recompute"] == "stateless" and route["sources"] == [source],
            "stream",
            "Restore and replay the necessary signal history.",
            "RECOMPUTE_UNAVAILABLE",
        )
        flow = self.graphs[0].spec._flow
        chain = []
        needed = {target}
        for node in reversed(self.nodes):
            if needed.intersection(node.layouts):
                chain.append(node)
                needed.update(node.inputs)
        values = {source: pixels}
        flag = upload(np.zeros(1, "u4")) if any(n.kernel for n in chain) else None
        for prior in reversed(chain):
            op = next(p for opts, p in flow.nodes if opts == prior.opts)
            node = Node(
                prior.opts,
                op,
                self.layout,
                self.devices,
                self.graphs,
                self.execution,
                flow.policy,
                self.exports,
            )
            try:
                values.update(
                    node.execute(
                        [values[k] for k in node.inputs],
                        np.array([end], "i8"),
                        np.array([start], "i8"),
                        np.ones(1, bool),
                        flag,
                    )
                )
            finally:
                node.op.close()
        if flag is not None:
            check(not int(flag.numpy()[0]), "Correct invalid device output.")
        return host(values[target])[0]

    def deliver(self, delivery, key, values, timing):
        target = self.aliases.get(key, key)
        if target not in self.routes and target not in self.exports:
            return
        for i, row in enumerate(timing):
            val = values if len(timing) == 1 else pick(values, [i])
            for k, v, t in self.feed(key, val, row[1:2], np.ones(1, bool), row[:1]):
                delivery.enqueue(k, v, t)

    def replace(self, ids, source):
        self.guard()
        for node in self.nodes:
            node.replace(ids, source, self.graphs)

    def snapshot(self, store):
        self.guard()
        return dict(
            digest=sha(canonical(self.plan())), nodes=[n.snapshot(store) for n in self.nodes]
        )

    def restore(self, data):
        for n in self.nodes:
            n.reseed(self.graphs)
        require(
            sha(canonical(self.plan())) == data["digest"],
            "flow",
            "Restore identical plugin implementations, sampling plans and devices.",
            "PLUGIN_MISMATCH",
        )
        for n, s in zip(self.nodes, data["nodes"], strict=True):
            n.restore(s)

    def close(self):
        if not self.closed:
            self.closed = True
            with ExitStack() as cleanup:
                for p in self.graphs[0].spec._flow.trusted:
                    if p.kind in ("sampling", "preset"):
                        cleanup.callback(p.close)
                for n in self.nodes:
                    cleanup.callback(n.op.close)
                    n.kernel = n.states = None
                    n.inbox.clear()
