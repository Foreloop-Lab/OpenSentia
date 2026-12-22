"""Typed execution of one node, including isolated state and device leases."""

from copy import deepcopy
from dataclasses import asdict
from time import perf_counter_ns

import numpy as np

from ..core.identity import seed_for
from ..core.state import clone_array, decode_array, readonly
from ..devices import DeviceArray, host, upload
from ..storage import canonical
from .api import Context, Layout, Processor, check, descriptor


def _local(layout):
    if not layout.grouped:
        return layout
    return layout.with_changes(axes=layout.axes[1:], shape=layout.shape[1:], views=())


def _check_output(value, layout):
    check(
        isinstance(value, np.ndarray)
        and value.dtype == layout.dtype
        and value.shape == layout.shape,
        "Return a NumPy array matching the declared sample dtype and shape.",
    )
    if layout.dtype == "float32":
        check(np.isfinite(value).all(), "Return only finite signal values.")
    if layout.bounds is not None and (layout.dtype != "uint8" or layout.bounds != (0, 255)):
        a, b = layout.bounds
        check(value.min() >= a and value.max() <= b, "Respect the declared response bounds.")


def _save(value, store=clone_array):
    if isinstance(value, np.ndarray):
        check(
            value.dtype.kind in "fiub" and np.isfinite(value).all(),
            "Save finite numeric state arrays.",
        )
        return {"__array__": store(value)}
    if isinstance(value, dict):
        check(
            "__array__" not in value and all(isinstance(k, str) for k in value),
            "Use string state keys and reserve __array__ for arrays.",
        )
        return {k: _save(v, store) for k, v in value.items()}
    if isinstance(value, list):
        return [_save(v, store) for v in value]
    check(
        value is None or type(value) in (float, int, bool, str),
        "Use JSON values or numeric NumPy arrays for node state.",
    )
    canonical(value)
    return value


def _load(value):
    if isinstance(value, dict):
        if "__array__" in value:
            return decode_array(value["__array__"]).copy()
        return {k: _load(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_load(v) for v in value]
    return value


class Node:
    def __init__(self, opts, op, layouts, devices, graphs, execution, policy, exports):
        self.opts = opts
        self.op = op = deepcopy(op)
        try:
            self._compile(opts, op, layouts, devices, graphs, execution, policy, exports)
        except BaseException:
            self.op.close()
            raise

    def _compile(self, opts, op, layouts, devices, graphs, execution, policy, exports):
        identity = descriptor(op)
        self.inputs = opts["inputs"]
        self.names = opts["names"]
        self.id = next(iter(sorted(self.names.values())))
        self.inbox = {}
        self.calls = self.elapsed = 0
        self.worlds = len(graphs)
        raw = tuple(deepcopy(layouts[k]) for k in self.inputs)
        self.eyes = raw[0].views if raw[0].grouped and not opts["joint"] else ()
        self.views = len(self.eyes) or 1
        if not opts["joint"]:
            check(
                all(x.views == raw[0].views and x.grouped == raw[0].grouped for x in raw),
                "Select joint=True to combine distinct eyes.",
            )
        ins = tuple(_local(x) for x in raw) if self.eyes else raw
        if getattr(op, "accepts", None):
            check(
                len(ins) == len(op.accepts)
                and all(
                    all(getattr(x, k, None) == v for k, v in req.items())
                    for x, req in zip(ins, op.accepts, strict=True)
                ),
                "Match plugin input axes, semantic, dtype, units and color space.",
                plugin=op.id,
            )
        declared = op.declare(deepcopy(ins))
        self.local = {"out": declared} if isinstance(declared, Layout) else declared
        check(
            isinstance(self.local, dict)
            and self.local.keys() == self.names.keys()
            and all(isinstance(layout, Layout) for layout in self.local.values()),
            "Match declared and connected output names.",
        )
        self.layouts = {}
        for port, layout in self.local.items():
            if self.eyes:
                check(
                    not layout.grouped and not layout.views,
                    "Leave the per-eye view axis to the runtime.",
                )
                layout = layout.with_changes(
                    axes=("view", *layout.axes), shape=(self.views, *layout.shape), views=self.eyes
                )
            check(
                set(layout.views) <= set(v for x in raw for v in x.views),
                "Only propagate input view names to output calibration.",
            )
            self.layouts[self.names[port]] = layout
        self.reseed(graphs)
        op.prepare(deepcopy(ins))
        gpu = execution["sensors"] == "gpu"
        device = opts["device"]
        shader = op.wgsl(ins) if gpu and device != "cpu" else None
        if device == "auto":
            device = "gpu" if gpu and (shader is not None or policy == "native") else "cpu"
        self.device = device
        self.kernel = None
        self.states = None
        self.transfers = []
        check(
            policy == "mixed" or device == ("gpu" if gpu else "cpu"),
            "Use a native implementation or explicitly enable policy='mixed'.",
        )
        for k in self.inputs:
            if devices[k] != device:
                check(policy == "mixed", "Explicitly allow CPU/GPU transfers with policy='mixed'.")
                self.transfers.append(dict(input=k, source=devices[k], destination=device))
        if device == "gpu":
            from .gpu import Kernel

            check(
                shader is not None and len(self.local) == 1,
                "Supply one WGSL output or enable mixed mode for a CPU node.",
                plugin=op.id,
            )
            self.kernel = Kernel(
                ins,
                next(iter(self.local.values())),
                shader,
                self.worlds,
                self.views,
                op.stateful,
                execution["output"] == "dlpack" and self.id in exports,
            )
        else:
            check(
                type(op).run != Processor.run,
                "Provide a NumPy implementation or select GPU execution.",
            )
            if op.stateful:
                self.states = [[deepcopy(op.initial()) for _ in range(self.views)] for _ in graphs]
        self.info = dict(
            **opts,
            plugin=identity,
            backend=device,
            transfers=self.transfers,
            outputs={k: asdict(v) for k, v in self.layouts.items()},
            shader_sha256=self.kernel.digest if self.kernel else None,
            scope="eye" if self.eyes else "joint" if opts["joint"] else "stream",
        )

    def reseed(self, graphs):
        self.seeds = np.array(
            [
                [
                    g.scoped_seed(seed_for(g.seed, "plugin", self.id, self.op.id, eye))
                    for eye in (self.eyes or ("shared",))
                ]
                for g in graphs
            ],
            "u4",
        )

    def execute(self, values, ticks, starts, mask, flag):
        begin = perf_counter_ns()
        if self.kernel:
            arrays = [x if isinstance(x, DeviceArray) else upload(x) for x in values]
            data = self.kernel.run(arrays, ticks, self.seeds, mask, flag)
            outputs = {self.id: data.reshape((self.worlds, *self.layouts[self.id].shape))}
        else:
            arrays = [host(x) for x in values]
            outputs = {
                k: np.zeros((self.worlds, *v.shape), dtype=v.dtype) for k, v in self.layouts.items()
            }
            for w in np.flatnonzero(mask):
                for e in range(self.views):
                    index = (w, e) if self.eyes else w
                    ctx = Context(
                        int(ticks[w]),
                        int(starts[w]),
                        self.eyes[e] if self.eyes else None,
                        int(self.seeds[w, e]),
                    )
                    state = self.states[w][e] if self.states is not None else None
                    values = tuple(readonly(a[index]) for a in arrays)
                    result = self.op.run(values, ctx, state)
                    if isinstance(result, np.ndarray):
                        result = {"out": result}
                    check(
                        isinstance(result, dict) and result.keys() == self.names.keys(),
                        "Produce exactly the declared output ports.",
                    )
                    for port, array in result.items():
                        _check_output(array, self.local[port])
                        outputs[self.names[port]][index] = array
        self.elapsed += perf_counter_ns() - begin
        self.calls += 1
        return outputs

    def replace(self, ids, source, graphs):
        check(not self.inbox, "Finish synchronized input delivery before replacing worlds.")
        self.reseed(graphs)
        if self.kernel:
            self.kernel.replace(ids, source)
        if self.states is not None:
            for i in ids:
                for e in range(self.views):
                    self.states[i][e] = (
                        deepcopy(self.op.reset(self.states[i][e]))
                        if source is None
                        else self.op.restore(_load(_save(self.op.snapshot(self.states[source][e]))))
                    )

    def snapshot(self, store):
        check(not self.inbox, "Finish synchronized input delivery before taking a snapshot.")
        if self.states is not None:
            return [[_save(self.op.snapshot(s), store) for s in row] for row in self.states]
        if self.kernel and self.op.stateful:
            return dict(
                valid=self.kernel.valid.tolist(),
                prior=None if self.kernel.prior is None else store(self.kernel.prior),
            )
        return None

    def restore(self, data):
        if self.states is not None:
            check(
                len(data) == self.worlds and all(len(x) == self.views for x in data),
                "Restore matching world and view states.",
            )
            self.states = [[self.op.restore(_load(s)) for s in row] for row in data]
        elif self.kernel and self.op.stateful:
            self.kernel.valid[:] = data["valid"]
            self.kernel.prior = None if data["prior"] is None else decode_array(data["prior"])
            if self.kernel.prior is not None:
                check(
                    self.kernel.prior.shape == self.kernel.shape
                    and self.kernel.prior.dtype == np.float32,
                    "Restore the original device history layout.",
                )
