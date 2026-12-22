"""Lower authorized camera-local plans to the existing geometric array sampler."""

import numpy as np

from ..core.identity import seed_for
from ..devices import DeviceArray, concatenate, pick
from ..sensing.arrays import ReceptorArray
from ..sensing.modalities import Sensor
from ..sensing.receptors import ArraySampler
from ..storage import canonical, sha
from .api import Layout, Sampling, check, data_layout, descriptor


class Sampled:
    span = 0

    def __init__(self, graph, key, op, execution, options, engine, opts):
        self.spec = s = graph.outputs[key]
        self.output = opts["names"]["out"]
        check(
            s.kind == "camera"
            and s.color == "rgb"
            and not s.noise_std
            and s.render is None
            and options.get("profile", "flat3d") == "flat3d"
            and set(options) <= {"profile", "backend", "device", "seed"}
            and options.get("seed", 0) == 0,
            "Use a plain RGB perspective source with flat3d. Configure response noise on the ray plan.",
        )
        cal = graph.calibration()["streams"][key]
        names = graph.groups[key]
        self.samplers = []
        self.offsets = []
        details = []
        self.rays = 0
        plan_shape = None
        for name in names:
            eye = graph.sensors[name]
            view = data_layout(eye, cal).with_changes(
                axes=("y", "x", "channel"),
                shape=tuple(cal["shape"][-3:]),
                views=(name,),
                calibration=dict(
                    intrinsics=[eye.intrinsics], size_px=s.resolution, projection="perspective"
                ),
            )
            a = op.plan(view)
            check(
                isinstance(a, ReceptorArray)
                and a.method == "direct"
                and np.all(np.linalg.norm(a.layout()[1], axis=1) <= opts["origin_radius_m"])
                and not np.any(a.exposure_ticks),
                "Request direct, instantaneous rays inside the authorized origin radius.",
            )
            n = len(a.directions)
            check(n * a.samples <= 2**22, "Reduce the number of rays per eye.")
            rays = a.rays()[:, :, 1, :3].reshape(-1, 3)
            fx, fy, cx, cy = eye.intrinsics
            w, h = s.resolution
            x, y, z = rays.T
            check(
                np.all(y > 0)
                and np.all(
                    (x * fx >= -cx * y)
                    & (x * fx < (w - cx) * y)
                    & (z * fy <= cy * y)
                    & (z * fy > (cy - h) * y)
                ),
                "Keep every sampled ray inside the authorized camera frustum.",
            )
            check(
                plan_shape in (None, (n, a.channels)),
                "Use matching receptor counts and channels per group.",
            )
            plan_shape = (n, a.channels)
            self.rays += n * a.samples
            details.append(dict(view=name, intrinsics=eye.intrinsics, **a.calibration()))
            if engine is not None:
                sensor = Sensor(
                    "receptors", eye.frame, receptors=a, frequency=eye.frequency, seed=eye.seed
                )
                self.samplers.append(ArraySampler(sensor, graph, engine, execution))
                self.offsets.append(np.uint32(seed_for(0, key, name, "ray")))
        self.base = np.uint32(s.device_key)
        self.layout = Layout(
            (("view",) if s.group else ()) + ("receptor", "channel"),
            ((len(names),) if s.group else ()) + plan_shape,
            "float32",
            "relative",
            "light_response",
            "linear",
            views=tuple(names),
            calibration=dict(eyes=details),
        )
        self.plan = dict(
            plugin=descriptor(op),
            source=key,
            rays=self.rays,
            method="direct",
            layout_sha256=sha(canonical(details)),
        )

    def sample(self, engine, graph, *, until=0, prior=None, seeds=None):
        rows = len(graph) if isinstance(graph, list) else 1
        bases = np.full(rows, self.base, "u4") if seeds is None else seeds
        arrays = [
            sampler.sample(engine, graph, seeds=bases + offset)
            for sampler, offset in zip(self.samplers, self.offsets, strict=True)
        ]
        shape = (rows, *self.layout.shape)
        if len(arrays) == 1:
            return arrays[0].reshape(shape)
        if not isinstance(arrays[0], DeviceArray):
            return np.stack(arrays, axis=1)
        joined = concatenate(arrays)
        if rows > 1:
            joined = pick(
                joined, [eye * rows + w for w in range(rows) for eye in range(len(arrays))]
            )
        return joined.reshape(shape)


def sampling(graph, execution, options, engine=None):
    result = {}
    for opts, op in graph.spec._flow.nodes:
        if isinstance(op, Sampling):
            key = opts["inputs"][0]
            check(
                key in graph.outputs and key not in result,
                "Attach at most one sampler to an existing camera group.",
            )
            result[key] = Sampled(graph, key, op, execution, options, engine, opts)
    return result
