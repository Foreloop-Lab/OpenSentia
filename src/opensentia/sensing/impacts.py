"""Compact MuJoCo Warp force increments into a bounded, shared source history."""

import math

import mujoco_warp as mjw
import numpy as np
import warp as wp

from ..core.clock import CLOCK_HZ
from ..devices import upload
from .sound import MODES, SPEED_M_S, SUPPORT_S


@wp.kernel(enable_backward=False)
def _collect(
    n: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    g: wp.array(dtype=wp.vec2i),
    points: wp.array(dtype=wp.vec3),
    forces: wp.array(dtype=wp.spatial_vector),
    modes: wp.array(dtype=wp.vec2),
    mount: int,
    dt: float,
    smoothing: float,
    area: float,
    previous: wp.array(dtype=float),
    current: wp.array(dtype=wp.vec4),
    ring: wp.array(dtype=float),
    slot: int,
):
    # A single small deterministic reduction avoids order-dependent atomic sums.
    size = modes.shape[0]
    normal = float(0.0)
    for i in range(wp.min(n[0], forces.shape[0])):
        f = forces[i][0]
        if f > 0.0:
            a = ids[g[i][0]]
            b = ids[g[i][1]]
            if a == mount or b == mount:
                normal += f
            j = wp.min(a, b) * size + wp.max(a, b)
            p = points[i]
            current[j] = current[j] + wp.vec4(p[0], p[1], p[2], 1.0) * f
    count = int(0)
    for j in range(current.shape[0]):
        v = current[j]
        f = v[3]
        impulse = (f - previous[j]) * dt
        if impulse >= 0.00001:
            a = j // size
            b = j % size
            base = slot + 1 + 8 * count
            ring[base] = v[0] / f
            ring[base + 1] = v[1] / f
            ring[base + 2] = v[2] / f
            ring[base + 3] = impulse
            ring[base + 4] = wp.sqrt(modes[a][0] * modes[b][0])
            ring[base + 5] = wp.sqrt(modes[a][1] * modes[b][1])
            ring[base + 6] = float(a == mount or b == mount)
            count += 1
        previous[j] = f
        current[j] = wp.vec4(0.0)
    ring[slot] = float(count)
    ring[0] = ring[0] + (normal / area - ring[0]) * smoothing


class ImpactBuffer:
    def __init__(self, engine, spec):
        self.engine = engine
        self.period = CLOCK_HZ // engine.hz
        self.length = (
            2 + math.ceil((SUPPORT_S + spec.audio_range_m / SPEED_M_S) * engine.hz)
            if spec.kind == "sound"
            else 2 + math.ceil(SUPPORT_S * engine.hz)
        )
        n = len(engine.names)
        cap = engine.d.naconmax
        self.width = 1 + 8 * min(cap, n * n)
        self.mount = -1 if spec.kind == "sound" else engine.names.index(spec.contact_mount)
        self.smoothing = (
            -math.expm1(-1 / (engine.hz * spec.response_s)) if spec.kind == "touch" else 0.0
        )
        self.area = spec.pressure_area_m2 if spec.kind == "touch" else 1.0
        modes = [
            MODES[engine.world.objects[k].profile if k in engine.world.objects else "hard"]
            for k in engine.names
        ]
        with wp.ScopedDevice(engine.device):
            self.ids = wp.array(engine.geometry.owners, dtype=int)
            self.modes = wp.array(modes, dtype=wp.vec2)
            self.previous = wp.zeros(n * n, dtype=float)
            self.current = wp.zeros(n * n, dtype=wp.vec4)
            self.indices = wp.array(np.arange(cap, dtype=np.int32), dtype=int)
            self.forces = wp.empty(cap, dtype=wp.spatial_vector)
            self.ring = upload(np.zeros(1 + self.length * self.width, "f4"), shared=True)
            self._memory = self.ring.warp_view()

    def observe(self):
        e = self.engine
        d = e.d
        with wp.ScopedDevice(e.device):
            e._refresh()
            mjw.contact_force(e.m, d, self.indices, False, self.forces)
            wp.launch(
                _collect,
                1,
                [
                    d.nacon,
                    self.ids,
                    d.contact.geom,
                    d.contact.pos,
                    self.forces,
                    self.modes,
                    self.mount,
                    1 / e.hz,
                    self.smoothing,
                    self.area,
                    self.previous,
                    self.current,
                    self._memory,
                    1 + e.tick % self.length * self.width,
                ],
            )
            e.validate()
            wp.synchronize_stream(e.device.stream)

    def snapshot(self):
        return dict(previous=self.previous.numpy().tolist(), ring=self.ring.numpy().tolist())

    def restore(self, state):
        self.previous.assign(np.asarray(state["previous"], "f4"))
        self.ring.write(np.asarray(state["ring"], "f4"))
