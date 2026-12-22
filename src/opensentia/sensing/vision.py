"""Per-view calibration, scheduled camera groups and device-resident pixel formats."""

from copy import copy
from dataclasses import dataclass

import numpy as np

from ..core.clock import CLOCK_HZ
from ..devices import DeviceArray, dispatch
from ..errors import require
from ..geometry.rotation import Pose
from ..rendering.config import validate_slots
from ..rendering.optics import calibrate, validate_rate
from ..rendering.pipeline import Renderer
from ..rendering.snapshot import observe

_MONO = """
@group(0) @binding(0) var<storage,read> rgb:array<u32>;
@group(0) @binding(1) var<storage,read_write> out:array<u32>;
fn code(i:u32)->u32{return (rgb[i/4u]>>((i%4u)*8u))&255u;}
@compute @workgroup_size(128)
fn mono(@builtin(global_invocation_id) p:vec3u){
    let j=p.x+131072u*p.y;
    if j>=arrayLength(&out){return;}
    var b=0u;
    for(var k=0u;k<4u;k++){
        let i=3u*(4u*j+k);
        let gray=(54u*code(i)+183u*code(i+1u)+19u*code(i+2u)+128u)>>8u;
        b|=gray<<(8u*k);
    }
    out[j]=b;
}
"""


def grayscale(rgb):
    if isinstance(rgb, DeviceArray):
        result = DeviceArray((*rgb.shape[:-1], 1), shared=rgb.shared)
        n = (result.nbytes + 511) // 512
        dispatch(_MONO, "mono", [rgb, result], (min(n, 1024), (n + 1023) // 1024, 1))
        return result
    return (((rgb.astype(np.uint16) @ np.array([54, 183, 19], np.uint16)) + 128) >> 8).astype(
        np.uint8
    )[..., None]


@dataclass
class Camera:
    width: int
    height: int
    tables: np.ndarray

    @property
    def focal(self):
        return float(self.tables[0, 0, 3])

    def pose(self, i=0):
        return Pose(self.tables[i, 3, :3], self.tables[i, :3, :3].T)

    def project(self, point, i=0):
        pose = self.pose(i)
        x, y, z = pose.orientation.T @ (point - pose.position)
        if y <= 0:
            return None
        fx, fy, cx, cy = self.tables[i, :, 3]
        return np.array([cx + fx * x / y, cy - fy * z / y])


class Views:
    def __init__(self, graph, key):
        self.graph = graph
        self.key = key
        self.spec = graph.outputs[key]
        self.names = tuple(graph.groups[key])
        self.eyes = tuple(range(len(self.names)))
        sensors = [graph.sensors[name] for name in self.names]
        self.indices = np.array([graph.index[s.frame] for s in sensors])
        self.size_px = self.spec.resolution
        self.intrinsics = np.array([s.intrinsics for s in sensors])
        self._table = np.empty((len(self.names), 4, 4))
        self._table[:, :, 3] = self.intrinsics

    def selected(self, indices):
        """Restrict a diagnostic pinhole to ordered source views."""
        result = copy(self)
        result.names = tuple(self.names[i] for i in indices)
        result.eyes = tuple(range(len(indices)))
        result.indices = self.indices[indices]
        result.intrinsics = self.intrinsics[indices]
        result._table = self._table[indices]
        return result

    def camera(self):
        self._table[:, :, :3] = self.graph.global_table[self.indices, :3, :].transpose(0, 2, 1)
        return Camera(*self.size_px, self._table)

    def calibration(self, *, render_plan=None):
        data = dict(
            views=self.names,
            size_px=self.size_px,
            intrinsics=self.intrinsics.tolist(),
            sampling="pixel center",
            projection="perspective",
        )
        if render_plan:
            data.update(calibrate(data, render_plan)[0])
        return data

    def capture(self, engine, renderer, *, isolate=None):
        return observe(engine, self.camera(), renderer=renderer, isolate=isolate)


def setup_renderer(graph, key, options, execution, worlds=1):
    s = graph.outputs[key]
    r = Renderer(options)
    cfg = r.config
    w = graph.world
    validate_slots(cfg, set(w.objects) | ({"floor"} if w.floor_z_m is not None else set()))
    r.attach(w.visuals)
    r.diagnostic = False
    r.output = execution["output"]
    if graph.spec._flow and cfg["backend"] == "wgpu" and r.output == "numpy":
        r.output = "device"
    r.rate = s.frequency
    r.noise = s.noise_std
    r.noise_seed = s.device_key
    views = Views(graph, key)
    count = len(views.eyes)
    require(
        cfg["dimension"] == 3 and (cfg["projection"] != "orthographic" or count == 1),
        "projection",
        "Use a 3D camera or a single orthographic view.",
    )
    if cfg["backend"] == "mitsuba" or cfg["projection"] == "orthographic" or r.optics:
        for fx, fy, cx, cy in views.intrinsics:
            require(
                fx == fy and (cx, cy) == tuple(v / 2 for v in s.resolution),
                "intrinsics",
                "Use centered square pixels with optics, orthographic rendering or transport.",
                "UNSUPPORTED_RENDER",
            )
        if r.optics:
            require(
                np.all(views.intrinsics == views.intrinsics[0]),
                "group",
                "Use independent streams for different optical histories.",
            )
            validate_rate(r.optics.control, w.physics_hz, s.frequency, s.phase_ticks)
    period = CLOCK_HZ // s.frequency
    r.check_layout(
        s.resolution,
        count,
        worlds,
        buffered=1 + (s.processing_ticks + s.delay_ticks + period - 1) // period,
    )
    return views, r


def convert(rgb, s):
    if s.color == "mono":
        rgb = grayscale(rgb)
    if not s.group:
        return rgb.reshape((len(rgb), *rgb.shape[-3:]))
    return rgb


def rgb_codes(values, renderer, std, rng):
    """The CPU sensor adds code noise after rendering. Wgpu already applied it."""
    if std and not (renderer and renderer.config["backend"] == "wgpu"):
        # Advance once per exposure, independently of the number of views.
        noise = np.random.default_rng(int(rng.integers(0, 2**63)))
        values = values + noise.normal(0, std, size=values.shape)
    if values.dtype != np.uint8:
        values = np.rint(values.clip(0, 255)).astype(np.uint8)
    return values
