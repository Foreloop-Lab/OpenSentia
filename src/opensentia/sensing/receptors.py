"""Directional light receptors. Integrate angular samples in linear RGB."""

from pathlib import Path

import numpy as np

from ..core.clock import CLOCK_HZ
from ..devices import DeviceArray, dispatch, upload
from ..errors import require
from ..geometry.color import to_linear
from ..geometry.intersect import cast, unit
from ..geometry.materials import bind, material
from ..geometry.mesh import triangles
from ..rendering.pipeline import Renderer
from ..rendering.snapshot import freeze, observe
from .vision import Camera


def _faces():
    faces = []
    for d in np.vstack((np.eye(3), -np.eye(3))):
        x = np.cross(d, [0, 0, 1] if not d[2] else [0, 1, 0])
        faces.append([x, d, np.cross(x, d)])
    return np.array(faces)


FACES = _faces()


def _hierarchy(scene, colors):
    # Stackless, object-local trees. Moving a body changes only its pose buffer.
    nodes = []
    vertices = []
    offsets = []

    def build(points):
        index = len(nodes)
        lo = points.min(axis=(0, 1)) - 1e-6
        hi = points.max(axis=(0, 1)) + 1e-6
        nodes.append(None)
        start = len(vertices)
        count = len(points)
        if count > 6:
            center = points.mean(axis=1)
            order = np.argsort(center[:, np.argmax(np.ptp(center, axis=0))])
            build(points[order[: count // 2]])
            build(points[order[count // 2 :]])
            count = 0
        else:
            vertices.extend(points)
        nodes[index] = [[*lo, len(nodes)], [*hi, count], [start, 0, 0, 0]]

    for solid, color in zip(scene.solids, colors, strict=True):
        start = len(nodes)
        mesh = triangles(solid)
        if solid.kind != "plane" and len(mesh.triangles):
            build(mesh.positions[mesh.triangles])
        offsets.append([[*color, start], [len(nodes), int(solid.kind == "plane"), 0, 0]])

    def pack(rows):
        if not len(rows):
            return np.zeros((1, 4), "f4")
        a = np.asarray(rows, "f4").reshape(-1, len(rows[0][0]))
        return np.pad(a, ((0, 0), (0, 4 - a.shape[1])))

    return upload(pack(offsets)), upload(pack(nodes)), upload(pack(vertices))


class ArraySampler:
    def __init__(self, s, g, engine, execution, *, worlds=None):
        self.spec = s
        self.noise_key = s.device_key
        self.layout = a = s.receptors
        self.rays = a.rays()
        self.output = execution["output"]
        self.gpu = execution["render"] == "gpu"
        durations, noise = a.timing()
        self.span = int(durations.max())
        self.step = g.step_ticks
        require(
            self.span < CLOCK_HZ // s.frequency and np.all(durations % self.step == 0),
            "exposure_ticks",
            "Use whole physics steps shorter than the sampling interval.",
        )
        self.windows = durations.astype(int)
        self.std = np.hypot(noise, s.noise_std)
        self.adjust = self.span or np.any(self.std) or s.quantization
        if self.adjust and self.gpu:
            self.coeff = upload(np.column_stack((durations, self.std)).astype("f4"))
        self.bound = None
        self.tree = None
        require(
            s.render != "realtime" or self.gpu,
            "render",
            "Choose GPU rendering for realtime environment maps.",
        )
        profile = s.render or "flat3d"
        self.render = Renderer(
            dict(
                profile=profile,
                backend="wgpu" if self.gpu else "cpu",
                device="gpu" if self.gpu else "cpu",
            )
        )
        if a.method == "environment":
            self.render.diagnostic = False
            self.render.attach(g.world.visuals)
            self.render.output = "device" if self.gpu else "numpy"
            self.render.check_layout(
                (a.face_px, a.face_px), 6, worlds or getattr(engine, "count", 1)
            )
        else:
            require(
                not any(m.animated for m in g.world.visuals.values()),
                "receptors",
                "Select rigid geometry or environment sampling.",
            )
        if self.gpu:
            self.kernel = Path(__file__).with_name("receptors.wgsl").read_text(encoding="utf8")
            self.directions = upload(self.rays)
            self.empty = upload(np.zeros(4, "f4"))

    def cube(self, engine, poses):
        res = self.layout.face_px
        table = np.empty((len(poses), 6, 4, 4), "f4")
        table[:, :, :3, :3] = FACES
        table[:, :, :, 3] = res / 2
        for j, p in enumerate(poses):
            table[j, :, :3, :3] = FACES @ p.orientation.T
            table[j, :, 3, :3] = p.position + p.orientation @ self.rays[0, 0, 0, :3]
        return observe(
            engine,
            Camera(res, res, table[0]),
            renderer=self.render,
            cameras=table if len(poses) > 1 else None,
        ).rgb

    def direct(self, engine):
        resident = hasattr(engine, "gather") and self.gpu
        if not resident or self.bound is None:
            base = engine.host if resident else engine
            scene, cfg = bind(
                freeze(base), engine.names, self.render.config, visuals=engine.world.visuals
            )
            colors = []
            for solid in scene.solids:
                m = material(cfg, solid)
                require(
                    m["opacity"] == 1
                    and not m["transmission"]
                    and m.get("alpha_mode", "OPAQUE") == "OPAQUE",
                    "receptors",
                    "Direct sampling supports opaque base colors only.",
                )
                colors.append(
                    to_linear(m["base_color"] if m["base_color"] is not None else solid.rgb)
                )
            self.bound = scene, np.array([*colors, to_linear(scene.sky)])
        scene, colors = self.bound
        if not self.gpu:
            return scene, colors
        if self.tree is None:
            self.tree = _hierarchy(scene, colors[:-1])
        if resident:
            return engine.gather(scene)
        pose = np.zeros((max(1, len(scene.solids)), 4, 4), "f4")
        for i, s in enumerate(scene.solids):
            pose[i, 0, :3] = s.position
            pose[i, 1:, :3] = np.reshape(s.axes, (3, 3)).T
        return upload(pose)

    def instantaneous(self, engine, graph):
        graphs = graph if isinstance(graph, list) else [graph]
        poses = [g.pose(self.spec.frame) for g in graphs]
        a = self.layout
        env = a.method == "environment"
        data = self.cube(engine, poses) if env else self.direct(engine)
        if self.gpu:
            n = len(self.rays)
            head = np.zeros((2 + 18 + 4 * len(poses), 4), "f4")
            head[0] = [n, a.samples, a.channels, a.face_px if env else 0]
            if not env:
                head[1] = [*self.bound[1][-1], len(self.bound[0].solids)]
            head[2:20, :3] = FACES.reshape(-1, 3)
            for i, pose in enumerate(poses):
                head[20 + i * 4, :3] = pose.position
                head[21 + i * 4 : 24 + i * 4, :3] = pose.orientation.T
            out = DeviceArray((len(graphs), n, a.channels), "f4", shared=self.output == "dlpack")
            tables = self.tree if not env else (self.empty,) * 3
            args = [
                upload(head),
                self.directions,
                *tables,
                self.empty if env else data,
                data if env else self.empty,
                out,
            ]
            count = (n * len(poses) + 63) // 64
            dispatch(
                self.kernel, "sample_array", args, (min(1024, count), (count + 1023) // 1024, 1)
            )
            return out
        rays = self.rays.reshape(-1, 3, 4)
        d = rays[:, 1, :3]
        if env:
            local = d @ FACES[:, 1].T
            face = local.argmax(axis=1)
            x, y, z = np.einsum("nij,nj->ni", FACES[face], d).T
            uv = (np.stack([x, -z], axis=-1) / y[:, None] + 1) * a.face_px * 0.5
            u, v = np.clip(uv.astype(int), 0, a.face_px - 1).T
            rgb = to_linear(data[face, v, u])
        else:
            scene, colors = data
            p = poses[0]
            o = rays[:, 0, :3] @ p.orientation.T + p.position
            ids, _ = cast(scene, o, unit(d @ p.orientation.T))
            rgb = colors[ids]
        values = (rgb * rays[:, 0, 3:] * rays[:, 2, :3]).reshape(len(self.rays), -1, 3).sum(axis=1)
        if a.channels == 1:
            values = values @ np.array([[0.2126], [0.7152], [0.0722]])
        return values[None].astype("f4")

    def sample(self, engine, graph, *, until=0, prior=None, seeds=None):
        value = self.instantaneous(engine, graph)
        if not self.adjust:
            return value
        graphs = graph if isinstance(graph, list) else [graph]
        if seeds is None:
            seeds = [self.noise_key] * len(graphs)
        keys = [
            (int(seed) + g.tick * 0x85EBCA6B) & 0xFFFFFFFF
            for seed, g in zip(seeds, graphs, strict=True)
        ]
        if self.gpu:
            from ..version import native_module

            result = DeviceArray(value.shape, "f4", shared=self.output == "dlpack" and not until)
            header = np.array(
                [
                    until,
                    self.step,
                    min(graphs[0].tick, CLOCK_HZ),
                    self.spec.quantization,
                    self.layout.channels,
                    len(self.rays),
                    int(prior is not None),
                    *keys,
                ],
                "f4",
            )
            header[7:] = np.asarray(keys, "u4").view("f4")
            n = (value.nbytes // 4 + 127) // 128
            dispatch(
                native_module().ENCODE.partition("fn encode")[0] + _RESPONSE,
                "response",
                [
                    value,
                    prior if prior is not None else self.empty,
                    self.coeff,
                    upload(header),
                    result,
                ],
                (min(1024, n), (n + 1023) // 1024, 1),
            )
            return result
        v = value * (self.windows >= until)[None, :, None]
        if prior is not None:
            v = v + prior
        if not until:
            v = v / (1 + np.minimum(graphs[0].tick, self.windows) // self.step)[None, :, None]
            if self.std.any():
                for j, seed in enumerate(keys):
                    v[j] += np.random.default_rng(seed).normal(size=v[j].shape) * self.std[:, None]
            if self.spec.quantization:
                v = np.rint(v / self.spec.quantization) * self.spec.quantization
        return v.astype("f4")


_RESPONSE = """
@group(0) @binding(0) var<storage,read> current:array<f32>;
@group(0) @binding(1) var<storage,read> prior:array<f32>;
@group(0) @binding(2) var<storage,read> coeff:array<vec2f>;
@group(0) @binding(3) var<storage,read> settings:array<f32>;
@group(0) @binding(4) var<storage,read_write> result:array<f32>;
@compute @workgroup_size(128)
fn response(@builtin(global_invocation_id) p:vec3u) {
    let i=p.x+p.y*131072u;
    if i>=arrayLength(&result){return;}
    let n=u32(settings[5]);
    let channels=u32(settings[4]);
    let row=i/channels;
    let s=coeff[row%n];
    var v=select(0.,current[i],s.x>=settings[0]);
    if settings[6]>0.{v+=prior[i];}
    if settings[0]==0.{
        v/=1.+floor(min(s.x,settings[2])/settings[1]);
        if s.y>0.{v+=s.y*gaussian(bitcast<u32>(settings[7u+row/n])+i%(channels*n));}
        if settings[3]>0.{v=round(v/settings[3])*settings[3];}
    }
    result[i]=v;
}
"""
