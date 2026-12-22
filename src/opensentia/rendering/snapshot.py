"""Copy visible solids out of the simulator. No contacts, dynamics or task state."""

from dataclasses import dataclass

import numpy as np

from ..core.clock import CLOCK_HZ, to_tick
from ..devices import DeviceArray
from ..errors import require
from ..geometry.rotation import matrix
from ..geometry.scene import IDENTITY, Snapshot, Solid, floats


@dataclass(frozen=True)
class View:
    """Author view. Only rgb belongs on the ordinary sensory path."""

    rgb: np.ndarray
    depth_m: np.ndarray
    instance: np.ndarray
    names: tuple

    def pixels(self, name):
        return (self.instance == self.names.index(name)).sum(axis=(1, 2)).tolist()


@dataclass(frozen=True, slots=True)
class Request:
    width: int
    height: int
    tables: tuple
    eyes: tuple
    end_tick: int
    seed: int

    @classmethod
    def create(cls, cam, end_tick, seed):
        eyes = tuple(range(len(cam.tables)))
        require(
            len(eyes) > 0 and end_tick >= 0, "camera", "Supply ordered views and a finite time."
        )
        return cls(
            cam.width,
            cam.height,
            tuple(floats(t) for t in cam.tables),
            tuple(eyes),
            int(end_tick),
            seed,
        )

    @property
    def time_s(self):
        return self.end_tick / CLOCK_HZ

    def rotation(self, i):
        return np.asarray(self.tables[i]).reshape(4, 4)[:3, :3].T

    def origin(self, i):
        return np.asarray(self.tables[i])[12:15]

    def intrinsics(self, i):
        return self.tables[i][3::4]

    @property
    def focal(self):
        return self.tables[0][3]

    @property
    def rig(self):
        return self.origin(0)


@dataclass(frozen=True, slots=True)
class Frame:
    """Raw scene samples. Privileged arrays never enter the sensor stream."""

    rgb: np.ndarray
    depth_m: np.ndarray
    instance: np.ndarray
    normals: np.ndarray | None = None
    linear: np.ndarray | None = None


def _compiled(engine, bindings):
    m, d = engine.model, engine.data
    for i in range(m.ngeom):
        if m.geom_group[i] == 5 or engine.geometry.names[i] in bindings:
            continue
        kind = engine.mj.mjtGeom(m.geom_type[i]).name.removeprefix("mjGEOM_").lower()
        vertices = faces = ()
        if kind == "mesh":
            mesh = m.geom_dataid[i]
            first = m.mesh_vertadr[mesh]
            vertices = tuple(map(floats, m.mesh_vert[first : first + m.mesh_vertnum[mesh]]))
            first = m.mesh_faceadr[mesh]
            faces = tuple(
                tuple(map(int, f)) for f in m.mesh_face[first : first + m.mesh_facenum[mesh]]
            )
        yield Solid(
            kind,
            int(engine.geometry.owners[i]),
            floats(d.geom_xpos[i]),
            floats(d.geom_xmat[i]),
            floats(m.geom_size[i]),
            tuple(map(int, engine.geometry.colors[i])),
            vertices,
            faces,
        )


def _analytic(engine, bindings):
    if engine.world.floor_z_m is not None:
        yield Solid(
            "plane", 1, (0.0, 0.0, engine.world.floor_z_m), IDENTITY, (0.0, 0.0, 0.0), (82, 92, 107)
        )
    for i, name in enumerate(engine.names[2:], 2):
        body = engine.world.objects[name]
        if body.visible:
            for part in body.asset.solids:
                if not part.internal:
                    yield Solid(
                        part.shape,
                        i,
                        floats(engine.positions[name] + part.center),
                        IDENTITY,
                        floats(part.size),
                        tuple(body.rgb),
                    )


def freeze(engine, isolate=None, *, collision=False):
    selection = None if isolate is None else engine.names.index(isolate)
    source = _compiled if engine.world.backend == "mujoco" else _analytic
    bindings = {} if collision else engine.world.visuals
    objects = tuple(
        s
        for s in source(engine, bindings)
        if (selection is None or s.owner == selection) and engine.names[s.owner] not in bindings
    )
    for name in sorted(bindings):
        owner = engine.names.index(name)
        if (selection is None or selection == owner) and engine.world.objects[name].visible:
            state = engine.state(name)
            objects += (
                Solid(
                    "anchor",
                    owner,
                    tuple(state.position),
                    floats(matrix(state.orientation)),
                    (),
                    (),
                ),
            )
    return Snapshot(objects, tuple(engine.world.background_rgb), float(engine.light_gain))


@dataclass(frozen=True, slots=True)
class SceneInput:
    """One synchronous capture. The optional pose lease expires on the next gather."""

    geometry: Snapshot
    names: tuple
    end_tick: int
    physics_hz: int
    frame_hz: int
    count: int = 1
    poses: DeviceArray | None = None


def extract(engine, renderer, isolate=None):
    require(
        isolate is None or isolate in engine.world.objects,
        "isolate",
        "Select an existing object.",
        "UNKNOWN_OBJECT",
    )
    end = to_tick(engine.tick, engine.hz)
    meta = (engine.names, end, engine.hz, engine.world.frame_hz)
    if (
        hasattr(engine, "gather")
        and renderer.config["backend"] == "wgpu"
        and isolate is None
        and not renderer.diagnostic
    ):
        if renderer.needs_template:
            renderer.bind_template(freeze(engine.host), engine.names, end)
        geometry = renderer.template
        return SceneInput(geometry, *meta, engine.count, engine.gather(geometry))
    return SceneInput(freeze(engine, isolate), *meta)


def observe(engine, cam, *, renderer, isolate=None, cameras=None):
    return renderer.capture(extract(engine, renderer, isolate), cam, cameras=cameras)
