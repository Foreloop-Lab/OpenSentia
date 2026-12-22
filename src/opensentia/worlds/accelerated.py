"""Batched rigid bodies with device-resident transforms and explicit host inspection."""

from importlib.metadata import version

import mujoco_warp as mjw
import numpy as np
import warp as wp

from ..devices import DeviceArray, cuda, raster_layout
from ..errors import require
from ..specs import number
from .engine import Engine


@wp.kernel(enable_backward=False)
def _poses(
    geom: wp.array2d(dtype=wp.vec3),
    axes: wp.array2d(dtype=wp.mat33),
    positions: wp.array2d(dtype=wp.vec3),
    quaternions: wp.array2d(dtype=wp.quat),
    ids: wp.array(dtype=int),
    out: wp.array(dtype=float),
):
    world, i = wp.tid()
    key = ids[i]
    pos = wp.vec3(0.0)
    rot = wp.mat33()
    if key >= 0:
        pos = geom[world, key]
        rot = axes[world, key]
    else:
        index = -key - 1
        pos = positions[world, index]
        q = quaternions[world, index]
        rot = wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))
    j = (world * ids.shape[0] + i) * 16
    for row in range(3):
        out[j + row] = pos[row]
        for col in range(3):
            out[j + 4 + 4 * col + row] = rot[row, col]


@wp.kernel(enable_backward=False)
def _bounds(
    n: wp.array(dtype=int),
    max_contacts: int,
    rows: wp.array(dtype=int),
    max_rows: int,
    q: wp.array2d(dtype=float),
    failure: wp.array(dtype=int),
):
    world = wp.tid()
    if n[0] > max_contacts or rows[world] > max_rows:
        wp.atomic_max(failure, 0, 1)
    for i in range(q.shape[1]):
        if not wp.isfinite(q[world, i]):
            wp.atomic_max(failure, 0, 2)


class WarpEngine(Engine):
    def __init__(self, host, count=1, deterministic=True):
        super().__init__(host.world)
        self.host = host
        self.count = number(count, "count", 1, raster_layout().worlds, integer=True)
        self.model, self.mj = host.model, host.mj
        self.geometry = host.geometry
        self._planes = host._planes
        self.device = cuda()[1]
        self.version = "mjwarp/" + version("mujoco-warp") + "/" + self.mj.__version__
        require(
            type(deterministic) is bool, "deterministic", "Select deterministic or throughput mode."
        )
        self.deterministic = deterministic
        self._host_at = -1
        self._graph = None
        self._forward = None
        self._kinematics = None
        self._gather = None
        self._active = ()
        self._dirty = False
        self._slot = 0
        with wp.ScopedDevice(self.device):
            self.m = mjw.put_model(self.model)
            self.m.opt.deterministic = deterministic
            self.m.opt.enableflags &= ~int(mjw.EnableBit.ENERGY)
            self.tolerance = (
                float(self.m.opt.tolerance.numpy()[0])
                if hasattr(self.m.opt.tolerance, "numpy")
                else float(self.m.opt.tolerance)
            )
            # Compound bodies can generate many simultaneous six-axis contacts.
            contacts = max(16, 4 * self.model.ngeom)
            rows = max(96, contacts * 6 + self.model.nv * 2)
            self.d = mjw.put_data(self.model, host.data, nworld=count, nconmax=contacts, njmax=rows)
            self._unchecked = False
            self.failure = wp.zeros(1, dtype=int, device=self.device)
            self.width = self.mj.mj_stateSize(self.model, self.mj.mjtState.mjSTATE_INTEGRATION)
            self._initial = self.save()
            mjw.forward(self.m, self.d)
            self._check()
            self.validate()

    @property
    def metadata(self):
        return dict(
            self.host.metadata,
            backend="mjwarp",
            version=self.version,
            worlds=self.count,
            deterministic=self.deterministic,
            device=self.device.alias,
            precision="float32",
            contact_tolerance=self.tolerance,
        )

    def _check(self):
        self._unchecked = True
        d = self.d
        wp.launch(
            _bounds,
            self.count,
            [d.nacon, d.naconmax, d.nefc, d.njmax, d.qpos, self.failure],
            device=self.device,
        )

    def validate(self):
        # Share the status read with gather, inspection or a previous delivery.
        if not self._unchecked:
            return
        require(
            not int(self.failure.numpy()[0]),
            "physics",
            "Check contact capacity or unstable motion.",
            "PHYSICS_OVERFLOW",
        )

        self._unchecked = False

    def save(self):
        self.validate()
        return self._integration()

    def _integration(self):
        state = wp.empty((self.count, self.width), dtype=float, device=self.device)
        mjw.get_state(self.m, self.d, state, int(mjw.State.INTEGRATION))
        return state

    def _apply_state(self, state):
        self.validate()
        mjw.set_state(self.m, self.d, state, int(mjw.State.INTEGRATION))
        mjw.forward(self.m, self.d)
        mjw.set_state(self.m, self.d, state, int(mjw.State.INTEGRATION))
        self._host_at = -1
        self._dirty = False
        self._active = None
        # Failure is sticky across all rows. A partial reset cannot clear it.
        self._check()
        self.validate()

    def copy_state(self, destinations, source=None):
        require(
            all(type(i) is int and 0 <= i < self.count for i in destinations)
            and (source is None or type(source) is int and 0 <= source < self.count),
            "worlds",
            "Choose existing world indexes.",
        )
        with wp.ScopedDevice(self.device):
            state = self.save()
            for target in destinations:
                if target == source:
                    continue
                wp.copy(
                    state,
                    self._initial if source is None else state,
                    count=self.width,
                    dest_offset=target * self.width,
                    src_offset=(target if source is None else source) * self.width,
                )
            self._apply_state(state)
        self.pending = [p for p in self.pending if p.get("index", 0) not in destinations]
        if source is not None:
            for p in list(self.pending):
                if p.get("index", 0) != source:
                    continue
                for i in destinations:
                    command = dict(p, index=i)
                    if "actuator" in command:
                        command["actuator"] = str(i) + "/" + command["actuator"].split("/", 1)[-1]
                    self.pending.append(command)

    def copy_integration(self, target):
        with wp.ScopedDevice(self.device):
            target._apply_state(self.save())

    def integration_state(self):
        with wp.ScopedDevice(self.device):
            return dict(integration=self.save().numpy().tolist(), deterministic=self.deterministic)

    def restore_integration(self, state):
        a = np.array(state["integration"], np.float32)
        require(
            a.shape == (self.count, self.width)
            and np.isfinite(a).all()
            and self.deterministic == state["deterministic"],
            "snapshot",
            "Use a matching GPU batch.",
            "SNAPSHOT_MISMATCH",
        )
        with wp.ScopedDevice(self.device):
            self._apply_state(wp.array(a, dtype=float, device=self.device))

    def _launch(self, kind):
        graph = getattr(self, kind)
        if graph is None:
            with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
                {"_graph": mjw.step, "_forward": mjw.forward, "_kinematics": mjw.fwd_kinematics}[
                    kind
                ](self.m, self.d)
                self._check()
            graph = capture.graph
            setattr(self, kind, graph)
        wp.capture_launch(graph)
        self._unchecked = True

    def _refresh(self):
        if self._dirty:
            self._launch("_forward")
            self._dirty = False

    def _forces(self):
        active = tuple(a for a in self.pending if a["starts"] <= self.tick < a["ends"])
        if self._active == active:
            return
        self._active = active
        spatial = np.zeros((self.count, self.model.nbody, 6), np.float32)
        joint = np.zeros((self.count, self.model.nv), np.float32)
        for a in active:
            key = a["body"]
            i = a.get("index", 0)
            if a["kind"] == "joint_force":
                joint[i, self.model.joint(key).dofadr[0]] += a["value"]
            else:
                start = 0 if a["kind"] == "force" else 3
                spatial[i, self.model.body(key).id, start : start + 3] += a["value"]
        self.d.xfrc_applied.assign(spatial)
        if self.model.nv:
            self.d.qfrc_applied.assign(joint)

    def step(self, n=1):
        number(n, "steps", 0, 10**9, integer=True)
        with wp.ScopedDevice(self.device):
            for _ in range(n):
                if self.pending or self._active != ():
                    self._forces()
                self._launch("_graph")
                self._dirty = True
                self.tick += 1
                if self.pending:
                    self.pending = [a for a in self.pending if a["ends"] > self.tick]
        return self

    def gather(self, scene):
        """Write only authorized geometric transforms to the Vulkan storage buffer."""
        with wp.ScopedDevice(self.device):
            if self._dirty:
                self._launch("_kinematics")
            if self._gather is None:
                ids = []
                remaining = iter(
                    i
                    for i in range(self.model.ngeom)
                    if self.model.geom_group[i] != 5
                    and self.geometry.names[i] not in self.world.visuals
                )
                visuals = self.world.visuals
                for s in scene.solids:
                    name = self.names[s.owner]
                    ids.append(
                        -1 - self.model.body(name).id if name in visuals else next(remaining)
                    )
                indices = wp.array(ids, dtype=int, device=self.device)
                poses = DeviceArray((self.count, max(1, len(ids)), 4, 4), "f4", shared=True)
                self._gather = indices, poses, poses.warp_view()
            indices, poses, dest = self._gather
            if len(indices):
                wp.launch(
                    _poses,
                    (self.count, len(indices)),
                    [self.d.geom_xpos, self.d.geom_xmat, self.d.xpos, self.d.xquat, indices, dest],
                    device=self.device,
                )
            self.validate()
            wp.synchronize_stream(self.device.stream)
            return poses

    def inspect(self, index=0):
        number(index, "index", 0, self.count - 1, integer=True)
        if self._host_at != self.tick or index != self._slot:
            with wp.ScopedDevice(self.device):
                saved = self._integration() if self._dirty else None
                self._refresh()
                self.validate()
                mjw.get_data_into(self.host.data, self.model, self.d, index)
                if saved is not None:
                    mjw.set_state(self.m, self.d, saved, int(mjw.State.INTEGRATION))
                    self._dirty = True
            self.host.tick = self.tick
            self._host_at = self.tick
            self._slot = index
        return self.host

    @property
    def data(self):
        return self.inspect().data

    def state(self, name, *, link="base"):
        return self.inspect().state(name, link=link)

    def contacts(self):
        return self.inspect().contacts()

    def joint(self, name):
        return self.inspect().joint(name)

    def surface_distance(self, a, b):
        return self.inspect().surface_distance(a, b)

    def energy(self):
        host = self.inspect()
        host.mj.mj_energyPos(host.model, host.data)
        host.mj.mj_energyVel(host.model, host.data)
        return host.energy()
