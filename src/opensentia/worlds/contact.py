"""Headless MuJoCo dynamics compiled from validated geometry and mass properties."""

from xml.etree import ElementTree as ET

import numpy as np

from ..errors import SentiaError, require
from ..geometry.rotation import quaternion
from ..geometry.scene import GeometryIndex
from ..geometry.vectors import as_tuple
from .catalog import PROFILE
from .engine import Engine, Impact, State


def backend():
    try:
        import mujoco
    except (ImportError, OSError) as exc:
        raise SentiaError(
            "BACKEND_MISSING",
            "mujoco",
            "Install opensentia[physics] for rigid-body contacts.",
            dependency="mujoco",
        ) from exc
    return mujoco


def _numbers(values):
    return " ".join(format(float(value), ".17g") for value in values)


def _geom(element, assets, body, name, solid, index):
    resource = f"{name}_{index}"
    rgb = [c / 255 for c in body.rgb]
    options = dict(
        name=resource,
        type=solid.shape,
        pos=_numbers(solid.center),
        quat=_numbers(quaternion(solid.angles)),
        friction=_numbers(body.friction),
        rgba=_numbers([*rgb, 1]),
        solref=_numbers(PROFILE[body.profile]),
        solimp="0.95 0.99 0.001",
        condim="6",
    )
    if solid.volume is None:
        options["density"] = str(body.density_kg_m3)
    else:
        options["mass"] = str(solid.volume * solid.mass_scale * body.density_kg_m3)
    if not body.contact or solid.internal:
        options.update(contype="0", conaffinity="0")
    if solid.internal or not body.visible:
        options.update(group="5", rgba="0 0 0 0")
    if solid.shape == "mesh":
        ET.SubElement(
            assets,
            "mesh",
            name=resource,
            inertia="convex",
            vertex=_numbers(v for pt in solid.vertices for v in pt),
        )
        options["mesh"] = resource
    else:
        options["size"] = _numbers(solid.size)
    ET.SubElement(element, "geom", **options)


def compile_xml(world, base_model=None):
    """Produce self-contained MJCF. No file references, includes, or plugin tags."""
    xml = ET.Element("mujoco", model="opensentia")
    ET.SubElement(
        xml,
        "compiler",
        angle="radian",
        inertiafromgeom="auto",
        inertiagrouprange="0 5",
        autolimits="true",
        fusestatic="false",
        balanceinertia="false",
    )
    option = ET.SubElement(
        xml,
        "option",
        timestep=str(1 / world.physics_hz),
        gravity=_numbers(world.gravity),
        solver="Newton",
        integrator="implicitfast",
        iterations="60",
        tolerance="1e-10",
        cone="elliptic",
    )
    ET.SubElement(option, "flag", energy="enable")
    assets = ET.SubElement(xml, "asset")
    base = ET.SubElement(xml, "worldbody")
    if world.floor_z_m is not None:
        ET.SubElement(
            base,
            "geom",
            name="floor",
            type="plane",
            size="0 0 0.04",
            pos=_numbers([0, 0, world.floor_z_m]),
            rgba="0.32 0.36 0.42 1",
            solref=_numbers(PROFILE["hard"]),
            solimp="0.95 0.99 0.001",
            condim="6",
        )
    for name, body in sorted(world.objects.items()):
        element = ET.SubElement(
            base,
            "body",
            name=name,
            pos=_numbers(body.position_m),
            quat=_numbers(quaternion(body.angles_rad)),
        )
        if body.mobility == "free":
            ET.SubElement(element, "freejoint", name=name)
            if body.has_inertial_override and base_model is not None:
                i = base_model.body(name).id
                mass = body.mass_kg or float(base_model.body_mass[i])
                center = body.center_of_mass_m or base_model.body_ipos[i]
                if body.inertia_kg_m2 is not None:
                    a = np.asarray(body.inertia_kg_m2)
                    props = dict(
                        fullinertia=_numbers([a[0, 0], a[1, 1], a[2, 2], a[0, 1], a[0, 2], a[1, 2]])
                    )
                else:
                    scale = mass / base_model.body_mass[i]
                    props = dict(
                        diaginertia=_numbers(base_model.body_inertia[i] * scale),
                        quat=_numbers(base_model.body_iquat[i]),
                    )
                ET.SubElement(element, "inertial", mass=str(mass), pos=_numbers(center), **props)
        links = {"base": element}
        for joint in body.asset.joints:
            node = ET.SubElement(element, "body", name=f"{name}.{joint.link}")
            links[joint.link] = node
            options = dict(
                type=joint.kind,
                name=name,
                pos=_numbers(joint.pivot),
                axis=_numbers(joint.axis),
                damping=str(joint.damping),
            )
            if joint.limits:
                options.update(range=_numbers(joint.limits), limited="true")
            ET.SubElement(node, "joint", **options)
        for index, solid in enumerate(body.asset.solids):
            _geom(links[solid.link], assets, body, name, solid, index)
    return ET.tostring(xml, encoding="unicode")


class ContactEngine(Engine):
    def __init__(self, world):
        super().__init__(world)
        self.mj = backend()
        self.version = self.mj.__version__
        try:
            self.model = self.mj.MjModel.from_xml_string(compile_xml(world))
            if any(b.has_inertial_override for b in world.objects.values()):
                self.model = self.mj.MjModel.from_xml_string(compile_xml(world, self.model))
        except ValueError as exc:
            raise SentiaError(
                "PHYSICS_COMPILE_FAILED",
                "world",
                "Check part dimensions and mass.",
                reason=str(exc)[:320],
            ) from exc
        m = self.model
        d = self.data = self.mj.MjData(m)
        self._body_names = [m.body(i).name.split(".")[0] for i in range(m.nbody)]
        self.geometry = GeometryIndex.compile(
            tuple(self._body_names[i] if i else "floor" for i in m.geom_bodyid),
            self.names,
            m.geom_rgba,
            world.background_rgb,
        )
        self._planes = {}
        for name, body in world.objects.items():
            if body.mobility == "free":
                # A free joint takes world origin velocity and body-local angular rate.
                d.joint(name).qvel[:] = [*body.velocity_m_s, *body.angular_rad_s]
            elif body.mobility == "joint":
                d.joint(name).qpos[0] = body.joint_position
                d.joint(name).qvel[0] = body.joint_speed
        self.mj.mj_forward(m, d)

    @property
    def metadata(self):
        return dict(
            backend="mujoco",
            version=self.version,
            solver="Newton",
            integrator="implicitfast",
            iterations=int(self.model.opt.iterations),
            step_s=float(self.model.opt.timestep),
            contact_tolerance=float(self.model.opt.tolerance),
        )

    def _advance(self, actions):
        d, m = self.data, self.model
        d.xfrc_applied[:] = 0
        d.qfrc_applied[:] = 0
        for event in actions:
            key = event["body"]
            if event["kind"] == "joint_force":
                d.qfrc_applied[m.joint(key).dofadr[0]] += event["value"]
            else:
                i = 0 if event["kind"] == "force" else 3
                d.xfrc_applied[m.body(key).id, i : i + 3] += event["value"]
        self.mj.mj_step(m, d)
        self.mj.mj_forward(m, d)
        require(
            not np.any(d.warning.number)
            and np.isfinite(d.qpos).all()
            and np.isfinite(d.qvel).all(),
            "simulation",
            "Reduce the step size or adjust initial conditions.",
            "SOLVER_WARNING",
            tick=self.tick + 1,
        )

    def set_velocity(self, name, linear, angular=(0, 0, 0)):
        """Set origin velocity in world m/s and angular velocity in body rad/s."""
        require(self.world.objects[name].mobility == "free", "body", "Select a free body.")
        self.data.joint(name).qvel[:] = [*linear, *angular]
        self.mj.mj_forward(self.model, self.data)

    def state(self, name, *, link="base"):
        label = name if link == "base" else f"{name}.{link}"
        body = self.data.body(label)
        values = np.empty(6)
        # XBODY selects the body origin, not its center of mass. flg_local=0 returns world axes.
        self.mj.mj_objectVelocity(
            self.model, self.data, self.mj.mjtObj.mjOBJ_XBODY, body.id, values, 0
        )
        return State(
            as_tuple(body.xpos), as_tuple(body.xquat), as_tuple(values[3:]), as_tuple(values[:3])
        )

    def joint(self, name):
        return float(self.data.joint(name).qpos[0]), float(self.data.joint(name).qvel[0])

    def contacts(self):
        contacts = []
        for i, c in enumerate(self.data.contact):
            pair = tuple(self.geometry.names[g] for g in c.geom)
            force = np.zeros(6)
            self.mj.mj_contactForce(self.model, self.data, i, force)
            contacts.append(
                Impact(pair, as_tuple(c.pos), as_tuple(c.frame[:3]), float(force[0]), float(c.dist))
            )
        return contacts

    def energy(self):
        return float(self.data.energy.sum())

    def integration_state(self):
        flag = self.mj.mjtState.mjSTATE_INTEGRATION
        values = np.empty(self.mj.mj_stateSize(self.model, flag))
        self.mj.mj_getState(self.model, self.data, values, flag)
        return values.tolist()

    def restore_integration(self, values):
        flag = self.mj.mjtState.mjSTATE_INTEGRATION
        a = np.asarray(values, dtype=np.float64)
        require(
            a.shape == (self.mj.mj_stateSize(self.model, flag),) and np.isfinite(a).all(),
            "integration",
            "Use a matching physics state.",
            "SNAPSHOT_MISMATCH",
        )
        self.mj.mj_setState(self.model, self.data, a, flag)
        self.mj.mj_forward(self.model, self.data)
        # Forward dynamics may update solver warm-start state. Reinstate the exact integration vector.
        self.mj.mj_setState(self.model, self.data, a, flag)

    def surface_distance(self, a, b):
        """Minimum signed distance across the actual external geometry pairs."""

        def external(name):
            original = self.world.objects[name].asset.solids
            return [
                i
                for i, k in enumerate(self.geometry.names)
                if k == name
                and not original[int(self.model.geom(i).name.rsplit("_", 1)[1])].internal
            ]

        return float(
            min(
                self.mj.mj_geomDistance(self.model, self.data, i, j, 1e8, None)
                for i in external(a)
                for j in external(b)
            )
        )
