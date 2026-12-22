"""CPU analytic motion with no contact response."""

import math

import numpy as np

from ..errors import require
from ..geometry.parts import ZERO
from ..geometry.rotation import quaternion
from ..geometry.vectors import as_tuple
from ..specs import vector
from ..version import IMPLEMENTATIONS
from .engine import Engine, State


class ReferenceEngine(Engine):
    version = IMPLEMENTATIONS["reference"]

    def __init__(self, world):
        super().__init__(world)
        self.positions = {
            k: np.array(body.position_m, dtype=float) for k, body in world.objects.items()
        }
        self.velocities = {
            k: np.array(body.velocity_m_s, dtype=float) for k, body in world.objects.items()
        }
        self.moving = sorted(k for k, b in world.objects.items() if b.mobility == "free")

    @property
    def metadata(self):
        return dict(
            backend="reference",
            version=self.version,
            solver="constant acceleration",
            step_s=1 / self.hz,
            contact="stop before possible contact",
        )

    def _clear(self, proposals):
        """Conservative swept bound using the midpoint, speed and acceleration."""
        for name in self.moving:
            body = self.world.objects[name]
            if not body.contact:
                continue
            radius = body.parameters["radius_m"]
            point, _, allowance = proposals[name]
            mid = (point + self.positions[name]) / 2
            if self.world.floor_z_m is not None:
                require(
                    mid[2] - radius - allowance > self.world.floor_z_m,
                    "floor",
                    "Stop before contact or choose mujoco.",
                    "CONTACT_LIMIT",
                    tick=self.tick + 1,
                )
            for key, other in self.world.objects.items():
                if key == name or not other.contact:
                    continue
                center = self.positions[key]
                extra = 0
                if key in proposals:
                    center = (center + proposals[key][0]) / 2
                    extra = proposals[key][2]
                for solid in other.asset.solids:
                    offset = mid - center - solid.center
                    distance = (
                        np.linalg.norm(offset) - solid.size[0]
                        if solid.shape == "sphere"
                        else np.linalg.norm(np.maximum(0, np.abs(offset) - solid.size))
                    )
                    require(
                        distance > radius + allowance + extra,
                        key,
                        "Stop before contact or choose mujoco.",
                        "CONTACT_LIMIT",
                        body=name,
                        tick=self.tick + 1,
                    )

    def _advance(self, actions):
        steps = {}
        for name in self.moving:
            v = self.velocities[name]
            a = np.array(self.world.gravity, dtype=float)
            for act in actions:
                if act["body"] == name:
                    a += np.array(act["value"]) / (
                        self.world.objects[name].mass_kg or self.world.objects[name].asset.mass
                    )
            delta = (v + 0.5 * a / self.hz) / self.hz
            allowance = np.linalg.norm(delta) / 2 + np.linalg.norm(a) / (8 * self.hz**2)
            steps[name] = (self.positions[name] + delta, v + a / self.hz, allowance)
        self._clear(steps)
        for key, (p, v, _) in steps.items():
            self.positions[key], self.velocities[key] = p, v

    def set_velocity(self, name, linear, angular=ZERO):
        require(
            name in self.moving and not any(angular),
            "velocity",
            "Choose a free sphere without spin.",
        )
        self.velocities[name] = np.array(vector(linear, "velocity"), dtype=float)

    def state(self, name, *, link="base"):
        require(link == "base", "link", "Only base links are available here.")
        return State(
            as_tuple(self.positions[name]),
            quaternion(self.world.objects[name].angles_rad),
            as_tuple(self.velocities[name]),
            ZERO,
        )

    def contacts(self):
        return []

    def energy(self):
        return math.fsum(
            (self.world.objects[k].mass_kg or self.world.objects[k].asset.mass)
            * (self.velocities[k] @ self.velocities[k] / 2 - self.positions[k] @ self.world.gravity)
            for k in self.moving
        )

    def integration_state(self):
        return {
            k: [self.positions[k].tolist(), self.velocities[k].tolist()] for k in self.world.objects
        }

    def restore_integration(self, values):
        require(
            set(values) == set(self.world.objects),
            "integration",
            "Restore the original object set.",
        )
        for key, (p, v) in values.items():
            self.positions[key] = np.array(vector(p, "position", 3, -1e10, 1e10), dtype=float)
            self.velocities[key] = np.array(vector(v, "velocity", 3, -1e10, 1e10), dtype=float)
