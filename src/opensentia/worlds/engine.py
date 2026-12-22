"""Clocked physical evolution, actuation and world state."""

from copy import deepcopy
from dataclasses import dataclass

from ..core.clock import frame_steps
from ..core.state import checked, seal
from ..errors import require
from ..specs import number, vector
from ..storage import canonical
from ..version import SCHEMAS, check_version


@dataclass(frozen=True)
class Impact:
    """Instantaneous solver contact in SI units, with positive compressive force."""

    pair: tuple
    position_m: tuple
    normal: tuple
    force_n: float
    separation_m: float


@dataclass(frozen=True)
class State:
    """World pose and world linear/angular velocities at the body origin (SI)."""

    position: tuple
    orientation: tuple
    velocity: tuple
    angular: tuple


class Engine:
    def __init__(self, world):
        self.world = world
        self.tick = 0
        self.light_gain = world.light_gain
        self.pending = []
        self.hz = world.physics_hz
        self.frame_step = frame_steps(world.physics_hz, world.frame_hz)
        self.names = ("sky", "floor", *sorted(world.objects))

    @property
    def seconds(self):
        return self.tick / self.hz

    def schedule(self, kind, body, value, *, delay=0, duration=1, actuator=None):
        number(delay, "delay", 0, 10**9, integer=True)
        number(duration, "duration", 1, 10**9, integer=True)
        require(body in self.world.objects, "body", "Select a registered object.")
        obj = self.world.objects[body]
        require(
            (kind == "joint_force" and obj.mobility == "joint")
            or (
                kind in ("force", "torque")
                and obj.mobility == "free"
                and (kind != "torque" or self.world.backend == "mujoco")
            ),
            "action",
            "Apply forces to free bodies and joint forces to mechanisms.",
            "UNSUPPORTED_ACTION",
        )
        value = (
            number(value, "joint_force", -1e6, 1e6)
            if kind == "joint_force"
            else vector(value, kind, 3, -1e6, 1e6)
        )
        command = dict(
            kind=kind,
            body=body,
            value=value,
            submitted=self.tick,
            starts=self.tick + delay,
            ends=self.tick + delay + duration,
        )
        if actuator is not None:
            command["actuator"] = actuator
            # A new command replaces the previous output when it takes effect.
            for old in reversed(self.pending):
                if old.get("actuator") == actuator:
                    old["ends"] = min(old["ends"], command["starts"])
                    break
        self.pending.append(command)

    def step(self, n=1):
        number(n, "steps", 0, 10**9, integer=True)
        for _ in range(n):
            actions = [a for a in self.pending if a["starts"] <= self.tick < a["ends"]]
            self._advance(actions)
            self.tick += 1
            self.pending = [a for a in self.pending if a["ends"] > self.tick]
        return self

    def validate(self):
        """CPU solvers check errors immediately. Device solvers can defer status reads."""

    def snapshot(self):
        data = dict(
            schema=SCHEMAS["world-state"],
            world=self.world.to_dict(),
            tick=self.tick,
            light_gain=self.light_gain,
            backend_version=self.version,
            pending=self.pending,
            integration=self.integration_state(),
        )
        return seal(data)

    def restore(self, record):
        data = checked(record, SCHEMAS["world-state"])
        check_version(
            data.get("backend_version"), self.version, "backend_version", "SNAPSHOT_MISMATCH"
        )
        require(
            canonical(data["world"]) == canonical(self.world.to_dict()),
            "snapshot",
            "Use an intact snapshot with matching world and engine.",
            "SNAPSHOT_MISMATCH",
        )
        self.restore_integration(data["integration"])
        self.tick = int(data["tick"])
        self.light_gain = number(data["light_gain"], "light_gain", 0, 20)
        self.pending = [dict(item) for item in data["pending"]]
        return self

    def transfer_into(self, target):
        target.tick = self.tick
        target.light_gain = self.light_gain
        target.pending = deepcopy(self.pending)
        self.copy_integration(target)

    def copy_integration(self, target):
        target.restore_integration(deepcopy(self.integration_state()))

    def fork(self):
        child = self.world.build()
        self.transfer_into(child)
        return child
