"""Explicit, bounded action capabilities. Force and torque use world axes."""

from dataclasses import dataclass

import numpy as np

from ..core.clock import CLOCK_HZ, deadline, duration_text, duration_ticks, period_ticks
from ..errors import require
from ..specs import native, number, vector


@dataclass(frozen=True)
class Actuator:
    """Bounded SI effort. Duration and delay must align with the world physics step."""

    body: str
    kind: str
    limit: float
    duration: str
    delay: str = "0ms"

    def __post_init__(self):
        require(
            self.kind in ("force", "torque", "joint_force"),
            "kind",
            "Select force, torque or joint_force.",
        )
        require(isinstance(self.body, str) and self.body, "body", "Use a body name.")
        object.__setattr__(self, "limit", number(self.limit, "limit", 1e-12, 1e6))
        for key in ("duration", "delay"):
            span = duration_ticks(getattr(self, key), key)
            require(key != "duration" or span > 0, key, "Use a positive duration.", "TIMING_ERROR")
            object.__setattr__(self, key, duration_text(span))
            object.__setattr__(self, "_" + key, span)

    def validate(self, world):
        """Check the target body, backend and whole-step duration and delay without scheduling an action."""
        step = period_ticks(world.physics_hz)
        for key, span in (("duration", self._duration), ("delay", self._delay)):
            require(
                span % step == 0 and span // step <= 10**9,
                key,
                f"Use whole multiples of {duration_text(step)} up to one billion physics steps.",
                "TIMING_ERROR",
                requested_ticks=span,
                step_ticks=step,
                next_aligned=duration_text(min((span + step - 1) // step, 10**9) * step),
            )
        body = world.objects.get(self.body)
        require(
            body is not None
            and body.mobility == ("joint" if self.kind == "joint_force" else "free")
            and (world.backend == "mujoco" or self.kind == "force"),
            "actuator",
            "Choose a compatible body and physics backend.",
            "UNSUPPORTED_ACTION",
        )

    def prepare(self, value):
        """Validate the SI magnitude and return echo components for a joint effort or world-space vector."""
        if self.kind == "joint_force":
            value = number(value, "joint_force", -self.limit, self.limit)
            echo = [value]
        else:
            value = vector(value, "value", 3, -1e6, 1e6)
            require(
                np.linalg.norm(value) <= self.limit,
                "value",
                "Respect the actuator magnitude limit.",
                "ACTION_LIMIT",
            )
            echo = value
        return echo

    def _schedule(self, engine, value, *, name):
        step = CLOCK_HZ // engine.hz
        engine.schedule(
            self.kind,
            self.body,
            value,
            delay=self._delay // step,
            duration=self._duration // step,
            actuator=name,
        )


def actuator_spec(value, key):
    require(
        isinstance(value, Actuator)
        or (
            isinstance(value, dict)
            and {"kind", "limit", "body", "duration"}
            <= value.keys()
            <= Actuator.__dataclass_fields__.keys()
        ),
        key,
        "Specify body, kind, limit, duration and optional delay for a body actuator.",
    )
    return value if isinstance(value, Actuator) else Actuator(**value)


def prepare(graph, actuators, key, value, previous, tick):
    """Validate one action without sampling drive noise or committing any queue."""
    control = graph.motors.get(key) or actuators.get(key)
    require(control is not None, "action", "Choose an authorized action.", "UNSUPPORTED_ACTION")
    require(previous != tick, "action", "Submit an action once per instant.", "TIMING_ERROR")
    if isinstance(value, dict):
        names = (
            control.spec.axis_names
            if key in graph.motors
            else ("x", "y", "z")
            if control.kind != "joint_force"
            else ()
        )
        require(
            names and set(value) == set(names),
            "action",
            "Supply every named axis or an ordered vector.",
            axes=names,
        )
        value = [value[name] for name in names]
    command = control.prepare(native(value, key))
    raw = command[0] if key in actuators and control.kind == "joint_force" else command
    return raw, command


def echo_deliveries(graph, runtime, commands):
    if runtime:
        return [runtime.clocks[k] for k, drive in runtime.echoes.items() if drive in commands]
    return [
        dict(processing_ticks=s.processing_ticks, delay_ticks=s.delay_ticks)
        for s in graph.outputs.values()
        if s.kind == "echo" and s.frame in commands
    ]


def immediate_echo(graph, runtime, commands):
    """Reserve capacity before an action that would publish in the current tick."""
    return any(deadline(0, c) == 0 for c in echo_deliveries(graph, runtime, commands))
