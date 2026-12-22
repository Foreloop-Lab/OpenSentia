"""Small reproducible probes. Limits are local regression tolerances in SI units."""

import math
from importlib.util import find_spec

import numpy as np

from .errors import require
from .rendering.pipeline import Renderer
from .rendering.snapshot import observe
from .sensing.motion import Graph
from .sensing.rig import Observer
from .sensing.vision import Views
from .worlds.catalog import REFERENCE
from .worlds.layout import Body, World


def contact_probe(rate):
    engine = (
        World(backend="mujoco", physics_hz=rate)
        .add("ball", Body("sphere", (0, 1, 0.45), profile="elastic"))
        .build()
    )
    initial = engine.energy()
    expected = math.sqrt(2 * 0.41 / 9.81)
    high = initial
    first = None
    minimum_z = 1
    rebound = 0.0
    for _ in range(rate):
        engine.step()
        state = engine.state("ball")
        if first is None and engine.contacts():
            first = engine.seconds
        minimum_z = min(minimum_z, state.position[2])
        rebound = max(rebound, state.velocity[2])
        high = max(high, engine.energy())
    require(
        first is not None,
        "contact",
        "Check sphere and floor collision flags.",
        "CALIBRATION_FAILED",
    )
    return dict(
        physics_hz=rate,
        expected_arrival_s=expected,
        first_touch_s=first,
        time_error_s=abs(expected - first),
        penetration_m=max(0, 0.04 - minimum_z),
        peak_energy_gain_fraction=high / initial - 1,
        rebound_speed_m_s=rebound,
    )


def calibrate(*, contact=None):
    if contact is None:
        contact = find_spec("mujoco") is not None
    observer = Observer.stereo(resolution=(128, 96), yaw_pitch_roll_rad=(0.05, -0.13, 0))
    backends = ("reference", "mujoco") if contact else ("reference",)
    fall = {}
    for backend in backends:
        w = World(backend=backend, physics_hz=1200).add("ball", Body("sphere", (0, 1, 1)))
        sim = w.build()
        sim.step(240)
        z = sim.state("ball").position[2]
        expected = 1 - 9.81 * 0.2**2 / 2
        fall[backend] = dict(
            error_m=abs(z - expected), limit_m=1e-11 if backend == "reference" else 0.001
        )
    results = dict(
        free_fall=fall,
        backends=list(backends),
        ok=all(f["error_m"] <= f["limit_m"] for f in fall.values()),
    )
    if contact:
        results["projection_mismatches"] = {}
        for kind in REFERENCE:
            frames = []
            for engine in backends:
                world = World(backend=engine).add(
                    "target",
                    Body(kind, (0.01, 1.7, 0 if kind == "table" else 1.1), mobility="fixed"),
                )
                frames.append(
                    observe(
                        world.build(),
                        Views(Graph(observer, world), "rgb").camera(),
                        renderer=Renderer("flat3d"),
                    )
                )
            differences = int(np.count_nonzero(frames[0].instance != frames[1].instance))
            results["projection_mismatches"][kind] = differences
            results["ok"] &= differences == 0
        impacts = [contact_probe(rate) for rate in (600, 1200, 2400)]
        results["impact_limits"] = dict(
            time_steps=1.5, penetration_m=0.008, peak_energy_gain_fraction=0.01
        )
        results["impact"] = impacts
        results["rebound_spread_m_s"] = max(i["rebound_speed_m_s"] for i in impacts) - min(
            i["rebound_speed_m_s"] for i in impacts
        )
        results["ok"] &= all(
            i["time_error_s"] <= 1.5 / i["physics_hz"]
            and i["penetration_m"] <= 0.008
            and i["peak_energy_gain_fraction"] <= 0.01
            for i in impacts
        )
        results["caution"] = "Use time-step sensitivity for any rebound comparison."
    return results
