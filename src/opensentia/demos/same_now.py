"""A small installed example. Compare actual delivered bytes without simulator access."""

from pathlib import Path

import numpy as np

from ..errors import require
from ..recording import Recording
from ..version import SCHEMAS

INSTANTS = 26
NOW = 9600


def recipe(direction: int) -> dict:
    """Use dyadic steps of 1/1024 m and cross at physics step 240."""
    return dict(
        schema=SCHEMAS["scene"],
        world=dict(
            backend="reference",
            gravity=[0, 0, 0],
            floor_z_m=None,
            background_rgb=[29, 48, 65],
            seed=7,
        ),
        objects=dict(
            ball=dict(
                kind="sphere",
                position_m=[-direction * 240 / 1024, 1.0, 1.1],
                velocity_m_s=[direction * 1200 / 1024, 0, 0],
                parameters=dict(radius_m=0.079),
                rgb=[247, 163, 55],
            ),
            rail=dict(
                kind="box",
                mobility="fixed",
                position_m=[0, 1.16, 0.96],
                parameters=dict(width_m=0.90, depth_m=0.12, height_m=0.045),
                rgb=[88, 169, 166],
            ),
        ),
        observer=dict(
            preset="stereo",
            baseline=0.064,
            resolution=[256, 144],
            vfov_deg=42,
            frequency=60,
            delay="5ms",
            seed=11,
        ),
        render=dict(profile="lit3d", seed=13),
    )


def check_pair(root: str | Path, *, now: int = NOW) -> dict:
    """Read two independent .osr files, ignoring all host metadata and physical state."""
    a, b = (Recording(Path(root) / name / "signals.osr") for name in ("a", "b"))
    for recording in (a, b):
        recording.verify(index_rgb=True)
    require(
        a.calibration == b.calibration
        and a.rgb_ticks == b.rgb_ticks
        and a.rgb_ticks == tuple(range(0, 19201, 800))
        and a.read_receipts == b.read_receipts,
        "recordings",
        "Match the full exposure schedules, calibration and reads.",
        "PAIR_MISMATCH",
    )
    require(0 < now < 19200 and now in a.rgb_ticks, "now", "Select an interior recorded exposure.")
    result = {}
    for label, tick in (("past", 0), ("now", now), ("future", 19200)):
        x, y = a.rgb_at(tick), b.rgb_at(tick)
        require(
            x.eyes == y.eyes == ("left_eye", "right_eye")
            and x.timing == y.timing == (tick, tick, tick, tick + 240)
            and x.read_tick == y.read_tick == tick + 800,
            "timing",
            "Use aligned stereo samples and read receipts.",
            "PAIR_MISMATCH",
        )
        counts = np.count_nonzero(x.numpy() != y.numpy(), axis=(1, 2, 3)).tolist()
        require(
            all((n == 0) == (label == "now") for n in counts),
            label,
            "Check the chosen crossing time and the two initial velocities.",
            "PAIR_MISMATCH",
            end_tick=tick,
            changed_bytes=counts,
        )
        result[label] = dict(
            timing=x.timing,
            read_tick=x.read_tick,
            changed_bytes=dict(zip(x.eyes, counts, strict=True)),
        )
    return result
