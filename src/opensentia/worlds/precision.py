"""Shared, non-mutating physics diagnostics for initial and live state."""

import numpy as np


def precision_warnings(world, bodies=None):
    """Flag scale risks without changing geometry or the integration step."""
    thicknesses, motion, masses = [], [], []
    warnings = []
    for name, body in world.objects.items():
        if not body.contact:
            continue
        for part in body.asset.solids:
            if not part.internal and part.shape == "box":
                thicknesses.append((2 * min(part.size), name))
        if body.mobility == "free":
            mass = body.mass_kg if bodies is None else bodies[name]["mass_kg"]
            if mass is not None:
                masses.append(mass)
            speed = np.linalg.norm(
                body.velocity_m_s if bodies is None else bodies[name]["velocity_m_s"]
            )
            motion.append(float(speed / world.physics_hz))
    if thicknesses and motion:
        width, name = min(thicknesses)
        travel = sum(sorted(motion, reverse=True)[:2])
        if travel >= width:
            warnings.append(
                dict(
                    body=name,
                    code="STEP_TRAVEL_REACHES_THICKNESS",
                    thickness_m=width,
                    travel_bound_m=travel,
                )
            )
    if masses and max(masses) >= 1000 * min(masses):
        warnings.append(dict(code="LARGE_MASS_RATIO", ratio=max(masses) / min(masses)))
    return warnings
