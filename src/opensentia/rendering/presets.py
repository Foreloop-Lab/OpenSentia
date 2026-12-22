"""Explicit, editable starting points for small calibrated scenes."""

from ..errors import require
from .config import SCHEMA

PALETTES = {
    "porcelain": dict(base_color=[225, 222, 192], roughness=0.26, metallic=0.07),
    "brass": dict(base_color=[218, 152, 61], roughness=0.25, metallic=0.84),
    "lacquer": dict(base_color=[18, 65, 74], roughness=0.21, metallic=0.42),
    "chalk": dict(base_color=[184, 191, 200], roughness=0.89, metallic=0.0),
}
ILLUMINATION = {
    "daylight": ([0.78, 0.86, 1.0], 0.28, [1.0, 0.94, 0.87], 3.2),
    "dusk": ([0.34, 0.57, 1.0], 0.32, [1.0, 0.61, 0.36], 3.65),
    "gallery": ([0.79, 0.88, 1.0], 0.16, [1.0, 0.83, 0.63], 3.95),
}


def preset(profile="flat3d", *, environment="gallery", materials=None, seed=41, device=None):
    """Each profile names its exact integration method. No device availability fallback."""
    require(
        profile in ("flat3d", "lit3d", "realtime", "pbr", "pathtraced")
        and environment in ILLUMINATION,
        "preset",
        "Select a 3D profile and a known lighting preset.",
    )
    fill, ambient, key, power = ILLUMINATION[environment]
    lights = [
        dict(kind="environment", color=fill.copy(), power=ambient),
        dict(kind="directional", color=key.copy(), direction=[-0.62, -0.56, 0.87], power=power),
    ]
    result = dict(schema=SCHEMA, profile=profile, seed=seed, lighting=lights)
    if device is not None:
        result["device"] = device
    if materials:
        require(
            all(x in PALETTES for x in materials.values()), "materials", "Select a known finish."
        )
        from copy import deepcopy

        result["materials"] = {k: deepcopy(PALETTES[v]) for k, v in materials.items()}
    return result
