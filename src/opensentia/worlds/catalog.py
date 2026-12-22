"""Data-only descriptions of the original procedural prop families."""

from dataclasses import dataclass

from ..errors import require
from ..specs import number

PROFILE = {
    "soft": (0.018, 1.0),
    "hard": (0.005, 0.8),
    "elastic": (0.006, 0.32),
    "damped": (0.008, 1.35),
}

CATEGORIES = ("geometric", "spatial", "container", "mechanism", "composite")


@dataclass(frozen=True)
class Parameter:
    default: float
    minimum: float
    maximum: float
    unit: str

    def validate(self, name, value):
        return number(value, name, self.minimum, self.maximum, integer=self.unit == "count")


@dataclass(frozen=True)
class Design:
    category: str
    parameters: dict[str, Parameter]
    features: tuple
    origin: str
    approximation: str
    mobility: str

    def resolve(self, overrides):
        require(
            isinstance(overrides, dict) and set(overrides) <= set(self.parameters),
            "parameters",
            "Use the supported parameters for this shape.",
            supported=sorted(self.parameters),
        )
        return {
            key: p.validate(key, overrides.get(key, p.default))
            for key, p in self.parameters.items()
        }


def descriptor(
    kind,
    features,
    /,
    *,
    origin="base-center",
    approx="Analytic primitive geometry.",
    mobility="fixed",
    **kwargs,
):
    params = {}
    for name, value in kwargs.items():
        if isinstance(value, tuple):
            x, lo, hi = value
        else:
            x, lo, hi = value, round(value * 0.2, 8), round(value * 5, 8)
        unit = (
            "rad"
            if name.endswith("_rad")
            else (
                "count"
                if name in ("levels", "segments")
                else ("ratio" if name.endswith("_ratio") else "m")
            )
        )
        params[name] = Parameter(x, lo, hi, unit)
    return Design(CATEGORIES[kind], params, tuple(features.split()), origin, approx, mobility)


def primitive(features, **kwargs):
    return descriptor(0, features, origin="center", mobility="free", **kwargs)


def composite(features, **kwargs):
    return descriptor(4, features, mobility="free", **kwargs)


FACETS = (
    "Convex polygon sectors define the actual inner radius. Small rolling ripples are possible."
)
SEGMENTS = (16, 8, 48)


def length(default):
    return default, 0.001, 20.0


def radius(default):
    return default, 0.001, 10.0


DESIGNS = {
    "sphere": primitive("roll bounce", radius_m=radius(0.04)),
    "box": primitive(
        "stack block", width_m=length(0.12), depth_m=length(0.12), height_m=length(0.12)
    ),
    "ellipsoid": primitive(
        "roll anisotropic",
        x_radius_m=radius(0.08),
        y_radius_m=radius(0.05),
        z_radius_m=radius(0.04),
    ),
    "cylinder": primitive("roll stack", radius_m=radius(0.05), height_m=length(0.16)),
    "cone": primitive(
        "tip roll",
        radius_m=radius(0.06),
        height_m=length(0.14),
        segments=SEGMENTS,
        approx="Faceted convex cone. The origin is halfway up its height.",
    ),
    "capsule": primitive("roll rounded", radius_m=radius(0.03), shaft_m=length(0.10)),
    "ring": primitive(
        "aperture roll",
        inner_radius_m=0.05,
        thickness_m=0.016,
        height_m=0.028,
        segments=SEGMENTS,
        approx=FACETS,
    ),
    "irregular-convex": primitive(
        "irregular roll",
        radius_m=0.06,
        jitter_ratio=(0.26, 0.02, 0.45),
        approx="Seeded convex bipyramid with six axial vertices.",
    ),
    "table": descriptor(
        1, "support legs", width_m=1.6, depth_m=0.9, height_m=0.72, board_m=0.055, leg_m=0.065
    ),
    "solid-panel": descriptor(
        1,
        "occlusion block",
        width_m=(0.54, 0.02, 20),
        depth_m=(0.025, 0.001, 2),
        height_m=(0.65, 0.02, 20),
    ),
    "perforated-panel": descriptor(
        1,
        "occlusion aperture",
        width_m=0.65,
        depth_m=0.04,
        height_m=0.65,
        opening_width_m=0.21,
        opening_height_m=0.21,
    ),
    "doorframe": descriptor(
        1, "passage aperture", width_m=0.6, depth_m=0.08, height_m=0.68, wall_m=0.05
    ),
    "column": descriptor(1, "support occlusion", radius_m=0.07, height_m=0.65),
    "tunnel": descriptor(
        1, "occlusion passage cover", width_m=0.4, depth_m=0.75, height_m=0.32, wall_m=0.025
    ),
    "shelf": descriptor(
        1,
        "support compartment",
        width_m=1.0,
        depth_m=0.4,
        height_m=1.2,
        wall_m=0.03,
        levels=(3, 1, 10),
    ),
    "cup": descriptor(
        2,
        "containment open-top",
        inner_radius_m=0.092,
        wall_m=0.009,
        height_m=0.2,
        segments=SEGMENTS,
        approx=FACETS,
    ),
    "bowl": descriptor(
        2,
        "containment open-top flared",
        base_radius_m=0.065,
        rim_radius_m=0.17,
        height_m=0.12,
        wall_m=0.01,
        segments=SEGMENTS,
        approx=FACETS,
    ),
    "bottle": descriptor(
        2,
        "containment open-top neck",
        inner_radius_m=0.088,
        neck_radius_m=0.037,
        height_m=0.32,
        wall_m=0.008,
        segments=SEGMENTS,
        approx=FACETS,
    ),
    "lidded-box": descriptor(
        2,
        "containment hinge cover",
        width_m=0.38,
        depth_m=0.32,
        height_m=0.25,
        wall_m=0.016,
        limit_rad=(1.8, 0.1, 2.8),
        mobility="joint",
    ),
    "drawer": descriptor(
        2,
        "containment slide cover",
        width_m=0.48,
        depth_m=0.45,
        height_m=0.25,
        wall_m=0.016,
        travel_m=0.34,
        mobility="joint",
    ),
    "ramp": descriptor(
        3, "incline roll", width_m=0.42, length_m=0.85, board_m=0.035, angle_rad=(0.26, 0.01, 1.2)
    ),
    "chute": descriptor(
        3,
        "incline guide rails",
        width_m=0.32,
        length_m=0.90,
        board_m=0.025,
        rail_m=0.1,
        angle_rad=(0.24, 0.01, 1.2),
    ),
    "funnel": descriptor(
        3,
        "guide aperture neck",
        inlet_radius_m=0.21,
        neck_radius_m=0.057,
        height_m=0.23,
        wall_m=0.009,
        segments=SEGMENTS,
        approx=FACETS,
    ),
    "pendulum": descriptor(
        3,
        "hinge swing pivot",
        length_m=0.5,
        rod_m=0.008,
        bob_m=0.05,
        limit_rad=(2.6, 0.1, 3.14),
        origin="pivot",
        mobility="joint",
    ),
    "seesaw": descriptor(
        3,
        "hinge lever pivot",
        length_m=0.95,
        width_m=0.18,
        board_m=0.036,
        pivot_m=0.21,
        limit_rad=(0.35, 0.05, 1.2),
        mobility="joint",
    ),
    "hinged-door": descriptor(
        3,
        "hinge occlusion passage",
        width_m=0.48,
        depth_m=0.029,
        height_m=0.57,
        limit_rad=(1.8, 0.1, 3.05),
        mobility="joint",
    ),
    "turntable": descriptor(
        3, "spin support hinge", radius_m=0.32, height_m=0.10, mobility="joint"
    ),
    "domino": composite("topple contact", width_m=0.035, depth_m=0.095, height_m=0.2),
    "arch-block": composite(
        "bridge aperture",
        width_m=0.32,
        depth_m=0.12,
        height_m=0.26,
        opening_width_m=0.20,
        straight_m=0.1,
        segments=(12, 6, 24),
        approx="Segmented semicircular arch over two feet.",
    ),
    "spool": composite(
        "roll axle",
        radius_m=0.09,
        axle_radius_m=0.04,
        length_m=0.18,
        flange_m=0.024,
        origin="center",
    ),
    "weighted-tumbler": composite(
        "restore roll ballast",
        radius_m=0.075,
        top_radius_m=0.047,
        ballast_ratio=(8.0, 2.0, 30.0),
        approx="Heavy lower hemisphere proxy and light head over a spherical base.",
    ),
    "apple": composite(
        "irregular roll stem",
        radius_m=0.055,
        stem_m=0.032,
        approx="Overlapping lobes and a capsule stem. Mass includes the overlap.",
    ),
}
REFERENCE = ("sphere", "box", "solid-panel", "table")
