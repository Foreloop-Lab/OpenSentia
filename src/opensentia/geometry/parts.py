"""Construction primitives used for both visual and collision geometry."""

import math
from dataclasses import dataclass, field

from ..errors import require

ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Solid:
    shape: str
    center: tuple
    size: tuple
    volume: float | None
    angles: tuple = ZERO
    link: str = "base"
    mass_scale: float = 1.0
    vertices: tuple = ()
    internal: bool = False


@dataclass(frozen=True)
class Joint:
    kind: str
    pivot: tuple
    axis: tuple
    limits: tuple | None
    damping: float
    link: str = "moving"


@dataclass
class Asset:
    kind: str
    parameters: dict
    density: float
    rgb: tuple
    solids: list[Solid] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    sites: dict = field(default_factory=lambda: {"origin": ZERO})
    apertures: dict = field(default_factory=dict)

    @property
    def mass(self):
        require(
            all(s.volume is not None for s in self.solids),
            "mass",
            "Inspect the compiled mesh inertia.",
        )
        return self.density * math.fsum(s.volume * s.mass_scale for s in self.solids)

    @property
    def volume(self):
        require(
            all(s.volume is not None for s in self.solids),
            "volume",
            "Inspect the compiled mesh geometry.",
        )
        return math.fsum(s.volume for s in self.solids if not s.internal)

    def add(self, shape, center, size, volume, **options):
        require(
            all(v > 0 for v in size)
            and (volume is None and shape == "mesh" or volume is not None and volume > 0),
            "dimensions",
            "Use positive thicknesses and leave room for all walls.",
            "INVALID_GEOMETRY",
        )
        self.solids.append(Solid(shape, tuple(center), tuple(size), volume, **options))

    def box(self, center, dimensions, **options):
        self.add("box", center, tuple(x / 2 for x in dimensions), math.prod(dimensions), **options)

    def sphere(self, center, radius, **options):
        self.add("sphere", center, (radius,), 4 * math.pi * radius**3 / 3, **options)

    def cylinder(self, center, radius, height, **options):
        self.add("cylinder", center, (radius, height / 2), math.pi * radius**2 * height, **options)

    def ellipsoid(self, center, axes, **options):
        self.add("ellipsoid", center, axes, 4 * math.pi * math.prod(axes) / 3, **options)

    def capsule(self, center, radius, shaft, **options):
        self.add(
            "capsule",
            center,
            (radius, shaft / 2),
            math.pi * radius**2 * (shaft + 4 * radius / 3),
            **options,
        )

    def hull(self, vertices, volume, **options):
        self.add("mesh", ZERO, (), volume, vertices=tuple(vertices), **options)

    def ring_wall(self, z0, z1, bottom, top, wall, count):
        """Divide a polygonal frustum into convex sectors around a true open core."""
        half = math.pi / count

        def sector(a, b):
            return math.tan(half) * (z1 - z0) * (a * a + a * b + b * b) / 3

        volume = sector(bottom + wall, top + wall) - sector(bottom, top)
        for i in range(count):
            vertices = []
            for z, inner in ((z0, bottom), (z1, top)):
                for r in (inner, inner + wall):
                    for side in (-1, 1):
                        a = (2 * i + side) * half
                        vertices.append(
                            (r * math.cos(a) / math.cos(half), r * math.sin(a) / math.cos(half), z)
                        )
            self.hull(vertices, volume)

    def tray(self, w, d, h, wall, *, z0=0, link="base"):
        self.box((0, 0, z0 + wall / 2), (w, d, wall), link=link)
        for side in (-1, 1):
            self.box(
                (side * (w - wall) / 2, 0, z0 + (h + wall) / 2), (wall, d, h - wall), link=link
            )
            self.box(
                (0, side * (d - wall) / 2, z0 + (h + wall) / 2),
                (w - 2 * wall, wall, h - wall),
                link=link,
            )
        self.apertures.update(
            interior_width=w - 2 * wall, interior_depth=d - 2 * wall, interior_height=h - wall
        )
        self.sites.update(interior=(0, 0, z0 + wall), rim=(0, 0, z0 + h))


def consistent(ok, reason):
    require(ok, "parameters", reason, "INVALID_GEOMETRY")
