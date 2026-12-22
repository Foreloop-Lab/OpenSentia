"""Original procedural geometry. All sizes are in metres, angles in radians."""

import math
import random

from ..errors import require
from ..geometry.parts import ZERO, Asset, Joint, consistent
from ..specs import number, vector
from .catalog import DESIGNS


def _geometric(a, p, seed):
    kind = a.kind
    if kind == "sphere":
        a.sphere(ZERO, p["radius_m"])
        z = p["radius_m"]
    elif kind == "box":
        a.box(ZERO, (p["width_m"], p["depth_m"], p["height_m"]))
        z = p["height_m"] / 2
    elif kind == "ellipsoid":
        a.ellipsoid(ZERO, tuple(p[k + "_radius_m"] for k in "xyz"))
        z = p["z_radius_m"]
    elif kind == "cylinder":
        a.cylinder(ZERO, p["radius_m"], p["height_m"])
        z = p["height_m"] / 2
    elif kind == "capsule":
        a.capsule(ZERO, p["radius_m"], p["shaft_m"])
        z = p["shaft_m"] / 2 + p["radius_m"]
    elif kind == "ring":
        z = p["height_m"] / 2
        r = p["inner_radius_m"]
        a.ring_wall(-z, z, r, r, p["thickness_m"], p["segments"])
        a.apertures["clear_diameter"] = 2 * r
    elif kind == "cone":
        n, r, h = p["segments"], p["radius_m"], p["height_m"]
        z = h / 2
        vertices = [
            (r * math.cos(2 * i * math.pi / n), r * math.sin(2 * i * math.pi / n), -z)
            for i in range(n)
        ]
        a.hull(vertices + [(0, 0, z)], n * r * r * math.sin(2 * math.pi / n) * h / 6)
    else:
        rng = random.Random(f"convex/{seed}")
        axes = []
        vertices = []
        for i in range(3):
            distances = []
            for direction in (-1, 1):
                v = [0.0, 0.0, 0.0]
                length = p["radius_m"] * (1 + rng.uniform(-1, 1) * p["jitter_ratio"])
                v[i] = direction * length
                vertices.append(tuple(v))
                distances.append(length)
            axes.append(sum(distances))
        a.hull(vertices, math.prod(axes) / 6)
        a.sites.update(bottom=vertices[-2], top=vertices[-1])
        return
    a.sites.update(bottom=(0, 0, -z), top=(0, 0, z))


def _spatial(a, p):
    kind = a.kind
    h = p["height_m"]
    a.sites.update(top=(0, 0, h), bottom=ZERO)
    if kind == "column":
        a.cylinder((0, 0, h / 2), p["radius_m"], h)
        return
    w, d = p["width_m"], p["depth_m"]
    if kind == "table":
        b, leg = p["board_m"], p["leg_m"]
        consistent(b < h and 2 * leg < min(w, d), "Legs and slab must fit inside the table.")
        a.box((0, 0, h - b / 2), (w, d, b))
        for x in (-1, 1):
            for y in (-1, 1):
                a.box((x * (w - leg) / 2, y * (d - leg) / 2, (h - b) / 2), (leg, leg, h - b))
    elif kind == "solid-panel":
        a.box((0, 0, h / 2), (w, d, h))
    elif kind == "perforated-panel":
        ow, oh = p["opening_width_m"], p["opening_height_m"]
        consistent(ow < w and oh < h, "The opening must fit inside the panel.")
        for s in (-1, 1):
            a.box((s * (w + ow) / 4, 0, h / 2), ((w - ow) / 2, d, h))
            a.box((0, 0, h / 2 + s * (h + oh) / 4), (ow, d, (h - oh) / 2))
        a.apertures.update(width=ow, height=oh)
        a.sites["opening"] = (0, 0, h / 2)
    elif kind in ("doorframe", "tunnel"):
        t = p["wall_m"]
        consistent(2 * t < min(w, h), "Leave an accessible passage between the posts.")
        a.box((0, 0, h - t / 2), (w, d, t))
        for s in (-1, 1):
            a.box((s * (w - t) / 2, 0, (h - t) / 2), (t, d, h - t))
        if kind == "tunnel":
            a.box((0, 0, t / 2), (w - 2 * t, d, t))
        bottom = t if kind == "tunnel" else 0
        a.apertures.update(width=w - 2 * t, height=h - t - bottom, length=d)
        a.sites.update(
            entry=(0, -d / 2, (bottom + h - t) / 2), exit=(0, d / 2, (bottom + h - t) / 2)
        )
    else:
        t, n = p["wall_m"], p["levels"]
        gap = (h - (n + 1) * t) / n
        consistent(gap > 0 and 2 * t < min(w, d), "Reduce the number of levels or wall thickness.")
        a.box((0, (d - t) / 2, h / 2), (w, t, h))
        for s in (-1, 1):
            a.box((s * (w - t) / 2, -t / 2, h / 2), (t, d - t, h))
        for i in range(n + 1):
            z = t / 2 + i * (gap + t)
            a.box((0, -t / 2, z), (w - 2 * t, d - t, t))
            a.sites[f"level-{i}"] = (0, -t / 2, z + t / 2)
        a.apertures.update(width=w - 2 * t, height=gap, depth=d - t)


def _containers(a, p):
    kind = a.kind
    h, t = p["height_m"], p["wall_m"]
    consistent(2 * t < h, "Leave a positive interior height.")
    if kind in ("cup", "bottle", "bowl"):
        n = p["segments"]
        radius = p.get("inner_radius_m", p.get("base_radius_m"))
        rim = p.get("neck_radius_m", p.get("rim_radius_m", radius))
        a.cylinder((0, 0, t / 2), (radius + t) / math.cos(math.pi / n), t)
        if kind == "bottle":
            consistent(rim < radius, "The neck must be narrower than the bottle.")
            a.ring_wall(t, h * 0.57, radius, radius, t, n)
            a.ring_wall(h * 0.57, h * 0.76, radius, rim, t, n)
            a.ring_wall(h * 0.76, h, rim, rim, t, n)
        else:
            consistent(rim >= radius, "Keep the flared rim at least as wide as the base.")
            a.ring_wall(t, h, radius, rim, t, n)
        a.apertures.update(clear_diameter=2 * rim, base_diameter=2 * radius, interior_height=h - t)
        a.sites.update(interior=(0, 0, t), rim=(0, 0, h))
        return
    w, d = p["width_m"], p["depth_m"]
    consistent(2 * t < min(w, d), "Leave room for the contents.")
    gap = 0.001
    if kind == "lidded-box":
        a.tray(w, d, h - t, t)
        pivot = (0, d / 2, h - t + gap)
        a.box((0, 0, h - t / 2 + gap), (w, d, t), link="moving")
        a.joints.append(Joint("hinge", pivot, (-1, 0, 0), (0, p["limit_rad"]), 0.04))
        a.sites.update(pivot=pivot, handle=(0, -d / 2, h - t / 2 + gap))
    else:
        travel = p["travel_m"]
        consistent(
            2 * t + 2 * gap < min(w / 2, d / 2, h - t) and travel < d - t,
            "Leave clearance for the sliding tray and keep travel below cabinet depth.",
        )
        for s in (-1, 1):
            a.box((s * (w - t) / 2, 0, h / 2), (t, d, h))
            a.box((0, 0, h / 2 + s * (h - t) / 2), (w - 2 * t, d, t))
        a.box((0, (d - t) / 2, h / 2), (w - 2 * t, t, h - 2 * t))
        a.tray(
            w - 2 * (t + gap), d - 2 * (t + gap), h - 2 * (t + gap), t, z0=t + gap, link="moving"
        )
        a.joints.append(Joint("slide", ZERO, (0, -1, 0), (0, travel), 0.5))
        a.sites["handle"] = (0, -d / 2 + t + gap, h / 2)


def _mechanism(a, p):
    kind = a.kind
    if kind in ("ramp", "chute"):
        length, w, b, angle = p["length_m"], p["width_m"], p["board_m"], p["angle_rad"]
        sn, cs = math.sin(angle), math.cos(angle)
        mid = (length * sn + b * cs) / 2
        a.box((0, 0, mid), (length, w, b), angles=(0, angle, 0))
        for sign, key in ((-1, "entry"), (1, "exit")):
            a.sites[key] = (
                sign * length * cs / 2 + b * sn / 2,
                0,
                mid - sign * length * sn / 2 + b * cs / 2,
            )
        if kind == "chute":
            r = p["rail_m"]
            consistent(w > 2 * b, "Leave a clear path between rails.")
            for sign in (-1, 1):
                a.box(
                    ((r + b) * sn / 2, sign * (w - b) / 2, mid + (r + b) * cs / 2),
                    (length, b, r),
                    angles=(0, angle, 0),
                )
            a.apertures.update(width=w - 2 * b)
    elif kind == "funnel":
        r, t, h, n = p["inlet_radius_m"], p["neck_radius_m"], p["height_m"], p["segments"]
        consistent(r > t, "The funnel must taper toward the neck.")
        a.ring_wall(0, h * 0.22, t, t, p["wall_m"], n)
        a.ring_wall(h * 0.22, h, t, r, p["wall_m"], n)
        a.sites.update(entry=(0, 0, h), exit=ZERO)
        a.apertures.update(clear_diameter=2 * t, inlet_diameter=2 * r)
    elif kind == "pendulum":
        length, r, b = p["length_m"], p["rod_m"], p["bob_m"]
        consistent(
            length > b and b > r, "The bob must fit below the pivot and be wider than the rod."
        )
        a.cylinder((0, 0, -length / 2), r, length, link="moving")
        a.sphere((0, 0, -length), b, link="moving")
        a.joints.append(Joint("hinge", ZERO, (0, 1, 0), (-p["limit_rad"], p["limit_rad"]), 0.0005))
        a.sites.update(pivot=ZERO, bob=(0, 0, -length))
    elif kind == "seesaw":
        length, w, b, height = p["length_m"], p["width_m"], p["board_m"], p["pivot_m"]
        limit = p["limit_rad"]
        consistent(
            height > math.sin(limit) * length / 2 + b / 2,
            "Raise the pivot or decrease the tilt limit.",
        )
        pivot = (0, 0, height)
        a.box((0, 0, (height - b) / 2), (b, w * 0.75, height - b))
        a.box(pivot, (length, w, b), link="moving")
        a.joints.append(Joint("hinge", pivot, (0, 1, 0), (-limit, limit), 0.01))
        a.sites.update(
            pivot=pivot,
            left=(-length / 2, 0, height + b / 2),
            right=(length / 2, 0, height + b / 2),
        )
    elif kind == "hinged-door":
        w, d, h = p["width_m"], p["depth_m"], p["height_m"]
        pivot = (-w / 2, -d / 2, h / 2)
        a.box((-w / 2 - d / 2 - 0.002, 0, h / 2), (d, d, h))
        a.box((0, 0, h / 2), (w, d, h), link="moving")
        a.joints.append(Joint("hinge", pivot, (0, 0, -1), (0, p["limit_rad"]), 0.06))
        a.sites.update(pivot=pivot, handle=(w * 0.4, -d / 2, h / 2))
    else:
        r, h = p["radius_m"], p["height_m"]
        a.cylinder((0, 0, h * 0.24), r * 0.38, h * 0.48)
        a.cylinder((0, 0, h * 0.75), r, h * 0.5, link="moving")
        a.joints.append(Joint("hinge", (0, 0, h / 2), (0, 0, 1), None, 0.003))
        a.sites.update(top=(0, 0, h), pivot=(0, 0, h / 2))


def _composite(a, p):
    kind = a.kind
    if kind == "domino":
        w, d, h = p["width_m"], p["depth_m"], p["height_m"]
        consistent(w < h, "A domino must be taller than its tipping width.")
        a.box((0, 0, h / 2), (w, d, h))
        a.sites.update(top=(0, 0, h), push=(0, 0, h * 0.9))
    elif kind == "arch-block":
        w, d, h, r = p["width_m"], p["depth_m"], p["height_m"], p["opening_width_m"] / 2
        leg, n = p["straight_m"], p["segments"]
        consistent(2 * r < w and leg + r < h, "Fit the full curved opening inside the block.")
        for side in (-1, 1):
            a.box((side * (w / 2 + r) / 2, 0, h / 2), (w / 2 - r, d, h))
        for j in range(n):
            x1, x2 = -r + 2 * r * j / n, -r + 2 * r * (j + 1) / n
            z1, z2 = (leg + math.sqrt(max(0, r * r - x * x)) for x in (x1, x2))
            vertices = [
                (x, y, z)
                for y in (-d / 2, d / 2)
                for x, z in ((x1, z1), (x1, h), (x2, z2), (x2, h))
            ]
            a.hull(vertices, (x2 - x1) * d * (h - (z1 + z2) / 2))
        a.apertures.update(width=2 * r, height=leg + r, straight=leg)
        a.sites.update(top=(0, 0, h), opening=(0, 0, leg / 2))
    elif kind == "spool":
        r, b, length, f = p["radius_m"], p["axle_radius_m"], p["length_m"], p["flange_m"]
        consistent(
            r > b and 2 * f < length, "Make the axle narrower than the flanges and leave a gap."
        )
        a.cylinder(ZERO, b, length - 2 * f, angles=(math.pi / 2, 0, 0))
        for s in (-1, 1):
            a.cylinder((0, s * (length - f) / 2, 0), r, f, angles=(math.pi / 2, 0, 0))
        a.sites.update(top=(0, 0, r), bottom=(0, 0, -r))
    elif kind == "weighted-tumbler":
        r, b = p["radius_m"], p["top_radius_m"]
        consistent(b < r, "Keep the head smaller than the spherical base.")
        a.sphere((0, 0, r), r)
        a.sphere((0, 0, 2 * r + b * 0.72), b, mass_scale=0.08)
        a.sphere((0, 0, 0.5 * r), 0.44 * r, mass_scale=p["ballast_ratio"], internal=True)
        a.sites.update(top=(0, 0, 2 * r + b * 1.72), ballast=(0, 0, 0.5 * r))
    else:
        r, stem = p["radius_m"], p["stem_m"]
        a.ellipsoid((0, 0, r * 0.9), (r, 0.94 * r, 0.9 * r))
        for sign in (-1, 1):
            a.ellipsoid((sign * r * 0.39, 0, r * 1.26), (r * 0.59, r * 0.8, r * 0.57))
        a.capsule((0, 0, r * 1.7 + stem / 2), r * 0.07, stem, angles=(0, 0.18, 0))
        a.sites.update(stem=(0, 0, r * 1.7 + stem), bottom=ZERO)


def generate_prop(name, parameters=None, *, density=600.0, rgb=(101, 148, 175), seed=0):
    require(
        isinstance(name, str) and name in DESIGNS,
        "kind",
        "Use a registered generator.",
        "UNSUPPORTED_PROP",
    )
    design = DESIGNS[name]
    p = design.resolve({} if parameters is None else parameters)
    number(density, "density_kg_m3", 0.1, 50000)
    color = vector(rgb, "rgb", 3, 0, 255, True)
    number(seed, "seed", 0, 2**63 - 1, integer=True)
    asset = Asset(name, p, density, color)
    if design.category == "geometric":
        _geometric(asset, p, seed)
    else:
        {
            "spatial": _spatial,
            "container": _containers,
            "mechanism": _mechanism,
            "composite": _composite,
        }[design.category](asset, p)
    return asset
