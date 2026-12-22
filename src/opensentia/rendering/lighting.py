"""Local direct lighting, shadow visibility and a GGX microfacet response."""

import numpy as np

from ..errors import require
from ..geometry.intersect import cast, dot, unit
from ..specs import number, vector

DEFAULT_LIGHTS = [
    dict(kind="environment", color=[0.84, 0.91, 1.0], power=0.28),
    dict(kind="directional", direction=[-0.54, -0.64, 0.91], color=[1.0, 0.92, 0.82], power=3.55),
]
COMMON = dict(enabled=True, color=[1.0, 1.0, 1.0], power=1.0)
KINDS = {
    "directional": dict(
        direction=[-0.54, -0.64, 0.91], angular_radius_rad=0.045, casts_shadow=True
    ),
    "point": dict(position_m=[-1.0, 0.0, 2.5], radius_m=0.08, casts_shadow=True),
    "spot": dict(
        position_m=[0.0, 0.0, 2.5],
        direction=[0.0, 1.0, -1.0],
        inner_deg=18.0,
        outer_deg=30.0,
        radius_m=0.04,
        casts_shadow=True,
    ),
    "area": dict(
        position_m=[-0.45, 1.0, 2.5],
        direction=[0.0, 0.0, -1.0],
        size_m=[0.7, 0.45],
        casts_shadow=True,
    ),
    "environment": dict(),
}


def expand(lights):
    require(
        isinstance(lights, list) and len(lights) <= 12,
        "render.lighting",
        "Use up to twelve lights.",
    )
    result = []
    for light in lights:
        require(
            isinstance(light, dict)
            and isinstance(light.get("kind"), str)
            and light["kind"] in KINDS,
            "render.lighting.kind",
            "Choose directional, point, spot, area or environment.",
        )
        base = dict(COMMON, **KINDS[light["kind"]], kind=light["kind"])
        require(
            light.keys() <= base.keys(),
            "render.lighting",
            "Use fields appropriate for this light.",
            "UNKNOWN_FIELD",
        )
        item = dict(base, **light)
        require(
            type(item["enabled"]) is bool and type(item.get("casts_shadow", True)) is bool,
            "light",
            "Use boolean light switches.",
        )
        vector(item["color"], "color", 3, 0, 1000)
        number(item["power"], "power", 0, 1e6)
        if "direction" in item:
            d = vector(item["direction"], "direction")
            require(np.linalg.norm(d) > 1e-6, "direction", "Choose a nonzero direction.")
        if "position_m" in item:
            vector(item["position_m"], "position_m")
        if "size_m" in item:
            vector(item["size_m"], "size_m", 2, 0.001, 1000)
        if "radius_m" in item:
            number(item["radius_m"], "radius_m", 0, 100)
        if "angular_radius_rad" in item:
            number(item["angular_radius_rad"], "angular_radius_rad", 0, 1)
        if item["kind"] == "spot":
            number(item["inner_deg"], "inner_deg", 0, 89)
            number(item["outer_deg"], "outer_deg", item["inner_deg"] + 0.01, 89.99)
        result.append(item)
    return result


def axes(direction):
    a = unit(np.asarray(direction, float))
    u = unit(np.cross([0.0, 0.0, 1.0] if abs(a[2]) < 0.98 else [1.0, 0.0, 0.0], a))
    return a, u, np.cross(a, u)


def _sample(light, points, x, y):
    kind = light["kind"]
    if kind == "directional":
        a, u, v = axes(light["direction"])
        rad = np.tan(light["angular_radius_rad"])
        sign = unit(a + (u * x + v * y) * rad)
        return (
            np.broadcast_to(sign, points.shape),
            np.full(len(points), np.inf),
            np.ones(len(points)),
        )
    source = np.asarray(light["position_m"])
    a, u, v = axes(light.get("direction", [0, 0, -1]))
    if kind == "area":
        width, height = light["size_m"]
        source = source + (u * x * width + v * y * height) * 0.5
    elif x or y:
        source = source + (u * x + v * y) * light["radius_m"]
    to_light = source - points
    dist = np.linalg.norm(to_light, axis=1)
    rays = unit(to_light)
    gain = 1 / np.maximum(0.0001, dist * dist)
    if kind == "spot":
        inner, outer = np.cos(np.deg2rad([light["inner_deg"], light["outer_deg"]]))
        gain *= np.clip((-rays @ a - outer) / (inner - outer), 0, 1) ** 2
    if kind == "area":
        gain *= np.maximum(0, -rays @ a) * width * height
    return rays, dist, gain


def ggx(color, rough, metal, n, v, light):
    h = unit(light + v)
    nv = np.clip(dot(n, v), 0.001, 1)
    nl = np.clip(dot(n, light), 0.001, 1)
    nh = np.clip(dot(n, h), 0, 1)
    vh = np.clip(dot(v, h), 0, 1)
    alpha = np.maximum(0.045, rough) ** 2
    a2 = alpha * alpha
    d = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)

    def g(z):
        return 2 * z / (z + np.sqrt(a2 + (1 - a2) * z * z))

    f0 = 0.04 * (1 - metal[:, None]) + color * metal[:, None]
    f = f0 + (1 - f0) * (1 - vh[:, None]) ** 5
    diffuse = (1 - f) * (1 - metal[:, None]) * color / np.pi
    specular = f * (d * g(nv) * g(nl) / (4 * nv * nl))[:, None]
    return diffuse + specular


def shade(scene, cfg, points, directions, geo, normals, albedo, rough, metal, ao, glow):
    result = glow.copy()
    rng = np.random.default_rng(cfg["seed"])
    for light in cfg["lighting"]:
        if not light["enabled"]:
            continue
        intensity = np.asarray(light["color"]) * light["power"]
        if light["kind"] == "environment":
            result += intensity * albedo * ao[:, None]
            continue
        samples = cfg["sampling"].get("shadow_samples", 4) if cfg["shadows"] == "soft" else 1
        for _ in range(samples):
            x, y = (rng.random(2) * 2 - 1) if samples > 1 else (0.0, 0.0)
            if light["kind"] != "area" and samples > 1:
                radius = np.sqrt((x + 1) * 0.5)
                x, y = radius * np.cos(y * np.pi), radius * np.sin(y * np.pi)
            vec, dist, strength = _sample(light, points, x, y)
            nl = dot(normals, vec)
            usable = (nl > 0) & (dot(geo, vec) > 0) & (strength > 0)
            if light["casts_shadow"] and cfg["shadows"] != "off" and usable.any():
                ids, _ = cast(
                    scene,
                    points[usable] + geo[usable] * 1e-6,
                    vec[usable],
                    limit=dist[usable] - 2e-6,
                    shadow=True,
                    cfg=cfg,
                )
                usable[usable] = ids < 0
            if not usable.any():
                continue
            flux = (strength[usable] * nl[usable] / samples)[:, None] * intensity
            response = (
                ggx(
                    albedo[usable],
                    rough[usable],
                    metal[usable],
                    normals[usable],
                    -directions[usable],
                    vec[usable],
                )
                if cfg["integrator"] == "pbr"
                else albedo[usable] / np.pi
            )
            result[usable] += response * flux
    return result
