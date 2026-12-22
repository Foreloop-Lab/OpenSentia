"""Visual material bindings without collision or task-dependent fields."""

import re
from copy import deepcopy
from dataclasses import replace

import numpy as np

from ..errors import require
from ..specs import number, vector
from . import textures
from .vectors import dot, unit

DEFAULT = dict(
    base_color=None,
    metallic=0.0,
    roughness=0.52,
    emissive=[0.0, 0.0, 0.0],
    ao=1.0,
    normal_scale=1.0,
    normal_y="up",
    mirror_u=False,
    repeat=[1.0, 1.0],
    filter="trilinear",
    maps={},
    visual_scale=1.0,
    transmission=0.0,
    ior=1.5,
    opacity=1.0,
)


def validate(overrides):
    require(
        isinstance(overrides, dict) and len(overrides) <= 128,
        "render.materials",
        "Provide a mapping of surface slots.",
    )
    result = {}
    assets = {}
    for name, values in overrides.items():
        require(
            isinstance(name, str)
            and (name == "*" or re.fullmatch("[a-z][a-z0-9_-]{0,62}", name))
            and isinstance(values, dict)
            and values.keys() <= DEFAULT.keys(),
            "render.materials",
            "Use valid surface slots and material fields.",
            "UNKNOWN_FIELD",
        )
        data = deepcopy(dict(DEFAULT, **values))
        if data["base_color"] is not None:
            vector(data["base_color"], "base_color", 3, 0, 255, True)
        for k in ("metallic", "roughness", "ao", "opacity", "transmission"):
            number(data[k], k, 0, 1)
        number(data["ior"], "ior", 1.01, 3.0)
        number(data["visual_scale"], "visual_scale", 0.1, 4.0)
        number(data["normal_scale"], "normal_scale", 0, 4)
        vector(data["emissive"], "emissive", 3, 0, 10000)
        vector(data["repeat"], "repeat", 2, 0.01, 256)
        require(
            data["filter"] in ("nearest", "bilinear", "trilinear")
            and data["normal_y"] in ("up", "down")
            and type(data["mirror_u"]) is bool,
            "maps",
            "Use a supported filter and tangent convention.",
        )
        require(isinstance(data["maps"], dict), "maps", "Provide map names or embedded RGB assets.")
        for role, resource in data["maps"].items():
            asset = textures.validate(resource, role)
            assets[name + "." + role] = asset
        result[name] = data
    return result, assets


def bind(scene, names, settings, *, time_s=0.0, visuals=None):
    """Translate author names to local, numeric material slots before rendering."""
    values = settings["materials"]
    visuals = visuals or {}
    if not values and not visuals:
        return scene, settings
    table = []
    solids = []
    for solid in scene.solids:
        name = names[solid.owner]
        if name in visuals:
            require(
                solid.kind == "anchor",
                "asset",
                "Use the body frame for imported surfaces.",
                "RENDER_CONFLICT",
            )
            for surface, mat in visuals[name]._bound_surfaces(solid, time_s):
                solids.append(replace(surface, material=len(table)))
                table.append(mat)
            continue
        entry = values.get(names[solid.owner], values.get("*", DEFAULT))
        scale = entry["visual_scale"]
        changes = dict(material=len(table))
        if scale != 1:
            require(
                solid.kind != "plane",
                "visual_scale",
                "Use a bounded shape for visual scaling.",
                "RENDER_CONFLICT",
            )
            changes.update(
                size=tuple(v * scale for v in solid.size),
                vertices=tuple(tuple(v * scale for v in pt) for pt in solid.vertices),
            )
        table.append(entry)
        solids.append(replace(solid, **changes))
    # Only the sampled geometry crosses the renderer boundary, never future keyframes.
    bound = dict(settings, materials=tuple(table))
    return replace(scene, solids=tuple(solids)), bound


def material(cfg, solid):
    return cfg["materials"][solid.material] if cfg["materials"] else DEFAULT


def tangent_frame(s, p, n):
    """U grows along T. The V axis follows N cross T before any mirroring."""
    if s.kind in ("sphere", "ellipsoid", "cylinder", "capsule"):
        a = p / np.asarray(s.size) if s.kind == "ellipsoid" else p / s.size[0]
        angle = np.arctan2(a[:, 1], a[:, 0])
        u = angle / (2 * np.pi) + 0.5
        if s.kind in ("sphere", "ellipsoid"):
            v = np.arcsin(np.clip(a[:, 2], -1, 1)) / np.pi + 0.5
            extent = np.full(
                len(u), np.pi * min(s.size) if s.kind == "ellipsoid" else np.pi * s.size[0]
            )
        else:
            height = s.size[1] + (s.size[0] if s.kind == "capsule" else 0)
            v = 0.5 + 0.5 * p[:, 2] / height
            extent = np.full(len(u), min(2 * height, 2 * np.pi * s.size[0]))
        t = np.column_stack([-np.sin(angle), np.cos(angle), np.zeros_like(u)])
        if s.kind == "ellipsoid":
            t *= s.size
        if s.kind == "cylinder":
            cap = abs(n[:, 2]) > 0.9999
            u[cap] = 0.5 + 0.5 * a[cap, 0]
            v[cap] = 0.5 + 0.5 * a[cap, 1] * n[cap, 2]
            t[cap] = [1, 0, 0]
        uv = np.column_stack([u, v])
    else:
        reference = np.where((np.abs(n[:, 0]) > 0.8)[:, None], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        t = unit(reference - dot(n, reference)[:, None] * n)
        b = np.cross(n, t)
        uv = np.column_stack([dot(p, t), dot(p, b)])
        if s.kind == "box":
            span = np.column_stack([np.abs(t) @ s.size, np.abs(b) @ s.size]) * 2
            uv = uv / span + 0.5
            extent = span.min(axis=1)
        else:
            extent = np.ones(len(p))
    t = unit(t - dot(n, t)[:, None] * n)
    return uv, t, np.cross(n, t), extent


def evaluate(s, p, n, view, footprint, m, base, *, frame=None):
    count = len(p)
    color = np.broadcast_to(base, (count, 3)).copy()
    maps = m["maps"]
    rough = np.full(count, float(m["roughness"]))
    metal = np.full(count, float(m["metallic"]))
    ao = np.full(count, float(m["ao"]))
    glow = np.broadcast_to(np.asarray(m["emissive"], float), (count, 3)).copy()
    if maps:
        uv, t, b, extent = frame if frame is not None else tangent_frame(s, p, n)
        if m["mirror_u"]:
            uv[:, 0] = 1 - uv[:, 0]
            t = -t
        uv *= m["repeat"]
        span = (
            footprint
            * max(m["repeat"])
            / (np.maximum(1e-6, extent) * np.maximum(0.1, abs(dot(view, n))))
        )
        for role, tex in maps.items():
            if role == "alpha":
                continue
            value = textures.sample(tex, role, uv, m["filter"], span)
            if role == "color":
                color *= value
            if role == "emissive":
                glow *= value
            if role == "roughness":
                rough *= value[:, 0]
            if role == "metallic":
                metal *= value[:, 0]
            if role == "occlusion":
                ao *= value[:, 0]
            if role == "normal":
                q = value * 2 - 1
                q[:, :2] *= m["normal_scale"]
                if m["normal_y"] == "down":
                    q[:, 1] *= -1
                normal = (
                    t * q[:, 0, None] + b * q[:, 1, None] + n * np.maximum(0.001, q[:, 2, None])
                )
                n = unit(normal)
    return color, n, rough, metal, ao, glow
