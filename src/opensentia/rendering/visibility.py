"""Conservative, per-eye clipping of physical rectangular luminaires, before exposure."""

import numpy as np

from ..errors import require
from .lighting import axes


def _clip(vertices, normal, distance):
    result = []
    if vertices:
        a = vertices[-1]
        d0 = a @ normal - distance
        for b in vertices:
            d1 = b @ normal - distance
            if (d0 >= 0) != (d1 >= 0):
                result.append(a + (b - a) * (d0 / (d0 - d1)))
            if d1 >= 0:
                result.append(b)
            d0, a = d1, b
    return result


def area_coverage(request, lights):
    """Projected polygons, ignoring occluders. Both faces count, including subpixel intersections."""
    basis = np.asarray(request.axes).reshape(3, 3)
    w, h, f = request.width, request.height, request.focal
    planes = (
        ([0, 1, 0], 0.002),
        ([0, -1, 0], -100.0),
        ([f, w / 2, 0], 0),
        ([-f, w / 2, 0], 0),
        ([0, h / 2, f], 0),
        ([0, h / 2, -f], 0),
    )
    records = []
    for i, lamp in enumerate(lights):
        if lamp["kind"] != "area" or not lamp.get("enabled", True) or not lamp.get("power", 1):
            continue
        a, u, v = axes(lamp["direction"])
        center = np.asarray(lamp["position_m"], float)
        x, y = lamp["size_m"]
        points = [
            center + u * (sx * x * 0.5) + v * (sy * y * 0.5)
            for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
        for eye in request.eyes:
            origin = request.origin(eye)
            poly = [(p - origin) @ basis for p in points]
            for n, d in planes:
                poly = _clip(poly, np.asarray(n), d)
            if len(poly) < 3:
                continue
            px = np.array([[w / 2 + f * p[0] / p[1], h / 2 - f * p[2] / p[1]] for p in poly])
            area = (
                abs(float(px[:, 0] @ np.roll(px[:, 1], -1) - px[:, 1] @ np.roll(px[:, 0], -1))) / 2
            )
            if area > 1.0e-9:
                records.append(
                    dict(
                        eye=int(eye),
                        light=i,
                        back=bool(a @ (origin - center) < 0),
                        fraction=area / (w * h),
                        polygon_px=px.tolist(),
                    )
                )
    return records


def check_lights(request, cfg):
    if cfg["transport"].get("reject_visible_lights", False):
        hits = area_coverage(request, cfg["lighting"])
        require(
            not hits,
            "transport.reject_visible_lights",
            "Move the area emitter outside both eye frusta or explicitly allow it.",
            "LIGHT_IN_VIEW",
            time_s=request.time_s,
            intersections=hits,
        )
