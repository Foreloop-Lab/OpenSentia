"""Public signal metadata. No scene state or raw plugin configuration crosses this boundary."""

import math
from copy import deepcopy
from dataclasses import dataclass

from ..errors import require
from ..storage import canonical, sha

OPTICS = (
    "intrinsics",
    "projection",
    "size_px",
    "sampling",
    "optics",
    "distortion",
    "optical_clock_hz",
    "readout_ticks",
    "exposure_window_ticks",
    "first_exposure",
    "ortho_width_m",
    "meters_per_pixel",
)


def valid_image(item: dict) -> bool:
    """Validate geometry at binding time, not on every frame."""
    size = item.get("size_px")
    names = item.get("views")
    grouped = item.get("grouped")
    intrinsics = item.get("intrinsics")
    shape = item.get("shape")
    projection = item.get("projection")
    color = item.get("color")

    def positive(v):
        return type(v) in (int, float) and 0 < v < math.inf

    return bool(
        item.get("dtype") == "uint8"
        and color in ("rgb", "mono")
        and isinstance(size, (tuple, list))
        and len(size) == 2
        and all(type(n) is int and n > 0 for n in size)
        and isinstance(names, (tuple, list))
        and names
        and all(isinstance(k, str) and k for k in names)
        and len(set(names)) == len(names)
        and type(grouped) is bool
        and (grouped or len(names) == 1)
        and isinstance(shape, (tuple, list))
        and tuple(shape)
        == ((len(names),) if grouped else ()) + (size[1], size[0], 3 if color == "rgb" else 1)
        and projection in ("perspective", "orthographic")
        and (
            projection != "orthographic"
            or (
                len(names) == 1
                and positive(item.get("ortho_width_m"))
                and positive(item.get("meters_per_pixel"))
            )
        )
        and isinstance(intrinsics, (tuple, list))
        and len(intrinsics) == len(names)
        and all(
            isinstance(row, (tuple, list))
            and len(row) == 4
            and all(type(x) in (int, float) and -math.inf < x < math.inf for x in row)
            and row[0] > 0
            and row[1] > 0
            for row in intrinsics
        )
        and (
            "axes" not in item
            or (
                isinstance(item["axes"], (tuple, list))
                and tuple(item["axes"]) == (("view",) if grouped else ()) + ("y", "x", "channel")
                and item.get("color_space") == "sRGB"
                and item.get("unit") == "code"
                and item.get("semantic") == ("rgb" if color == "rgb" else "gray")
            )
        )
    )


@dataclass(frozen=True, slots=True)
class Source:
    """Identity of a delivery branch, observer, world row, generation, geometry and signal plan."""

    branch_id: str
    world: int
    generation: int
    observer: str
    calibration_id: str
    plan_id: str
    images: tuple[str, ...]

    def matches(self, branch_id, observer, world, generation):
        """Test routing identity for a given branch, observer, world row and generation."""
        return (
            self.branch_id == branch_id
            and self.observer == observer
            and self.world == world
            and self.generation == generation
        )


class Calibration(dict):
    """A public dictionary bound to a source once, outside the capture loop."""

    def __init__(self, spec, branch_id, world=0, generation=0):
        super().__init__(spec)
        images = tuple(k for k, v in self["streams"].items() if v.get("kind") == "camera")
        require(
            all(valid_image(self["streams"][k]) for k in images),
            "calibration",
            "Use calibrated images with a valid projection and per-view intrinsics.",
            "CALIBRATION_MISMATCH",
        )
        self.source = Source(
            branch_id,
            world,
            generation,
            self["observer"],
            sha(canonical(self)),
            sha(canonical({k: v["provenance"]["plan_id"] for k, v in self["streams"].items()})),
            tuple(sorted(images)),
        )

    def verify(self, world: int) -> None:
        """Raise CALIBRATION_MISMATCH if the world or public calibration differs from the binding."""
        require(
            self.source.world == world and sha(canonical(self)) == self.source.calibration_id,
            "calibration",
            "Use unchanged calibration for the selected source world.",
            "CALIBRATION_MISMATCH",
        )


def physical(key, names, kind):
    return dict(
        sources=[key],
        sensors=list(names),
        stages=0,
        geometry="physical",
        display=kind == "camera",
        recompute="camera" if kind == "camera" else "unavailable",
        plan_id=sha(canonical([key, names, kind])),
    )


def describe_camera(row, views, renderer):
    row.update(views.calibration(render_plan=renderer.plan))
    row["provenance"]["plan_id"] = sha(
        canonical([row["provenance"]["plan_id"], renderer.reference])
    )
    if renderer.config["backend"] not in ("cpu", "wgpu"):
        row["provenance"]["recompute"] = "unsupported_backend"


def derive(inputs, item, descriptor, *, stateful=False, sampled=False):
    parents = [c["provenance"] for c in inputs]
    sources = list(dict.fromkeys(k for p in parents for k in p["sources"]))
    names = list(dict.fromkeys(k for p in parents for k in p["sensors"]))
    camera = item["kind"] == "camera"
    geometry = "none"
    if camera:
        inherited = any(
            all(c.get(k) == item.get(k) for k in OPTICS)
            and tuple(c.get("views", ())) == tuple(item["views"])
            for c in inputs
        )
        geometry = "inherited" if inherited else "transformed"
    reason = "stateless"
    if sampled or not camera:
        reason = "unavailable"
    elif len(sources) != 1:
        reason = "multiple_sources"
    elif stateful or any(p["recompute"] == "history_required" for p in parents):
        reason = "history_required"
    elif any(p["recompute"] not in ("camera", "stateless") for p in parents):
        reason = "unsupported_source"
    item["provenance"] = dict(
        sources=sources,
        sensors=names,
        display=camera,
        geometry=geometry,
        stages=1 + max(p["stages"] for p in parents),
        recompute=reason,
        plan_id=sha(canonical([[p["plan_id"] for p in parents], descriptor])),
    )
    if not item.get("views"):
        item["frames"] = list(dict.fromkeys(f for c in inputs for f in c.get("frames", ())))


def select_calibration(cal: dict, views: tuple) -> dict:
    result = deepcopy(cal)
    order = tuple(result["views"])
    indices = [order.index(v) for v in views]
    for field in ("frames", "intrinsics"):
        if field in result:
            result[field] = [result[field][i] for i in indices]
    result["views"] = tuple(views)
    if result.get("grouped"):
        result["shape"] = (len(views), *result["shape"][-3:])
    if result.get("calibration"):
        result["calibration"]["intrinsics"] = result["intrinsics"]
    return result
