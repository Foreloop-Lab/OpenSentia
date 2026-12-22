"""Data-only world builder. All static and moving objects have stable local names."""

import random
import re
from dataclasses import asdict, dataclass, field
from functools import cached_property
from typing import Self, TypedDict, Unpack

from ..core.clock import frame_steps
from ..errors import require
from ..geometry.collision import Collider, compound, validate_mass
from ..geometry.parts import ZERO
from ..specs import fields, normalize_fields, number, vector
from ..storage import canonical, read, sha
from ..version import SCHEMAS, check_version
from .catalog import DESIGNS, PROFILE, REFERENCE
from .engine import Engine
from .props import generate_prop

ENVIRONMENTS = {
    "empty": "Unbounded flight with optional ground",
    "studio": "Neutral space and a distant backdrop",
    "checker-room": "Tiled floor and rear wall",
    "tabletop": "Raised working surface with edge clearance",
    "physics-bench": "Raised support, pivot and inclined track",
    "occlusion-lab": "Non-contact screen and sight lines",
    "shelf-room": "Open shelves and a recessed container",
    "playroom": "Floor, blocks, ramp and a container for repeated encounters",
}


class ShapeOptions(TypedDict, total=False):
    angles_rad: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    angular_rad_s: tuple[float, float, float]
    mobility: str
    density_kg_m3: float
    profile: str
    friction: tuple[float, float, float]
    contact: bool
    visible: bool
    joint_position: float
    joint_speed: float
    seed: int
    roughness: float
    mass_kg: float
    center_of_mass_m: tuple
    inertia_kg_m2: tuple


@dataclass(frozen=True)
class Body:
    """Body pose and initial motion in SI units. Local angular velocity uses rad/s."""

    kind: str
    position_m: tuple
    parameters: dict = field(default_factory=dict)
    angles_rad: tuple = ZERO
    velocity_m_s: tuple = ZERO
    angular_rad_s: tuple = ZERO
    mobility: str = ""
    density_kg_m3: float = 600.0
    rgb: tuple = (101, 148, 175)
    profile: str = "hard"
    friction: tuple = (0.7, 0.005, 0.0001)
    contact: bool = True
    visible: bool = True
    joint_position: float = 0.0
    joint_speed: float = 0.0
    seed: int = 0
    roughness: float | None = None
    colliders: tuple = ()
    visual_id: str | None = None
    mass_kg: float | None = None
    center_of_mass_m: tuple | None = None
    inertia_kg_m2: tuple | None = None
    inertia_from_mesh: bool = False

    @property
    def has_inertial_override(self):
        """Whether any of mass, center of mass or inertia was supplied explicitly."""
        return any(x is not None for x in (self.mass_kg, self.center_of_mass_m, self.inertia_kg_m2))

    def __post_init__(self):
        normalize_fields(self)
        require(
            isinstance(self.kind, str) and (self.kind in DESIGNS or self.kind == "compound"),
            "kind",
            "Choose a registered prop.",
            "UNSUPPORTED_PROP",
        )
        if self.roughness is not None:
            require(
                self.kind == "sphere",
                "roughness",
                "Use the optical finish on spheres only.",
                "UNSUPPORTED_MATERIAL",
            )
            number(self.roughness, "roughness", 0, 1)
        design = DESIGNS.get(self.kind)
        require(
            self.visual_id is None
            or isinstance(self.visual_id, str)
            and re.fullmatch("[a-f0-9]{64}", self.visual_id),
            "visual_id",
            "Use a normalized asset digest.",
        )
        if design is None:
            require(
                not self.parameters
                and isinstance(self.colliders, (list, tuple))
                and len(self.colliders) <= 2048,
                "colliders",
                "Provide a sequence of collision parts.",
            )
            parts = tuple(x if isinstance(x, Collider) else Collider(**x) for x in self.colliders)
            object.__setattr__(self, "colliders", parts)
        else:
            require(
                not self.colliders,
                "colliders",
                "Use a compound body to declare collision geometry.",
            )
            object.__setattr__(self, "parameters", design.resolve(self.parameters))
        for key in ("position_m", "angles_rad", "velocity_m_s", "angular_rad_s"):
            object.__setattr__(self, key, vector(getattr(self, key), key))
        object.__setattr__(self, "friction", vector(self.friction, "friction", 3, 0, 10))
        object.__setattr__(self, "rgb", vector(self.rgb, "rgb", 3, 0, 255, True))
        if self.mobility == "":
            object.__setattr__(self, "mobility", design.mobility if design else "fixed")
        require(
            type(self.contact) is bool and type(self.visible) is bool,
            "contact",
            "Set contact and visible independently with booleans.",
        )
        require(
            isinstance(self.profile, str) and self.profile in PROFILE,
            "profile",
            "Choose a registered contact profile.",
        )
        require(
            self.mobility in ("joint", "free", "fixed")
            and (self.mobility == "joint") == (design is not None and design.mobility == "joint"),
            "mobility",
            "Use joint motion for mechanisms, fixed or free otherwise.",
            "UNSUPPORTED_MOBILITY",
        )
        require(
            self.mobility == "free" or not any(self.velocity_m_s + self.angular_rad_s),
            "velocity_m_s",
            "Only free bodies take initial spatial velocities.",
        )
        if design is None:
            require(
                self.colliders
                or (self.visual_id and self.mobility == "fixed" and not self.contact),
                "colliders",
                "Declare collision geometry explicitly or choose a fixed non-contact visual.",
            )
            require(
                self.mobility == "fixed" or all(c.kind != "prism" for c in self.colliders),
                "colliders",
                "Use a fixed body for a static surface.",
            )
        validate_mass(self)
        require(
            type(self.inertia_from_mesh) is bool
            and (
                not self.inertia_from_mesh
                or (
                    self.visual_id
                    and self.inertia_kg_m2 is not None
                    and self.center_of_mass_m is not None
                )
            ),
            "inertia_from_mesh",
            "Derive mesh inertia through add_mesh.",
        )
        number(self.joint_position, "joint_position", -1000, 1000)
        number(self.joint_speed, "joint_speed", -1000, 1000)
        if self.mobility != "joint":
            require(
                self.joint_position == 0 and self.joint_speed == 0,
                "joint_position",
                "Only mechanisms accept joint coordinates.",
            )
        for joint in self.asset.joints:
            if joint.limits is not None:
                number(self.joint_position, "joint_position", *joint.limits)

    @cached_property
    def asset(self):
        if self.kind == "compound":
            return compound(self)
        return generate_prop(
            self.kind, self.parameters, density=self.density_kg_m3, rgb=self.rgb, seed=self.seed
        )


@dataclass
class World:
    """Editable right-handed world. X right, Y forward, Z up. Defaults to 1200 Hz physics and 60 Hz world frames."""

    preset: str = "empty"
    backend: str = "reference"
    gravity: tuple = (0.0, 0.0, -9.81)
    floor_z_m: float | None = 0.0
    physics_hz: int = 1200
    frame_hz: int = 60
    seed: int = 0
    objects: dict[str, Body] = field(default_factory=dict)
    background_rgb: tuple = (24, 35, 47)
    light_gain: float = 1.0
    grid_m: float = 0.25
    grid_offset_m: tuple = ZERO

    def __post_init__(self):
        normalize_fields(self)
        require(self.preset in ENVIRONMENTS, "preset", "Choose a registered environment.")
        require(
            self.backend in ("reference", "mujoco"),
            "backend",
            "Choose reference or mujoco.",
            "UNSUPPORTED_BACKEND",
        )
        number(self.light_gain, "light_gain", 0, 20)
        number(self.grid_m, "grid_m", 0.001, 100)
        self.grid_offset_m = vector(self.grid_offset_m, "grid_offset_m")
        self.gravity = vector(self.gravity, "gravity")
        self.background_rgb = vector(self.background_rgb, "background_rgb", 3, 0, 255, True)
        if self.floor_z_m is not None:
            number(self.floor_z_m, "floor_z_m", -1000, 1000)
        number(self.physics_hz, "physics_hz", 1, 100000, integer=True)
        number(self.frame_hz, "frame_hz", 1, 100000, integer=True)
        number(self.seed, "seed", 0, 2**63 - 1, integer=True)
        frame_steps(self.physics_hz, self.frame_hz)
        require(isinstance(self.objects, dict), "objects", "Supply an object map.")
        self._visuals = {}
        items = self.objects
        self.objects = {}
        for name, obj in items.items():
            if isinstance(obj, dict):
                require(
                    obj.keys() <= Body.__annotations__.keys()
                    and {"kind", "position_m"} <= obj.keys(),
                    "body",
                    "Supply kind, position_m and valid body properties.",
                )
                obj = Body(**obj)
            require(isinstance(obj, Body), "objects", "Add registered bodies.")
            self._insert(name, obj)

    def _insert(self, name, obj):
        require(
            isinstance(name, str)
            and re.fullmatch("[a-z][a-z0-9_-]{0,62}", name)
            and name not in self.objects
            and name not in ("floor", "world", "sky"),
            "objects",
            "Use a unique lowercase name except floor, world and sky.",
            "INVALID_OBJECT_NAME",
        )
        if self.backend == "reference":
            require(
                (
                    (
                        obj.kind in REFERENCE
                        and (obj.mobility == "fixed" or obj.kind == "sphere")
                        and not any(obj.angles_rad + obj.angular_rad_s)
                    )
                    or (
                        obj.kind == "compound"
                        and not obj.colliders
                        and obj.mobility == "fixed"
                        and not obj.contact
                    )
                )
                and obj.inertia_kg_m2 is None
                and obj.center_of_mass_m is None,
                name,
                "Use an axis-aligned fixed prop or free sphere, or select mujoco.",
                "UNSUPPORTED_PROP",
            )
        self.objects[name] = obj

    def add(self, name: str, body: Body) -> Self:
        """Insert a fully specified Body. Use add_mesh for a visual resource."""
        require(
            isinstance(body, Body) and not body.visual_id,
            "body",
            "Supply a Body or bind an asset with add_mesh.",
        )
        self._insert(name, body)
        return self

    def _shape(self, name, kind, position, color, parameters, options):
        if isinstance(color, str):
            require(
                re.fullmatch(r"#[0-9a-fA-F]{6}", color),
                "color",
                "Use #RRGGBB or an RGB byte tuple.",
            )
            color = tuple(bytes.fromhex(color[1:]))
        require(
            not {"parameters", "rgb"} & options.keys(),
            "body",
            "Supply dimensions and color explicitly.",
        )
        options.setdefault("seed", random.Random(f"{self.seed}/{name}/shape").randrange(2**63))
        return self.add(name, Body(kind, position, parameters=parameters, rgb=color, **options))

    def add_sphere(
        self,
        name: str,
        *,
        position: tuple[float, float, float],
        radius: float = 0.04,
        color: str | tuple[int, int, int] = (101, 148, 175),
        **options: Unpack[ShapeOptions],
    ) -> Self:
        """Place a sphere by centre and radius in metres, with byte or hexadecimal RGB."""
        return self._shape(name, "sphere", position, color, dict(radius_m=radius), options)

    def add_box(
        self,
        name: str,
        *,
        position: tuple[float, float, float],
        size: tuple[float, float, float] = (0.12, 0.12, 0.12),
        color: str | tuple[int, int, int] = (101, 148, 175),
        **options: Unpack[ShapeOptions],
    ) -> Self:
        """Place a box by centre and full X, Y, Z lengths in metres."""
        width, depth, height = vector(size, "size")
        options.setdefault("mobility", "fixed")
        return self._shape(
            name,
            "box",
            position,
            color,
            dict(width_m=width, depth_m=depth, height_m=height),
            options,
        )

    def add_capsule(
        self,
        name: str,
        *,
        position: tuple[float, float, float],
        radius: float = 0.03,
        shaft: float = 0.10,
        color: str | tuple[int, int, int] = (101, 148, 175),
        **options: Unpack[ShapeOptions],
    ) -> Self:
        """Place a MuJoCo capsule. Shaft length excludes both hemispheres."""
        return self._shape(
            name, "capsule", position, color, dict(radius_m=radius, shaft_m=shaft), options
        )

    @property
    def visuals(self) -> dict:
        """Copy the mapping of body names to immutable mesh assets."""
        return dict(self._visuals)

    def add_mesh(
        self,
        name: str,
        asset,
        position: tuple[float, float, float],
        *,
        collision=(),
        inertia_from_mesh: bool = False,
        **options: Unpack[ShapeOptions],
    ) -> Self:
        """Place a mesh once at the body origin, independent of its collision parts."""
        from ..geometry.visuals import MeshAsset

        require(isinstance(asset, MeshAsset), "asset", "Load a MeshAsset first.")
        require(type(inertia_from_mesh) is bool, "inertia_from_mesh", "Select a boolean.")
        if inertia_from_mesh:
            require(
                not {"center_of_mass_m", "inertia_kg_m2"}.intersection(options),
                "inertia",
                "Choose derived or explicit moments.",
            )
            values = asset.mass_properties(
                mass_kg=options.get("mass_kg"), density_kg_m3=options.get("density_kg_m3", 600.0)
            )
            options.update(
                {
                    k: values[k]
                    for k in ("mass_kg", "inertia_kg_m2", "center_of_mass_m", "density_kg_m3")
                }
            )
        if isinstance(collision, Collider):
            collision = (collision,)
        self._insert(
            name,
            Body(
                "compound",
                position,
                colliders=collision,
                visual_id=asset.digest,
                inertia_from_mesh=inertia_from_mesh,
                **options,
            ),
        )
        self._visuals[name] = asset
        return self

    def change(self, name, **fields) -> Self:
        """Return a modified world with a new definition, retaining visual resources."""
        require(name in self.objects, name, "Edit an existing object.", "UNKNOWN_OBJECT")
        data = self.to_dict()
        if {"visual_id", "mass_kg", "center_of_mass_m", "inertia_kg_m2"} & fields.keys():
            data["objects"][name].pop("inertia_from_mesh", None)
        data["objects"][name].update(fields)
        return self.parse(data, assets=self._visuals.values())

    @classmethod
    def load(cls, path, *, assets=()) -> Self:
        """Load a versioned world definition with matching external mesh assets."""
        return cls.parse(read(path), assets=assets)

    @classmethod
    def parse(cls, data, *, assets=()) -> Self:
        """Validate a world mapping and bind referenced assets by identity."""
        require(isinstance(data, dict), "world", "Supply a world mapping.")
        check_version(data.get("schema"), SCHEMAS["world"], "world.schema")
        fields(data, ["schema", "units", *cls.__annotations__], "world")
        require(data["units"] == "SI", "units", "Use SI units for the world.")
        world = cls(**{k: data[k] for k in cls.__annotations__})
        library = {a.digest: a for a in assets}
        for name, body in world.objects.items():
            if body.visual_id:
                require(
                    body.visual_id in library,
                    "assets",
                    "Supply matching MeshAsset objects by digest.",
                    "ASSET_MISSING",
                )
                asset = library[body.visual_id]
                require(
                    not asset.animated or (not body.contact and body.mobility == "fixed"),
                    "animation",
                    "Animated nodes are visual only. Use a fixed non-contact body.",
                    "UNSUPPORTED_MOTION",
                )
                world._visuals[name] = asset
        return world

    def to_dict(self) -> dict:
        """Serialize world definitions and mesh IDs without mutable simulation state."""
        data = dict(schema=SCHEMAS["world"], units="SI", **asdict(self))
        for body in data["objects"].values():
            if not body["inertia_from_mesh"]:
                del body["inertia_from_mesh"]
        return data

    @property
    def digest(self) -> str:
        """Identify the canonical world definition including visual asset IDs."""
        return sha(canonical(self.to_dict()))

    def build(self) -> Engine:
        """Compile an independent copy. Mutating a builder cannot alter a running engine."""
        world = World.parse(self.to_dict(), assets=self._visuals.values())
        if world.backend == "reference":
            from .analytic import ReferenceEngine

            return ReferenceEngine(world)
        from .contact import ContactEngine

        return ContactEngine(world)


def environment(name, *, backend=None, seed=0) -> World:
    """Create an editable named environment with a deterministic layout seed."""
    require(name in ENVIRONMENTS, "world", "Select an editable environment.")
    rich = name in ("physics-bench", "shelf-room", "playroom")
    d = World(
        preset=name,
        seed=seed,
        backend=backend or ("mujoco" if rich else "reference"),
        floor_z_m=None if name in ("empty", "studio", "occlusion-lab") else 0.0,
    )
    if name == "empty":
        d.background_rgb = (5, 10, 14)
    if name in ("studio", "checker-room"):
        d.add(
            "backdrop",
            Body(
                "solid-panel",
                (0, 4, -0.2),
                parameters={"width_m": 3.8, "height_m": 3.0},
                rgb=(82, 96, 111),
                contact=False,
            ),
        )
    if name == "occlusion-lab":
        d.add(
            "screen",
            Body(
                "solid-panel",
                (0, 1.1, 0.7),
                contact=False,
                parameters={"width_m": 0.32, "height_m": 0.86},
            ),
        )
    if name in ("tabletop", "physics-bench"):
        d.add("worktop", Body("table", (0, 1.5, 0), rgb=(151, 106, 74)))
    if name == "physics-bench":
        d.add("lever", Body("seesaw", (0.17, 1.44, 0.721), rgb=(94, 157, 165)))
        d.add(
            "track",
            Body("chute", (-0.52, 1.65, 1.02), parameters={"length_m": 0.46}, rgb=(185, 151, 91)),
        )
    if name == "shelf-room":
        d.add("shelves", Body("shelf", (0, 1.8, 0), rgb=(156, 111, 84)))
        d.add("jar", Body("cup", (0.21, 1.78, 0.031), rgb=(69, 162, 182)))
    if name == "playroom":
        d.add("ramp", Body("ramp", (-0.45, 1.7, 0), rgb=(160, 119, 80)))
        d.add("pot", Body("bowl", (0.39, 1.61, 0.001), rgb=(82, 164, 150)))
        d.add("brick", Body("box", (-0.31, 1.15, 0.061), rgb=(233, 183, 71)))
        d.add("ball", Body("sphere", (0.16, 1.1, 0.041), rgb=(232, 87, 54)))
    return d
