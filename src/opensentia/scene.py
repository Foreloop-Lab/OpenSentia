"""Small file-based scene builder shared by Python and the CLI."""

import json
from dataclasses import asdict, is_dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Literal, Self

import yaml

from .batch import Batch
from .comparison import SceneDiff
from .compilation import preflight, preflight_batch
from .core.clock import CLOCK_HZ
from .errors import SentiaError, require
from .execution import Devices, Render, policy
from .geometry.collision import fit_hulls, static_surface
from .geometry.resources import ImportLimits
from .geometry.visuals import MeshAsset
from .preflight import checks
from .schema import FLIGHT
from .sensing.actions import actuator_spec
from .sensing.rig import Observer
from .sensing.session import Session
from .specs import number, numeric_tree
from .storage import put, read
from .version import SCHEMAS, check_version
from .worlds.layout import Body, World


def _map(value, key, allowed=None):
    require(
        isinstance(value, dict) and (allowed is None or value.keys() <= set(allowed)),
        key,
        f"Use a mapping with supported {key} fields.",
        "INVALID_SCENE",
        unknown=sorted(value.keys() - set(allowed)) if isinstance(value, dict) and allowed else [],
    )
    return value.copy()


def _asset(folder, entry):
    opts = _map(entry, "asset")
    rel = opts.pop("path", "")
    require(
        isinstance(rel, str)
        and all(k not in rel for k in (":", "\\", "\0"))
        and all(p not in ("", ".", "..") and not p.endswith((".", " ")) for p in rel.split("/")),
        "path",
        "Use a relative file inside the scene directory.",
        "ASSET_INVALID",
    )
    path = folder
    for part in rel.split("/"):
        path = path / part
        require(
            not path.is_symlink()
            and not getattr(path, "is_junction", lambda: False)()
            and path.resolve().is_relative_to(folder),
            "path",
            "Keep files inside the scene directory.",
            "ASSET_INVALID",
        )
    if "limits" in opts:
        opts["limits"] = ImportLimits(**_map(opts["limits"], "limits"))
    digest = opts.pop("sha256", None)
    asset = MeshAsset.load(path, **opts)
    require(
        digest is None or asset.digest == digest,
        "sha256",
        "Bind the original asset or update the definition.",
        "ASSET_MISMATCH",
    )
    return asset


def _scene(path, plugins):
    path = Path(path)
    spec = read(path)
    require(isinstance(spec, dict), "scene", "Supply a scene mapping.", "INVALID_SCENE")
    check_version(spec.get("schema"), SCHEMAS["scene"], "scene.schema")
    spec = _map(
        spec,
        "scene",
        ["schema", "world", "objects", "assets", "observer", "render", "actuators", "observers"],
    )
    params = _map(spec.get("world", {}), "world", World.__annotations__.keys() - {"objects"})
    scope = "world"
    try:
        world = World(**params)
        scope = "assets"
        assets = {
            name: _asset(path.parent.resolve(), item)
            for name, item in _map(spec.get("assets", {}), "assets").items()
        }
        for name, entry in _map(spec.get("objects", {}), "objects").items():
            scope = f"objects.{name}"
            options = _map(entry, "object")
            if "asset" not in options:
                world.add(name, Body(**options))
                continue
            key = options.pop("asset")
            require(key in assets, "asset", "Use a declared local asset.", "ASSET_MISSING")
            mesh = assets[key]
            collision = options.pop("collision", ())
            if isinstance(collision, dict):
                if set(collision) == {"hulls"}:
                    collision = fit_hulls(mesh, collision["hulls"])
                elif set(collision) == {"surface_m"}:
                    collision = static_surface(mesh, thickness_m=collision["surface_m"])
                else:
                    collision = (collision,)
            world.add_mesh(name, mesh, options.pop("position_m"), collision=collision, **options)

        def make_observer(value, name="observer"):
            nonlocal scope
            scope = name
            result = Observer.parse(_map(value, "observer"), plugins=plugins)
            scope = "scene"
            return result

        scope = "scene"
        return Scene(
            world,
            make_observer(spec["observer"]) if "observer" in spec else None,
            observers={
                k: make_observer(v, f"observers.{k}")
                for k, v in _map(spec["observers"], "observers").items()
            }
            if "observers" in spec
            else None,
            render=spec.get("render"),
            actuators=_map(spec.get("actuators", {}), "actuators"),
        )
    except SentiaError as exc:
        details = exc.details
        field = details["field"]
        if scope != "scene" and field != scope:
            details["field"] = f"{scope}.{field}"
            value = spec
            for part in details["field"].split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if type(value) in (int, float, str, bool):
                details["witness"].setdefault("actual", value)
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SentiaError(
            "INVALID_SCENE",
            scope,
            "Check property names, required fields and values.",
            detail=str(exc),
        ) from exc


def _asset_reference(asset, folder):
    path = getattr(asset, "_file", None)
    require(
        path is not None and path.is_relative_to(folder),
        "assets",
        "Save the recipe above its local assets.",
        "ASSET_INVALID",
    )
    data = asset.manifest
    return dict(
        path=path.relative_to(folder).as_posix(),
        source=data["source"],
        license_name=data["license"],
        scale=data["scale"],
        up=data["up"],
        origin=data["origin"],
        filter_override=data["filter_override"],
        limits=asdict(asset._import_limits),
        sha256=asset.digest,
    )


class Scene:
    """Editable experiment definition shared by preflight, single runs and GPU batches."""

    def __init__(
        self,
        world: World,
        observer: Observer | None = None,
        *,
        observers: dict[str, Observer] | None = None,
        render: Render | str | dict | None = None,
        actuators: dict | None = None,
    ) -> None:
        """Compose one world with a single rig or explicitly named observers."""
        require(isinstance(world, World), "world", "Supply a World.")
        require(
            observer is None or observers is None,
            "observer",
            "Supply a single observer or a named mapping.",
        )
        self.world = world
        self.observers = observers
        self.observer = (
            observer if observers is not None or observer is not None else Observer.stereo()
        )
        self.actuators = {} if actuators is None else actuators
        self.render = render

    @property
    def render(self) -> Render:
        """Edit the scene-wide visual profile independently of runtime device selection."""
        return self._render

    @render.setter
    def render(self, value: Render | str | dict | None) -> None:
        self._default_render = value is None
        self._render = Render() if value is None else Render.parse(value)

    def _visual(self):
        data = self.render.to_dict()
        return None if self._default_render and data == {"profile": "flat3d"} else data

    def _settings(self, device, devices, output, stream_seed, deterministic):
        if self.world.backend == "mujoco":
            require(
                find_spec("mujoco") is not None,
                "backend",
                "Install the physics extra or choose reference.",
                "BACKEND_MISSING",
            )
        return dict(
            observers=self.observers,
            render=self._visual(),
            actuators=self.actuators,
            stream_seed=stream_seed,
            output=output,
            deterministic=deterministic,
            **policy(device, devices),
        )

    @classmethod
    def example(cls, name: str = "flight") -> Self:
        """Load the installed flight example without a working checkout."""
        require(
            name == "flight",
            "name",
            "Choose flight. Use the same-now demo for a paired experiment.",
        )
        return cls.load(FLIGHT)

    @classmethod
    def load(cls, path: str | Path, *, plugins=()) -> Self:
        """Read a local recipe. Resolve only explicit trusted plugin implementations."""
        return _scene(path, plugins)

    def save(self, path: str | Path) -> Path:
        """Create a YAML or JSON recipe. Mesh files must stay inside its directory."""
        dest = Path(path)
        require(
            dest.suffix.lower() in (".yaml", ".yml", ".json"), "path", "Choose a YAML or JSON file."
        )
        data = self.world.to_dict()
        objects = data.pop("objects")
        del data["schema"], data["units"]
        assets = {}
        for key, mesh in self.world.visuals.items():
            assets[key] = _asset_reference(mesh, dest.parent.resolve())
            body = objects[key]
            del body["visual_id"], body["kind"], body["parameters"], body["rgb"]
            body["asset"] = key
            body["collision"] = body.pop("colliders")
            if body.get("inertia_from_mesh"):
                del body["center_of_mass_m"], body["inertia_kg_m2"]
        spec = dict(schema=SCHEMAS["scene"], world=data, objects=objects)
        if assets:
            spec["assets"] = assets
        if self.observers is not None:
            spec["observers"] = {k: v.to_dict() for k, v in self.observers.items()}
        else:
            spec["observer"] = self.observer.to_dict()
        if (render := self._visual()) is not None:
            if self.render.samples is not None:
                render["samples"] = render["sampling"].pop("spp")
                if not render["sampling"]:
                    del render["sampling"]
            if self.render.shadows is not None:
                render["shadows"] = self.render.shadows
            spec["render"] = render
        if self.actuators:
            spec["actuators"] = numeric_tree(self.actuators, "actuators")
        # Normalize tuples and repeated references without YAML anchors or key sorting.
        payload = json.dumps(
            spec,
            default=lambda x: asdict(x) if is_dataclass(x) else _unsupported(x),
            indent=2,
            allow_nan=False,
        )
        text = (
            payload + "\n"
            if dest.suffix.lower() == ".json"
            else yaml.safe_dump(json.loads(payload), sort_keys=False)
        )
        put(dest, text.encode("utf8"))
        return dest

    def _definition(self):
        def actuators(items):
            return {k: asdict(actuator_spec(v, k)) for k, v in items.items()}

        if self.observers is not None:
            rigs = {k: v.to_dict() for k, v in self.observers.items()}
            controls = {k: actuators(v) for k, v in self.actuators.items() if v}
        else:
            rigs = {"default": self.observer.to_dict()}
            controls = {"default": actuators(self.actuators)} if self.actuators else {}
        return dict(
            world=self.world.to_dict(),
            observers=rigs,
            actuators=controls,
            render=self.render.to_dict(),
        )

    def diff(self, other: Self) -> SceneDiff:
        """Compare host definitions, including mesh identities, without opening any device."""
        require(isinstance(other, Scene), "other", "Compare two scenes.")
        return SceneDiff(self._definition(), other._definition())

    def validate(
        self,
        *,
        target: Literal["session", "batch"] = "session",
        count: int = 1,
        rigs: list[Observer] | tuple[Observer, ...] | None = None,
        capacity: int | None = None,
        read_interval: str | None = None,
        device: str = "auto",
        devices: Devices | None = None,
        output: str = "auto",
        stream_seed: int = 0,
        deterministic: bool = True,
    ) -> dict:
        """Compile without starting the solver. Batch reports row zero and shared resources."""
        require(target in ("session", "batch"), "target", "Choose session or batch.")
        batch = target == "batch"
        count = number(count, "count", 1, 2**31 - 1, integer=True)
        capacity = number(
            capacity if capacity is not None else (64 if batch else 256),
            "capacity",
            1,
            100000 if batch else 10**8,
            integer=True,
        )
        if batch:
            require(
                self.observers is None,
                "observers",
                "Use one observer per world in Batch.",
                "UNSUPPORTED_BATCH",
            )
            require(
                device in ("auto", "gpu") and devices is None,
                "device",
                "Batch requires a single GPU policy.",
                "UNSUPPORTED_BATCH",
            )
            plans = {
                "default": preflight_batch(
                    Observer,
                    self.world,
                    self.observer if rigs is None else rigs,
                    count,
                    self._visual(),
                    output,
                    self.actuators,
                    stream_seed,
                    deterministic,
                    capacity,
                )
            }
        else:
            require(
                count == 1 and rigs is None,
                "count",
                "Choose target='batch' for multiple rows or rigs.",
            )
            plans = preflight(
                Observer,
                self.world,
                self.observer,
                **self._settings(device, devices, output, stream_seed, deterministic),
            )
        descriptions = {key: dict(digest=p.digest, **p.describe()) for key, p in plans.items()}
        return dict(
            schema=SCHEMAS["scene"],
            clock_hz=CLOCK_HZ,
            world=dict(
                backend=self.world.backend,
                physics_hz=self.world.physics_hz,
                frame_hz=self.world.frame_hz,
            ),
            target=target,
            count=count,
            plans=descriptions,
            checks=checks(
                self.world,
                descriptions,
                batch=batch,
                capacity=capacity,
                read_interval=read_interval,
            ),
        )

    def run(
        self,
        *,
        device: str = "auto",
        devices: Devices | None = None,
        output: str = "auto",
        stream_seed: int = 0,
        deterministic: bool = True,
        mode: str = "stream",
        capacity: int = 256,
        overflow: str = "pause",
        inspection_capacity: int = 0,
    ) -> Session:
        """Start an independent live session at tick zero. Close it with a context manager."""
        return Session(
            self,
            device=device,
            devices=devices,
            output=output,
            stream_seed=stream_seed,
            deterministic=deterministic,
            mode=mode,
            capacity=capacity,
            overflow=overflow,
            inspection_capacity=inspection_capacity,
        )

    def batch(
        self,
        count: int,
        *,
        rigs: list[Observer] | tuple[Observer, ...] | None = None,
        output: str = "device",
        stream_seed: int = 0,
        deterministic: bool = True,
        capacity: int = 64,
    ) -> Batch:
        """Create homogeneous GPU worlds, optionally assigning one rig per world."""
        return Batch(
            self,
            count,
            rigs=rigs,
            output=output,
            stream_seed=stream_seed,
            deterministic=deterministic,
            capacity=capacity,
        )


def _unsupported(value):
    raise SentiaError(
        "INVALID_SCENE", "scene", "Use serializable settings.", type=type(value).__name__
    )
