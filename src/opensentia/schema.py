"""Introspect scene inputs without importing extensions or opening a device."""

from copy import deepcopy
from dataclasses import MISSING, asdict, fields
from pathlib import Path

from .core.clock import CLOCK_HZ
from .geometry.resources import ImportLimits
from .rendering.config import DEFAULTS, PROFILES
from .sensing.actions import Actuator
from .sensing.modalities import ArraySensor, CameraSensor, Microphone, Sensor, Touch, Vibration
from .sensing.rig import Drive, Frame, Joint
from .storage import read
from .version import SCHEMAS
from .worlds.catalog import DESIGNS, REFERENCE
from .worlds.layout import Body, World

FLIGHT = Path(__file__).with_name("demos") / "flight.yaml"
_UNITS = (
    "ticks",
    "hz",
    "px",
    "deg",
    "m_s2",
    "m_s",
    "rad_s",
    "kg_m3",
    "kg_m2",
    "m2",
    "pa",
    "rad",
    "kg",
    "m",
    "s",
)


def _fields(cls, exclude=()):
    result = {}
    for f in fields(cls):
        if f.name in exclude:
            continue
        value = f.default
        if f.default_factory is not MISSING:
            value = f.default_factory()
            if hasattr(value, "__dataclass_fields__"):
                value = asdict(value)
        info = {"type": str(f.type).replace("<class '", "").replace("'>", "")}
        if value is MISSING:
            info["required"] = True
        else:
            info["default"] = value
        for suffix in _UNITS:
            if f.name == suffix or f.name.endswith("_" + suffix):
                info["unit"] = suffix
                break
        if f.name in ("gravity", "resolution", "frequency", "delay", "duration"):
            info["unit"] = {
                "gravity": "m_s2",
                "resolution": "px",
                "frequency": "hz",
                "delay": "duration",
                "duration": "duration",
            }[f.name]
        result[f.name] = info
    return result


def scene_schema() -> dict:
    """Describe recipe vocabulary. Use Scene.validate for dependent constraints."""
    sensors = dict(
        camera=CameraSensor,
        receptors=ArraySensor,
        sound=Microphone,
        touch=Touch,
        vibration=Vibration,
        imu=Sensor,
        joint=Sensor,
        echo=Sensor,
    )
    return dict(
        schema=SCHEMAS["scene"],
        clock_hz=CLOCK_HZ,
        coordinates="Right-handed metres. X right, Y forward, Z up. Pixel centres at half-integers.",
        fields={
            "schema": "required exact string",
            "world": "world options",
            "objects": "name -> body or asset binding",
            "assets": "name -> local mesh options",
            "observer": "preset or explicit graph (default stereo)",
            "observers": "name -> observer, exclusive with observer",
            "render": "profile or options",
            "actuators": "name -> actuator, nested by observer for named rigs",
        },
        world=_fields(World, {"objects"}),
        backends=["reference", "mujoco"],
        body=_fields(Body, {"visual_id"}),
        shapes={k: asdict(v) for k, v in DESIGNS.items()},
        reference_shapes=sorted(REFERENCE),
        asset=dict(
            path="relative .gltf, .glb or .obj",
            origin=["center", "base", "source"],
            up=["Y", "Z"],
            limits=_fields(ImportLimits),
            binding="Replace kind with asset name in asset. Supply collision proxies separately.",
        ),
        observer=dict(
            presets=["mono", "stereo", "head_eyes", "compound"],
            default_position_m=[0, 0, 1.1],
            baseline=0.064,
            seed=0,
            graph=["frames", "sensors", "order", "flow"],
            frame=_fields(Frame),
            joint=_fields(Joint),
            drive=_fields(Drive),
            sensors={key: _fields(cls) for key, cls in sensors.items()},
        ),
        actuator=_fields(Actuator),
        render=dict(
            profiles=list(PROFILES),
            defaults=deepcopy(DEFAULTS),
            controls={
                "samples": "positive integer samples per pixel",
                "shadows": "boolean or supported mode",
            },
        ),
        constraints=[
            "Use a positive rate dividing 48000. Align physics and world frame periods.",
            "Use ms, s or ticks for delay and integer ticks for phase and processing. Keep phase below one period.",
            "Body actuator duration and delay must be exact physics steps. Drive delays use exact ticks.",
            "Camera resolution is [width,height], 32 to 4096 per axis subject to device limits.",
            "Use focal_px or field angles (1 to 175 degrees). Choose rgb or mono.",
            "Declare kind and frame per graph sensor. Presets set these implicitly.",
            "Use validate to check resources, actuators, device support and timing together.",
        ],
        example=read(FLIGHT),
    )
