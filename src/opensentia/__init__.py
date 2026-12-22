"""OpenSentia simulates physical worlds with causal, clocked sensors.

The installed Markdown reference starts at docs/INDEX.md next to this module.
The command opensentia docs --path prints its local directory.
"""

from .batch import Batch
from .comparison import SceneDiff, compare_signals
from .connectors import Connector, connect
from .core.clock import ticks
from .devices import DeviceArray
from .errors import SentiaError
from .execution import Devices, Render
from .geometry.collision import Collider, fit_hulls, static_surface
from .geometry.resources import ImportLimits
from .geometry.visuals import MeshAsset
from .inspection import inspect_observer, inspect_receptors, inspect_views, inspect_visibility
from .observations import compare_rgb, inspect_cues, inspect_exposure, inspect_frame
from .recording import ReadReceipt, Recording
from .rendering.canvas import Canvas, Layer
from .scene import Scene
from .schema import scene_schema
from .sensing.actions import Actuator
from .sensing.arrays import ReceptorArray
from .sensing.modalities import Sensor
from .sensing.preview import RGBFrame, RGBMailbox, rgb_frame
from .sensing.rig import Drive, Frame, Joint, Observer
from .sensing.session import Port, Session
from .sensing.streams import Cursor, Observation, Sample, Stream
from .sensing.trajectory import Trajectory
from .version import __version__ as __version__
from .worlds.layout import Body, World, environment

__all__ = [
    "Actuator",
    "Batch",
    "Body",
    "Canvas",
    "Collider",
    "Connector",
    "Cursor",
    "DeviceArray",
    "Devices",
    "Drive",
    "Frame",
    "ImportLimits",
    "Joint",
    "Layer",
    "MeshAsset",
    "Observation",
    "Observer",
    "Port",
    "RGBFrame",
    "RGBMailbox",
    "ReadReceipt",
    "ReceptorArray",
    "Recording",
    "Render",
    "Sample",
    "Scene",
    "SceneDiff",
    "Sensor",
    "SentiaError",
    "Session",
    "Stream",
    "Trajectory",
    "World",
    "compare_rgb",
    "compare_signals",
    "connect",
    "environment",
    "fit_hulls",
    "inspect_cues",
    "inspect_exposure",
    "inspect_frame",
    "inspect_observer",
    "inspect_receptors",
    "inspect_views",
    "inspect_visibility",
    "rgb_frame",
    "scene_schema",
    "static_surface",
    "ticks",
]
