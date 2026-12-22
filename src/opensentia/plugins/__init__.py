"""Stable, opt-in perception extensions for trusted local research code."""

from ..sensing.arrays import ReceptorArray
from .api import (
    API_VERSION,
    FLOW_VERSION,
    WGSL,
    Context,
    Encoder,
    Layout,
    Preset,
    Processor,
    Sampling,
    Transducer,
    processor,
)
from .discovery import discover, info, load
from .flow import Pipeline

__all__ = [
    "API_VERSION",
    "FLOW_VERSION",
    "WGSL",
    "Context",
    "Encoder",
    "Layout",
    "Pipeline",
    "Preset",
    "Processor",
    "ReceptorArray",
    "Sampling",
    "Transducer",
    "discover",
    "info",
    "load",
    "processor",
]
