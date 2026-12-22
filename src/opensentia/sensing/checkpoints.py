"""Retained pre-exposure state for trusted diagnostics, separate from sensory ports."""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from weakref import ref

import numpy as np

from ..errors import require
from ..execution import build
from .preview import RGBFrame
from .vision import Camera


@dataclass(frozen=True)
class _Checkpoint:
    tick: int
    integration: object
    light_gain: float
    tables: np.ndarray
    optics: dict | None
    arrays: dict
    noise_state: dict | None


class CameraHandle:
    """Non-owning query handle. Only the scheduler can take a delivery sample."""

    def __init__(self, track):
        self._ref = ref(track)

    def _resolve(self):
        track = self._ref()
        require(
            track is not None,
            "camera",
            "Select a camera in a running session.",
            "ENVIRONMENT_CLOSED",
        )
        track.receiver.owner.guard()
        return track

    @property
    def key(self):
        """Name of the physical source camera stream."""
        return self._resolve().key

    @property
    def tick(self):
        """Current host simulation tick."""
        return self._resolve().tick

    @property
    def branch_id(self):
        """Source observer branch identifier."""
        return self._resolve().branch_id

    @property
    def calibration(self):
        """Current camera calibration for this query handle."""
        return self._resolve().calibration

    @property
    def frame_resources(self):
        """Return current renderer resource estimates without capturing an image."""
        return deepcopy(self._resolve().renderer.frame_resources)

    def project(self, point, eye_index=0):
        """Project a world point through the current nominal pinhole."""
        return self._resolve().views.camera().project(point, eye_index)


def resolve_handle(owner):
    return owner._resolve() if isinstance(owner, CameraHandle) else owner


def remember(session):
    # Capture the prefix *before* exposure. No delivery queue, actions or RGB recording.
    arrays = {}
    optics = session.renderer.optics
    rng = session.receiver.random.get(session.key)
    return _Checkpoint(
        session.tick,
        session.engine.integration_state(),
        session.engine.light_gain,
        session.views.camera().tables.copy(),
        optics.state(arrays) if optics else None,
        arrays,
        rng.bit_generator.state if rng else None,
    )


def track_for(owner, tick):
    owner = resolve_handle(owner)
    if not isinstance(tick, RGBFrame):
        return resolve_handle(owner.camera()) if callable(getattr(owner, "camera", None)) else owner
    receiver = (
        owner._receiver(tick.observer)
        if callable(getattr(owner, "camera", None))
        else owner.receiver
    )
    receiver.owner.guard()
    require(
        tick.binding == receiver.calibration.source
        and tick.stream in receiver.calibration["streams"],
        "frame",
        "Use the selected observer and original exposure.",
        "EXPOSURE_MISMATCH",
    )
    provenance = receiver.calibration["streams"][tick.stream]["provenance"]
    sources = provenance["sources"]
    require(
        len(sources) == 1 and sources[0] in receiver.cameras,
        "stream",
        "Select an image with one physical camera source.",
        "RECOMPUTE_UNAVAILABLE",
    )
    track = receiver.cameras[sources[0]]
    require(
        owner is receiver.owner or owner is track,
        "frame",
        "Select the original camera.",
        "EXPOSURE_MISMATCH",
    )
    return track


def checkpoint(session, tick):
    if isinstance(tick, RGBFrame):
        require(
            tick.key[:3] == (session.branch_id, 0, 0)
            and tick.observer == session.receiver.name
            and session.key in session.calibration["streams"][tick.stream]["provenance"]["sources"]
            and set(tick.eyes) <= set(session.views.names),
            "frame",
            "Use a frame from this observer, camera and branch.",
            "EXPOSURE_MISMATCH",
        )
        tick = tick.timing[1]
    require(
        type(tick) in (int, np.int64) and tick >= 0, "exposure_tick", "Use an exposure end tick."
    )
    saved = next((x for x in reversed(session._inspection) if x.tick == tick), None)
    require(
        saved is not None,
        "exposure_tick",
        "Enable inspection_capacity and select a retained exposure end.",
        "EXPOSURE_UNAVAILABLE",
        tick=int(tick),
    )
    return saved


def at_exposure(session, tick, *, diagnostic=False):
    session = track_for(session, tick)
    saved = checkpoint(session, tick)
    engine = build(session.engine.world, session.execution)
    engine.restore_integration(saved.integration)
    engine.tick = saved.tick // session.step_ticks
    engine.light_gain = saved.light_gain
    views, tables = session.views, saved.tables
    if diagnostic and isinstance(tick, RGBFrame) and tick.eyes != views.names:
        indices = [views.names.index(k) for k in tick.eyes]
        tables = saved.tables[indices]
        views = views.selected(indices)
    return SimpleNamespace(
        engine=engine,
        key=session.key,
        views=views,
        saved_camera=Camera(*views.size_px, tables),
        execution=session.execution,
        tick=saved.tick,
        clock_hz=session.clock_hz,
    ), saved
