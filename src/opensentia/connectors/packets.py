"""Scoped, lazy access to one delivered sample or one explicit diagnostic view."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..core.identity import FrameKey
from ..core.signals import select_calibration
from ..core.state import readonly
from ..devices import DeviceArray
from ..errors import require
from ..sensing.preview import RGBFrame, rgb_frame
from ..sensing.streams import Stream, batch_row


@dataclass(frozen=True, slots=True)
class Poses:
    """Camera-to-reference extrinsics at one retained exposure end."""

    key: FrameKey
    space: str
    positions_m: tuple
    orientations: tuple


def exposure_poses(track, frame, *, space="first_view"):
    """Read camera tables directly, without restoring or advancing the world."""
    from ..sensing.checkpoints import checkpoint, track_for
    from ..sensing.vision import Camera

    require(
        isinstance(frame, RGBFrame) and space in ("first_view", "world"),
        "poses",
        "Choose a delivered frame and first_view or world coordinates.",
    )
    track = track_for(track, frame)
    saved = checkpoint(track, frame)
    camera = Camera(*track.views.size_px, saved.tables)
    poses = [camera.pose(track.views.names.index(k)) for k in frame.eyes]
    origin = poses[0].position if space == "first_view" else np.zeros(3)
    rotate = poses[0].orientation.T if space == "first_view" else np.eye(3)
    return Poses(
        frame.key,
        space,
        tuple(tuple((rotate @ (p.position - origin)).tolist()) for p in poses),
        tuple(tuple(map(tuple, (rotate @ p.orientation).tolist())) for p in poses),
    )


@dataclass(frozen=True, slots=True)
class Packet:
    """A single sampled row. Reading pixels is deferred to the connector worker."""

    key: FrameKey
    timing: tuple
    read_tick: int | None
    release_tick: int | None
    poses: Poses | None
    _values: np.ndarray | DeviceArray = field(repr=False, compare=False)
    _index: int = field(repr=False)
    _selection: tuple = field(repr=False)
    _camera: bool = field(repr=False)
    checked_at_tick: int | None = None
    calibration: dict | None = None

    @property
    def observer(self):
        """Observer name bound to this row."""
        return self.key.observer

    @property
    def stream(self):
        """Exported signal name."""
        return self.key.stream

    @property
    def branch_id(self):
        """Delivery branch identifier."""
        return self.key.branch_id

    @property
    def world(self):
        """World row in the source run."""
        return self.key.world

    @property
    def generation(self):
        """World generation for this delivery."""
        return self.key.generation

    @property
    def views(self):
        """Selected camera view names in transmitted order."""
        return self.key.views

    @property
    def source(self):
        """Image provenance such as delivered, rerender or host_view."""
        return self.key.source

    @property
    def shape(self):
        """Selected sample shape with the view axis first for camera images."""
        if self._camera:
            return (len(self.views), *self._values.shape[-3:])
        return tuple(self._values.shape[1:])

    @property
    def dtype(self):
        """Component data type on the source device."""
        return self._values.dtype

    @property
    def retained_bytes(self):
        """Bytes retained by the backing allocation, including unselected rows."""
        return self._values.nbytes

    @property
    def device(self):
        """Storage location of the backing array, cpu or gpu."""
        return "gpu" if isinstance(self._values, DeviceArray) else "cpu"

    def numpy(self):
        """Return a read-only host row in selected view order. A device row requires readback."""
        a = self._values
        row = a.read_row(self._index) if isinstance(a, DeviceArray) else a[self._index]
        if self._camera and self._selection != tuple(range(len(row))):
            row = row[list(self._selection)]
        return readonly(row)

    def __dlpack_device__(self):
        """Return the backing CUDA device kind and ordinal. Unshared storage raises BufferError."""
        if not isinstance(self._values, DeviceArray) or not self._values.shared:
            raise BufferError("Request shared device output or use packet.numpy().")
        return self._values.__dlpack_device__()

    def __dlpack__(self, stream=None, *, copy=None, dl_device=None, max_version=None):
        """Export only one contiguous authorized row, retaining the entire source lease."""
        if not isinstance(self._values, DeviceArray) or not self._values.shared:
            raise BufferError("Request shared device output or use packet.numpy().")
        return self._values.export_row(
            self._index,
            views=self._selection if self._camera else None,
            copy=copy,
            dl_device=dl_device,
        )


def delivered(route, data, index, poses):
    camera = route.spec["kind"] == "camera"
    if isinstance(data, Mapping):
        batch_index, binding = batch_row(data, route.world)
        require(
            data["stream"] == route.stream and index == -1,
            "stream",
            "Select a delivered block containing the requested world and stream.",
        )
    elif isinstance(data, Stream):
        binding = data.binding
        require(
            route.world == 0
            and data.stream == route.stream
            and type(index) is int
            and -len(data.values) <= index < len(data.values),
            "stream",
            "Select a valid row from the bound stream.",
        )
    else:
        require(
            camera and isinstance(data, RGBFrame) and index == -1,
            "sample",
            "Publish an already read Stream, batch block or RGBFrame.",
        )
        binding = data.binding
    require(
        binding == route.binding,
        "binding",
        "Reconnect with calibration from this branch, world and generation.",
        "CALIBRATION_MISMATCH",
    )
    if camera:
        f = (
            data
            if isinstance(data, RGBFrame)
            else rgb_frame(
                data, index=index, world=route.world if isinstance(data, Mapping) else None
            )
        )
        require(
            f.observer == route.observer
            and f.stream == route.stream
            and f.world == route.world
            and set(route.views) <= set(f.eyes) <= set(route.spec["views"])
            and len(set(f.eyes)) == len(f.eyes)
            and tuple(f._values.shape[-3:]) == tuple(route.spec["shape"][-3:]),
            "camera",
            "Match the observer, channel, frame dimensions and selected views.",
        )
        key = f.key._replace(views=route.views)
        row = Packet(
            key,
            f.timing,
            f.read_tick,
            f.release_tick,
            poses,
            f._values,
            f._index,
            tuple(f.eyes.index(k) for k in route.views),
            True,
        )
    else:
        require(poses is None, "poses", "Attach camera poses only to images.")
        if isinstance(data, Stream):
            values, timing = data.values, data.timing[index]
            observer, branch, generation = data.observer, data.branch_id, 0
            read, release = data.read_tick, data.release_tick
            index %= len(values)
        else:
            index = batch_index
            values, timing = data["values"], data["timing"][index]
            observer, branch, generation = (
                data["observer"],
                data["branch_id"],
                data["generations"][index],
            )
            read, release = int(data["read_ticks"][index]), data["release_tick"]
        require(
            observer == route.observer
            and tuple(values.shape[1:]) == tuple(route.spec["shape"])
            and values.dtype == route.spec["dtype"],
            "stream",
            "Match the observer and signal layout.",
        )
        times = tuple(map(int, timing))
        key = FrameKey(
            branch,
            route.world,
            generation,
            times[1],
            route.views,
            observer,
            route.stream,
            "delivered",
            times[0],
        )
        row = Packet(key, times, read, release, None, values, index, (), False)
    require(
        row.branch_id == binding.branch_id
        and row.generation == binding.generation
        and row.world == binding.world
        and 0 <= row.timing[0] <= row.timing[1] <= row.timing[2] <= row.timing[3]
        and (
            row.read_tick is not None
            and row.read_tick >= row.timing[3]
            or row.read_tick is None
            and row.release_tick is not None
            and row.release_tick >= row.timing[3]
        ),
        "timing",
        "Publish only a read sample or a verified recording delivery.",
        "TIMING_ERROR",
    )
    if poses is not None:
        require(
            isinstance(poses, Poses)
            and poses.key == row.key
            and (route.mode == "inspect" or poses.space == "first_view" and route.allow_poses),
            "poses",
            "Authorize poses and match the complete exposure key.",
            "CONNECTOR_DENIED",
        )
    return row


def diagnostic(route, view):
    """Publish pixels only. Do not pass privileged scene buffers to the consumer."""
    from ..observations import Exposure

    require(
        route.mode == "inspect" and route.spec["kind"] == "camera" and route.world == 0,
        "mode",
        "Grant inspect for a host camera view.",
        "CONNECTOR_DENIED",
    )
    if isinstance(view, Exposure):
        require(
            (view.observer, view.stream) == (route.observer, route.stream),
            "camera",
            "Select the original rerendered camera.",
        )
        branch, source, cal, values = view.branch_id, view.source, view.calibration, view.rgb
        start, end, checked = view.start_tick, view.end_tick, view.checked_at_tick
        geometry = view.poses
    else:
        require(
            isinstance(view, Mapping)
            and view.get("source") == "host_view"
            and view.get("branch_id")
            and hasattr(view.get("view"), "rgb"),
            "view",
            "Select an inspect_views result from a single observer.",
        )
        branch, source, cal, values = (
            view["branch_id"],
            view["source"],
            view["calibration"],
            view["view"].rgb,
        )
        start, end, checked = view["start_tick"], view["end_tick"], view["checked_at_tick"]
        geometry = view.get("poses", ())
    require(
        branch == route.binding.branch_id,
        "branch",
        "Use the bound host branch.",
        "EXPOSURE_MISMATCH",
    )
    names = tuple(cal["views"])
    require(
        set(route.views) <= set(names)
        and len(names) == len(set(names)) == len(geometry) == len(cal["intrinsics"])
        and cal["projection"] == route.spec["projection"]
        and values.dtype == np.uint8
        and tuple(values.shape) == (len(names), *route.spec["shape"][-3:]),
        "view",
        "Match the selected names, image format and projection and provide each pose.",
        "CALIBRATION_MISMATCH",
    )
    selection = tuple(names.index(k) for k in route.views)
    selected = select_calibration(cal, route.views)
    if source == "rerender":
        expected = select_calibration(route.spec, route.views)
        require(
            np.array_equal(selected["intrinsics"], expected["intrinsics"]),
            "view",
            "Use the calibrated intrinsics for the selected eyes.",
            "CALIBRATION_MISMATCH",
        )
    values = values.reshape((1, *values.shape))
    key = FrameKey(branch, 0, 0, end, route.views, route.observer, route.stream, source, start)
    poses = Poses(
        key,
        "world",
        tuple(tuple(geometry[i]["position"]) for i in selection),
        tuple(tuple(map(tuple, geometry[i]["orientation"])) for i in selection),
    )
    return Packet(
        key,
        (start, end, None, None),
        None,
        None,
        poses,
        values,
        0,
        selection,
        True,
        checked,
        selected,
    )
