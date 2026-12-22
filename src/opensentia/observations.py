"""Host-only inspection of delivered RGB and bounded, causal exposure replays."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .core.signals import select_calibration
from .devices import host
from .errors import SentiaError, require
from .recording import Recording
from .rendering.pipeline import Renderer
from .rendering.snapshot import observe
from .sensing.checkpoints import at_exposure, resolve_handle, track_for
from .sensing.preview import RGBFrame, rgb_frame
from .sensing.streams import Stream
from .sensing.vision import grayscale, rgb_codes


@dataclass(frozen=True)
class Exposure:
    """A host rerender, with no fictional arrival or read time."""

    source = "rerender"
    rgb: np.ndarray
    eyes: tuple
    start_tick: int
    end_tick: int
    checked_at_tick: int
    disabled: tuple
    calibration: dict
    render_reference: dict
    branch_id: str
    observer: str
    stream: str
    poses: tuple


def inspect_frame(owner, frame) -> dict:
    """Trace a delivered sample to a live host or a checked recording without rereading a port."""

    require(isinstance(frame, RGBFrame), "frame", "Select a delivered RGB frame.")
    owner = resolve_handle(owner)
    archived = isinstance(owner, Recording)
    if archived:
        require(
            owner.stream is not None and owner.stream == frame.stream,
            "stream",
            "Select the matching recorded camera.",
            "EXPOSURE_MISMATCH",
        )
        reference = owner.render_reference[owner.stream]
        calibration = owner.calibration
        identity = (owner.branch_id, owner.observer, owner.stream)
    else:
        if callable(getattr(owner, "camera", None)):
            receiver = owner._receiver(frame.observer)
        else:
            receiver = owner.receiver
            track_for(owner, frame)
        calibration = receiver.calibration
        require(frame.stream in calibration["streams"], "frame", "Select an exported camera.")
        reference = receiver.reference(frame.stream)
        identity = (receiver.delivery.branch_id, receiver.name, frame.stream)
    spec = calibration["streams"][identity[2]]
    names = spec["views"]
    require(
        frame.branch_id
        and frame.binding == calibration.source
        and identity == (frame.branch_id, frame.observer, frame.stream)
        and not frame.world
        and not frame.generation
        and set(frame.eyes) <= set(names),
        "frame",
        "Match the branch, observer, camera stream and views.",
        "EXPOSURE_MISMATCH",
    )
    if archived:
        recorded = owner.rgb_at(frame.timing[1]).select(*frame.eyes)
        require(
            recorded.timing == frame.timing and np.array_equal(recorded.numpy(), frame.numpy()),
            "frame",
            "Match the recorded exposure and selected pixel values.",
            "EXPOSURE_MISMATCH",
        )
    return dict(
        source=frame.source,
        key=frame.key,
        eyes=frame.eyes,
        start_tick=frame.timing[0],
        end_tick=frame.timing[1],
        completion_tick=frame.timing[2],
        arrival_tick=frame.timing[3],
        release_tick=frame.release_tick,
        read_tick=frame.read_tick,
        checked_at_tick=None if archived else owner.tick,
        calibration=calibration,
        provenance=deepcopy(spec["provenance"]),
        binding=frame.binding,
        render_reference=reference,
    )


def _controls(session, disabled):
    cfg = deepcopy(session._render)
    require(
        cfg is not None and cfg["backend"] in ("cpu", "wgpu"),
        "render",
        "Use CPU or wgpu for controlled replay.",
        "UNSUPPORTED_RENDER",
    )
    if "shadows" in disabled:
        cfg["shadows"] = "off"
        cfg.get("raster", {}).pop("pcf_radius", None)
    if {
        "reflections",
        "environment_reflection",
        "screen_reflection",
        "screen_occlusion",
    }.intersection(disabled):
        require(
            cfg["backend"] == "wgpu",
            "raster",
            "Select wgpu for screen and environment effects.",
            "UNSUPPORTED_RENDER",
        )
        raster = cfg.setdefault("raster", {})
        if "environment_reflection" in disabled or "reflections" in disabled:
            raster["environment_reflection"] = False
        if "screen_reflection" in disabled or "reflections" in disabled:
            raster["reflection"] = 0.0
        if "screen_occlusion" in disabled:
            raster["screen_occlusion"] = 0.0
    if "exposure_ev" in disabled:
        cfg.setdefault("postprocess", {})["exposure_ev"] = 0.0
    camera = cfg.get("camera")
    if "history" in disabled:
        require(camera and camera.get("temporal_aa"), "history", "Enable temporal AA first.")
    for key, default in (("auto_exposure", False), ("temporal_aa", 0.0)):
        if key in disabled:
            require(camera and camera.get(key), key, "Select an enabled camera effect.")
            camera[key] = default
    if camera and "noise" in disabled:
        camera["noise_std_codes"] = 0.0
    return cfg


def inspect_exposure(session, exposure_tick, *, disable=()) -> Exposure:
    """Recompute one exposure on an isolated engine with the original causal prefix."""
    allowed = {
        "shadows",
        "reflections",
        "environment_reflection",
        "screen_reflection",
        "screen_occlusion",
        "auto_exposure",
        "history",
        "temporal_aa",
        "noise",
        "exposure_ev",
    }
    require(
        isinstance(disable, (list, tuple, set, frozenset)) and set(disable) <= allowed,
        "disable",
        "Choose supported visual controls.",
        supported=sorted(allowed),
    )
    session = track_for(session, exposure_tick)
    frame = exposure_tick if isinstance(exposure_tick, RGBFrame) else None
    target = frame.stream if frame else session.key
    processed = target != session.key
    if processed:
        provenance = session.calibration["streams"][target]["provenance"]
        require(
            provenance["recompute"] == "stateless",
            "stream",
            "Replay the full source sequence and processing history.",
            "RECOMPUTE_UNAVAILABLE",
            reason=provenance["recompute"],
        )
    options = _controls(session, disable)
    view, saved = at_exposure(session, exposure_tick)
    renderer = Renderer(options)
    renderer.attach(view.engine.world.visuals)
    renderer.diagnostic = False
    renderer.noise = 0.0 if "noise" in disable else session.spec.noise_std
    renderer.noise_seed = session.renderer.noise_seed
    renderer.rate = session.spec.frequency
    if saved.optics is not None:
        state = saved.optics
        if "temporal_aa" in disable or "history" in disable:
            state = dict(state, prior=None)
        renderer.optics.restore(
            state,
            saved.arrays,
            {view.engine.names.index(k): v for k, v in view.engine.world.visuals.items()},
        )
    rgb = observe(view.engine, view.saved_camera, renderer=renderer).rgb
    rng = None
    if saved.noise_state is not None:
        rng = np.random.default_rng(0)
        rng.bit_generator.state = saved.noise_state
    rgb = rgb_codes(rgb, renderer, renderer.noise, rng)
    if session.spec.color == "mono":
        rgb = grayscale(rgb)
    start = renderer.last_receipt.get("exposure", {}).get("start_tick", saved.tick)
    eyes = session.views.names
    calibration = session.views.calibration(render_plan=renderer.plan)
    reference = renderer.reference
    rgb = host(rgb)
    if processed:
        raw = rgb[None] if session.spec.group else rgb
        rgb = session.receiver.runtime.recompute(target, session.key, raw, start, saved.tick)
        calibration = session.calibration["streams"][target]
        eyes = tuple(calibration["views"])
        if not calibration["grouped"]:
            rgb = rgb[None]
        reference = dict(source=reference, plan_id=provenance["plan_id"])
    if frame:
        rgb = rgb[[eyes.index(k) for k in frame.eyes]]
        eyes = frame.eyes
        calibration = select_calibration(calibration, eyes)
    return Exposure(
        rgb,
        eyes,
        start,
        saved.tick,
        session.tick,
        tuple(sorted(disable)),
        calibration,
        reference,
        session.branch_id,
        session.receiver.name,
        target,
        tuple(view.saved_camera.pose(session.views.names.index(k)).to_dict() for k in eyes),
    )


def _sample(data, index):
    if isinstance(data, Mapping):
        require(
            "worlds" in data
            and type(index) is int
            and -len(data["worlds"]) <= index < len(data["worlds"]),
            "index",
            "Select an available batch row.",
        )
        data = rgb_frame(data, world=data["worlds"][index])
    elif isinstance(data, Stream):
        data = rgb_frame(data, index=index)
    else:
        require(index in (-1, 0), "index", "A frame or exposure contains one sample.")
    if isinstance(data, RGBFrame):
        start, end, done, arrival = data.timing
        return (
            data.numpy(),
            data.eyes,
            dict(
                source="delivered",
                start_tick=start,
                end_tick=end,
                completion_tick=done,
                arrival_tick=arrival,
                read_tick=data.read_tick,
                branch_id=data.branch_id,
                world=data.world,
                generation=data.generation,
            ),
        )
    if isinstance(data, Exposure):
        return (
            data.rgb,
            data.eyes,
            dict(
                source="rerender",
                start_tick=data.start_tick,
                end_tick=data.end_tick,
                checked_at_tick=data.checked_at_tick,
                disabled=data.disabled,
                render_reference=data.render_reference,
            ),
        )
    raise SentiaError("INVALID_SPEC", "rgb", "Use a delivered image or a host exposure replay.")


def compare_rgb(left, right, *, left_index=-1, right_index=-1, difference=False) -> dict:
    """Report per-eye code differences. Single comparisons never attribute a cause."""
    a, eyes, first = _sample(left, left_index)
    b, other, second = _sample(right, right_index)
    require(
        a.shape == b.shape and eyes == other and len(eyes) == len(a),
        "rgb",
        "Match image dimensions and physical eye order.",
        "CALIBRATION_MISMATCH",
    )
    delta = np.abs(np.subtract(a, b, dtype=np.int16))
    stats = []
    for eye, plane in zip(eyes, delta, strict=True):
        changed = int(plane.any(axis=-1).sum())
        stats.append(
            dict(
                eye=eye,
                identical=changed == 0,
                changed_pixels=changed,
                changed_fraction=changed / (plane.shape[0] * plane.shape[1]),
                changed_bytes=int(np.count_nonzero(plane)),
                max_code_delta=int(plane.max()),
                mean_abs_delta=float(plane.mean()),
            )
        )
    result = dict(
        left=first,
        right=second,
        eyes=stats,
        identical=all(s["identical"] for s in stats),
        same_interval=all(first[k] == second[k] for k in ("start_tick", "end_tick")),
    )
    if difference:
        result["difference"] = delta.astype(np.uint8)
    return result


def _enabled_cues(session):
    if callable(getattr(session, "camera", None)):
        session = resolve_handle(session.camera())
    config = session.renderer.config
    raster = config.get("raster", {})
    camera = config.get("camera", {})
    return {
        "shadows": config["shadows"] != "off",
        "environment_reflection": bool(
            config["lights"]
            and raster.get("environment_reflection")
            and (raster.get("environment") or raster.get("studio_gain"))
        ),
        "screen_reflection": bool(raster.get("reflection")),
        "screen_occlusion": bool(raster.get("screen_occlusion")),
        "auto_exposure": bool(camera.get("auto_exposure")),
        "history": bool(camera.get("temporal_aa")),
    }


def inspect_cues(name, left, right, *, controls=None) -> dict:
    """Check two (session, delivered frame) pairs. Never infer a cause from a difference."""
    from .inspection import inspect_visibility

    pairs = (left, right)
    require(
        all(
            isinstance(p, (tuple, list)) and len(p) == 2 and isinstance(p[1], RGBFrame)
            for p in pairs
        ),
        "pairs",
        "Supply two (session, RGBFrame) pairs.",
    )
    traces = [inspect_frame(env, frame) for env, frame in pairs]
    require(
        left[1].timing[:2] == right[1].timing[:2]
        and traces[0]["calibration"]["streams"] == traces[1]["calibration"]["streams"],
        "pairs",
        "Match the exposure interval and calibrated views.",
        "CALIBRATION_MISMATCH",
    )
    enabled = [_enabled_cues(track_for(env, frame)) for env, frame in pairs]
    available = [key for key in enabled[0] if all(side[key] for side in enabled)]
    if controls is None:
        controls = available
    require(
        isinstance(controls, (tuple, list)) and all(k in available for k in controls),
        "controls",
        "Choose effects enabled on both branches.",
        available=available,
    )
    delivered = compare_rgb(left[1], right[1])
    baseline = [compare_rgb(frame, inspect_exposure(env, frame)) for env, frame in pairs]
    verified = all(item["identical"] and item["same_interval"] for item in baseline)
    report = dict(
        scope="Single exposure with the original causal prefix. No sequence rerun or causal attribution.",
        traces=traces,
        delivered=delivered,
        baseline=baseline,
        replay_verified=verified,
        visibility=[inspect_visibility(env, name, exposure_tick=frame) for env, frame in pairs],
        enabled=enabled,
        controls={},
    )
    if not verified:
        report["skipped"] = "REPLAY_MISMATCH"
        return report
    for effect in dict.fromkeys(controls):
        a, b = (inspect_exposure(env, frame, disable=[effect]) for env, frame in pairs)
        report["controls"][effect] = compare_rgb(a, b)
    return report
