"""Host-only physical inspection. This module is never used for sensor delivery."""

from dataclasses import asdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry.rotation import matrix
from .geometry.vectors import local_rays
from .rendering.pipeline import Renderer
from .rendering.snapshot import observe
from .sensing.checkpoints import at_exposure, resolve_handle, track_for
from .worlds.precision import precision_warnings
from .worlds.spatial import bounds


def _mass_source(body):
    if body.mobility != "free":
        return None
    if body.inertia_from_mesh:
        return "uniform_visual_mesh"
    if body.has_inertial_override:
        if (
            body.inertia_kg_m2 is not None
            and body.center_of_mass_m is not None
            and body.mass_kg is not None
        ):
            return "specified"
        return "geometry_with_overrides"
    return "collision_proxy" if body.kind == "compound" else "procedural_geometry"


def physics(session):
    """Return SI state, shape discrepancies and actual contacts at the current tick."""
    session = resolve_handle(session)
    engine = session.engine
    world = engine.world
    report = {
        "tick": session.tick,
        "clock_hz": session.clock_hz,
        "backend": engine.metadata,
        "bodies": {},
        "contacts": [asdict(contact) for contact in engine.contacts()],
        "warnings": [],
    }
    for name, body in world.objects.items():
        state = engine.state(name)
        item = dict(
            position_m=state.position,
            origin_world_m=state.position,
            visual_bounds_center_world_m=None,
            visual_centroid_world_m=None,
            visual_centroid_source=None,
            visual_centroid_reason="not_visible" if not body.visible else "no_single_solid",
            center_of_mass_world_m=None,
            center_of_mass_reason=None
            if body.mobility == "free"
            else ("fixed_body" if body.mobility == "fixed" else "separate_articulated_links"),
            mass_properties_source=_mass_source(body),
            orientation_wxyz=state.orientation,
            velocity_m_s=state.velocity,
            angular_rad_s=state.angular,
            contact_enabled=body.contact,
            visible=body.visible,
            mobility=body.mobility,
            parts=[s.shape for s in body.asset.solids if not s.internal],
        )
        if body.asset.solids:
            box = np.array(bounds(engine, name))
            item["shape_bounds_m"] = box.tolist()
            if body.visible and not body.visual_id:
                item["visual_bounds_center_world_m"] = box.mean(0).tolist()
                exterior = [s for s in body.asset.solids if not s.internal]
                if len(exterior) == 1 and exterior[0].shape in (
                    "sphere",
                    "box",
                    "ellipsoid",
                    "cylinder",
                    "capsule",
                ):
                    item.update(
                        visual_centroid_world_m=box.mean(0).tolist(),
                        visual_centroid_source="symmetric_solid",
                        visual_centroid_reason=None,
                    )
        if body.mobility == "free":
            if world.backend == "mujoco":
                i = engine.model.body(name).id
                basis = matrix(engine.model.body_iquat[i])
                inertia = basis @ np.diag(engine.model.body_inertia[i]) @ basis.T
                item.update(
                    mass_kg=float(engine.model.body_mass[i]),
                    center_of_mass_m=engine.model.body_ipos[i].tolist(),
                    inertia_kg_m2=inertia.tolist(),
                    world_center_m=engine.data.xipos[i].tolist(),
                    principal_axes=engine.data.ximat[i].reshape(3, 3).tolist(),
                )
            else:
                item.update(mass_kg=body.mass_kg or body.asset.mass, world_center_m=state.position)
            item["center_of_mass_world_m"] = item["world_center_m"]
            offset = np.subtract(item["world_center_m"], state.position)
            item["center_of_mass_velocity_world_m_s"] = (
                state.velocity + np.cross(state.angular, offset)
            ).tolist()
        if name in world.visuals:
            asset = world.visuals[name]
            points = np.concatenate([s.vertices for s, _ in asset.parts_at(engine.seconds)])
            vertices = points @ matrix(state.orientation).T + state.position
            visual = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
            center, reason = asset._uniform_centroid
            if center is not None:
                center = (matrix(state.orientation) @ center + state.position).tolist()
            item.update(
                visual_sha256=asset.digest,
                visual_bounds_m=visual.tolist(),
                visual_bounds_center_m=visual.mean(0).tolist(),
                visual_bounds_center_world_m=visual.mean(0).tolist(),
                visual_centroid_world_m=center,
                visual_centroid_source="uniform_closed_mesh" if center is not None else None,
                visual_centroid_reason=reason,
                visual_origin_m=state.position,
                moments=item["mass_properties_source"],
            )
            if body.mobility == "free" and body.inertia_kg_m2 is None and len(body.colliders) > 1:
                report["warnings"].append(dict(body=name, code="COMPOUND_INERTIA_CHECK_OVERLAP"))
            if body.contact and body.asset.solids:
                diff = box - visual
                item["bounds_delta_m"] = diff.tolist()
                item["max_boundary_difference_m"] = float(abs(diff).max())
                if (abs(diff) > 0.1 * np.maximum(np.ptp(visual, axis=0), 1e-8)).any():
                    report["warnings"].append(
                        {"body": name, "code": "BOUNDS_DIFFER", "threshold_fraction": 0.1}
                    )
        report["bodies"][name] = item
    report["warnings"].extend(precision_warnings(world, report["bodies"]))
    report["max_contact_penetration_m"] = max(
        [0.0] + [-c["separation_m"] for c in report["contacts"]]
    )
    return report


def _edge(mask):
    inner = mask.copy()
    for axis in (0, 1):
        inner &= np.roll(mask, 1, axis) & np.roll(mask, -1, axis)
    return mask & ~inner


def overlay(session, camera=None, *, eye_index=0):
    """Compare visible and contacting shapes in the current nominal pinhole, without noise."""
    session = resolve_handle(session)
    e = session.engine
    spec, pose, cam = _observer(session, camera)
    eye = spec.eyes[eye_index]
    renderer = Renderer("flat3d")
    renderer.attach(e.world.visuals)
    view = observe(e, cam, renderer=renderer)
    w, h = spec.resolution
    pose = cam.pose(eye)
    origin = pose.position
    out = physics(session)
    out["inspection_eye"] = int(eye)
    out["projection"] = "nominal pinhole, current pose, isolated shapes"
    pixels = view.rgb[eye].copy()
    for name, body in e.world.objects.items():
        if not body.contact or not body.asset.solids:
            continue
        index = e.names.index(name)
        mask, depth = _isolated_collision(e, name, origin, pose, cam, eye)
        if name in e.world.visuals:
            isolated = observe(e, cam, isolate=name, renderer=renderer)
            visual = isolated.instance[eye] == index
            result = _overlap(mask, visual, depth, isolated.depth_m[eye])
            out["bodies"][name].update(result)
            ratio = result["projected_iou"]
            if ratio is not None and ratio < 0.85:
                out["warnings"].append(dict(body=name, code="SILHOUETTES_DIFFER", threshold=0.85))
        pixels[_edge(mask)] = [25, 228, 223]
    scale = max(1, min(5, round(900 / w)))
    result = Image.new("RGB", (max(w * scale, 710), h * scale + 56), (254, 253, 249))
    result.paste(
        Image.fromarray(pixels).resize((w * scale, h * scale), Image.Resampling.NEAREST), (0, 56)
    )
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=15)
    draw.text(
        (12, 6),
        "Host only   /   Nominal pinhole   /   Isolated collision outlines",
        font=font,
        fill="#22272b",
    )
    draw.text(
        (12, 29),
        "Cyan   collision      White   mass center and principal axes      Orange   contact normal",
        font=font,
        fill="#353c41",
    )

    def project(pos):
        x, y, z = pose.orientation.T @ (np.asarray(pos) - origin)
        if y < 1e-6:
            return None
        return (cam.tables[eye, 2, 3] + cam.tables[eye, 0, 3] * x / y) * scale, (
            cam.tables[eye, 3, 3] - cam.tables[eye, 1, 3] * z / y
        ) * scale + 56

    def vector(start, delta, color, width):
        a, b = project(start), project(np.asarray(start) + delta)
        if a and b and min(a[1], b[1]) >= 56:
            draw.line((a, b), fill=color, width=width)

    def point(pos, r, color):
        p = project(pos)
        if p and p[1] >= 56 + r:
            x, y = p
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline="#353c41")

    for body in out["bodies"].values():
        pos = body.get("world_center_m")
        if pos is not None:
            if "principal_axes" in body:
                size = 0.22 * np.min(np.ptp(body["shape_bounds_m"], axis=0))
                for axis in np.array(body["principal_axes"]).T:
                    vector(pos, axis * size, "white", 2)
            point(pos, 4, "white")
    for c in out["contacts"]:
        if c["force_n"] > 0:
            vector(c["position_m"], np.asarray(c["normal"]) * 0.022, "#ff9d2f", 2)
            point(c["position_m"], 4, "#ff9d2f")
    return result, out


def _observer(session, observer):
    from .errors import require
    from .sensing.motion import Graph
    from .sensing.rig import Observer
    from .sensing.vision import Views

    if observer is None or isinstance(observer, str):
        if hasattr(session, "camera"):
            target = resolve_handle(session.camera(observer))
        else:
            target = resolve_handle(session)
            require(
                observer is None or observer == target.key,
                "camera",
                "Select the retained physical camera or supply a separate observer.",
                "EXPOSURE_MISMATCH",
            )
        views = target.views
        cam = target.saved_camera if hasattr(target, "saved_camera") else views.camera()
    else:
        require(
            isinstance(observer, Observer), "observer", "Pass a camera stream or a custom observer."
        )
        graph = Graph(observer, session.engine.world)
        graph.advance(session.tick, session.engine)
        keys = [k for k, s in graph.outputs.items() if s.kind == "camera"]
        require(len(keys) == 1, "camera", "Select one camera group.")
        views = Views(graph, keys[0])
        cam = views.camera()
    return views, cam.pose(), cam


def _diagnostic(session, render):
    from .errors import require

    opts = dict(render) if isinstance(render, dict) else dict(profile=render)
    if "backend" not in opts and opts.get("profile") != "pathtraced":
        gpu = opts.get("device", session.execution["render"]) == "gpu"
        opts.update(device="gpu" if gpu else "cpu", backend="wgpu" if gpu else "cpu")
    require(
        "camera" not in opts and opts.get("projection", "perspective") == "perspective",
        "render",
        "Use an instantaneous pinhole for host inspection.",
        "UNSUPPORTED_RENDER",
    )
    renderer = Renderer(opts)
    renderer.attach(session.engine.world.visuals)
    return renderer


def inspect_views(
    session, cameras=(None,), *, render="flat3d", exposure_tick=None
) -> tuple[dict, ...]:
    """Render simultaneous host pinholes at the current or retained exposure end."""
    from .errors import require

    session = resolve_handle(session)
    checked_at = session.tick
    original = track_for(session, exposure_tick) if exposure_tick is not None else session
    if exposure_tick is not None:
        session, _ = at_exposure(original, exposure_tick, diagnostic=True)
    renderer = _diagnostic(session, render)
    e = session.engine
    views = []
    for camera in cameras:
        spec, pose, cam = _observer(session, camera)
        view = observe(e, cam, renderer=renderer)
        calibration = spec.calibration(render_plan=renderer.plan)
        views.append(
            dict(
                source="host_view",
                branch_id=original.branch_id
                if len(getattr(original, "observer_branches", ())) <= 1
                else None,
                checked_at_tick=checked_at,
                tick=session.tick,
                clock_hz=session.clock_hz,
                start_tick=session.tick,
                end_tick=session.tick,
                render_reference=renderer.reference,
                calibration=calibration,
                intrinsics=calibration["intrinsics"],
                pose=pose.to_dict(),
                eyes=spec.eyes,
                focal_px=cam.focal,
                poses=[cam.pose(i).to_dict() for i in spec.eyes],
                view=view,
            )
        )
    require(views, "cameras", "Specify at least one camera.")
    return tuple(views)


def _outside(points, pose, cam, eye):
    x, y, z = ((points - pose.position) @ pose.orientation).T
    fx, fy, cx, cy = cam.tables[eye, :, 3]
    return any(
        np.all(side < 0)
        for side in (
            y,
            cx * y + fx * x,
            (cam.width - cx) * y - fx * x,
            cy * y - fy * z,
            (cam.height - cy) * y + fy * z,
        )
    )


def _isolated_collision(e, name, origin, pose, cam, eye):
    w, h = cam.width, cam.height
    local = local_rays(w, h, *cam.tables[eye, :, 3])
    rays = np.ascontiguousarray(local @ pose.orientation.T)
    index = e.names.index(name)
    if e.world.backend == "mujoco":
        from .worlds.raycast import cast

        use = (e.geometry.owners[:-1] == index) & (e.model.geom_contype != 0)
        ids, dist = cast(e.mj, e.model, e.data, origin, rays, e._planes, use, include_hidden=True)
        mask = ids >= 0
    else:
        from .worlds.raycast import reference_hits

        dist, ids = reference_hits(e, origin, rays, name)
        mask = ids == index
    return mask.reshape(h, w), (dist * local[:, 1]).reshape(h, w)


def _overlap(mask, visual, depth, isolated):
    common = visual & mask
    union = int((visual | mask).sum())
    gap = np.abs(depth[common] - isolated[common])
    return dict(
        projected_iou=float(common.sum() / union) if union else None,
        excess_pixels=int((mask & ~visual).sum()),
        missing_pixels=int((visual & ~mask).sum()),
        common_pixels=int(common.sum()),
        depth_gap_p95_m=float(np.percentile(gap, 95)) if gap.size else None,
        depth_gap_max_m=float(gap.max()) if gap.size else None,
    )


def inspect_visibility(session, name, camera=None, *, collision=False, exposure_tick=None) -> dict:
    """Measure first-hit visibility against an isolated object on the same pixel grid."""
    import itertools

    from .errors import require

    session = resolve_handle(session)
    checked_at = session.tick
    if exposure_tick is not None:
        session, _ = at_exposure(session, exposure_tick, diagnostic=True)
    e = session.engine
    require(name in e.world.objects, "name", "Select a scene object.", "UNKNOWN_OBJECT")
    body = e.world.objects[name]
    require(body.visible, "name", "Use a visible body.")
    require(not collision or body.contact, "collision", "Select a contacting body.")
    spec, pose, cam = _observer(session, camera)
    renderer = _diagnostic(session, "flat3d")
    view = observe(e, cam, renderer=renderer)
    isolated = observe(e, cam, renderer=renderer, isolate=name)
    index = e.names.index(name)
    state = e.state(name)
    if name in e.world.visuals:
        asset = e.world.visuals[name]
        points = (
            np.concatenate([s.vertices for s, _ in asset.parts_at(e.seconds)])
            @ matrix(state.orientation).T
            + state.position
        )
    else:
        points = np.array(list(itertools.product(*np.asarray(bounds(e, name)).T)))
    center = np.asarray(state.position)
    depth = float((center - pose.position) @ pose.orientation[:, 1])
    first_pose = pose
    eyes = []
    for i, eye in enumerate(spec.eyes):
        pose = cam.pose(i)
        projected = cam.project(center, i)
        foot = isolated.instance[i] == index
        visible = foot & (view.instance[i] == index)
        total = int(foot.sum())
        count = int(visible.sum())
        occluders, areas = np.unique(view.instance[i][foot & ~visible], return_counts=True)
        status = (
            ("visible" if count == total else "partial")
            if count
            else "occluded"
            if total
            else ("out_of_view" if _outside(points, pose, cam, eye) else "unresolved")
        )
        row = dict(
            eye=eye,
            status=status,
            visible_pixels=count,
            isolated_pixels=total,
            visible_fraction=count / total if total else None,
            sensor=spec.names[i],
            pose=pose.to_dict(),
            depth_m=float((center - pose.position) @ pose.orientation[:, 1]),
            body_origin_px=projected.tolist() if projected is not None else None,
            occluders={e.names[j]: int(n) for j, n in zip(occluders, areas, strict=True)},
        )
        if collision:
            mask, z = _isolated_collision(e, name, pose.position, pose, cam, eye)
            row["collision"] = _overlap(mask, foot, z, isolated.depth_m[i])
        eyes.append(row)
    return dict(
        source="host_view",
        checked_at_tick=checked_at,
        start_tick=session.tick,
        end_tick=session.tick,
        calibration=spec.calibration(render_plan=renderer.plan),
        render_reference=renderer.reference,
        tick=session.tick,
        clock_hz=session.clock_hz,
        body=name,
        position_m=state.position,
        velocity_m_s=state.velocity,
        origin_depth_m=depth,
        pose=first_pose.to_dict(),
        eyes=eyes,
        projection="Instantaneous geometric pinhole, first visible surface.",
    )


def inspect_observer(session, *, observer=None, target_m=None) -> dict:
    """Host-only geometry, including the optical axes and frame-local pointing errors."""
    r = session._receiver(observer)
    g = r.graph
    if not g.has_imu:
        from .sensing.motion import Graph

        g = Graph(g.spec, g.world, g.namespace)
        g.has_imu = True
        g.restore(r.graph.snapshot(), session.engine)
    frames = {}
    sensors = {}
    for name, i in g.index.items():
        pose = g.pose(name)
        details = dict(
            **pose.to_dict(),
            parent=g.nodes[i][1].parent,
            velocity_m_s=g.rate[i, 0].tolist(),
            angular_rad_s=g.rate[i, 1].tolist(),
        )
        if name in g.motors:
            motor = g.motors[name]
            details.update(joint_position=motor.q.tolist(), joint_rate=motor.v.tolist())
        frames[name] = details
    for name, s in g.sensors.items():
        if s.kind == "echo":
            continue
        pose = g.pose(s.frame)
        item = sensors[name] = dict(frame=s.frame, kind=s.kind, **pose.to_dict())
        if s.kind == "camera":
            fx, fy, cx, cy = s.intrinsics
            w, h = s.resolution
            corners = np.array(
                [[(u - cx) / fx, 1, (cy - v) / fy] for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
            )
            item.update(
                optical_axis=pose.orientation[:, 1].tolist(),
                corner_rays=(
                    (corners / np.linalg.norm(corners, axis=1, keepdims=True)) @ pose.orientation.T
                ).tolist(),
            )
            if target_m is not None:
                x, y, z = pose.orientation.T @ (np.asarray(target_m) - pose.position)
                item["target_px"] = (
                    [float(cx + fx * x / y), float(cy - fy * z / y)] if y > 0 else None
                )
                item["target_yaw_pitch_rad"] = [
                    float(np.arctan2(-x, y)),
                    float(np.arctan2(z, np.hypot(x, y))),
                ]
        elif s.kind == "receptors":
            axes, origins, _, theta, _ = s.receptors.layout()
            item.update(
                origins_m=(origins @ pose.orientation.T + pose.position).tolist(),
                directions=(axes @ pose.orientation.T).tolist(),
                acceptance_deg=np.rad2deg(2 * theta).tolist(),
            )
    pairs = {}
    for key, camera in r.cameras.items():
        if len(camera.views.names) != 2:
            continue
        a, b = (sensors[k] for k in camera.views.names)
        u, v = np.array(a["optical_axis"]), np.array(b["optical_axis"])
        p, q = np.array(a["position"]), np.array(b["position"])
        rays = np.stack((u, -v), axis=1)
        ts, _, rank, _ = np.linalg.lstsq(rays, q - p, rcond=1e-8)
        left = p + ts[0] * u
        right = q + ts[1] * v
        pairs[key] = dict(
            baseline_m=float(np.linalg.norm(q - p)),
            axis_angle_rad=float(np.arccos(np.clip(u @ v, -1, 1))),
            closest_gap_m=float(np.linalg.norm(left - right)),
            intersection_m=((left + right) * 0.5).tolist()
            if rank == 2 and min(ts) > 0 and np.linalg.norm(left - right) < 1e-6
            else None,
        )
    return dict(source="host_view", tick=session.tick, frames=frames, sensors=sensors, pairs=pairs)


def inspect_receptors(session, stream, *, observer=None) -> dict:
    """Current host first-hit owners for direct rays, separate from delivered light."""
    from .errors import require
    from .geometry.intersect import cast, unit
    from .geometry.materials import bind
    from .rendering.snapshot import freeze

    r = session._receiver(observer)
    require(stream in r.arrays, "stream", "Select a receptor array.")
    sampler = r.arrays[stream]
    require(sampler.layout.method == "direct", "method", "Inspect exact origins on a direct array.")
    scene, _ = bind(
        freeze(r.engine),
        r.engine.names,
        sampler.render.config,
        visuals=r.engine.world.visuals,
        time_s=r.engine.seconds,
    )
    rays = sampler.rays.reshape(-1, 3, 4)
    p = r.graph.pose(sampler.spec.frame)
    ids, depth = cast(
        scene, rays[:, 0, :3] @ p.orientation.T + p.position, unit(rays[:, 1, :3] @ p.orientation.T)
    )
    owners = np.array([s.owner for s in scene.solids] + [0])[ids]
    shape = sampler.rays.shape[:2]
    return dict(
        source="host_view",
        tick=session.tick,
        owner=owners.reshape(shape),
        distance_m=depth.reshape(shape),
        names=r.engine.names,
        projection="CPU geometric rays at inspection time",
    )
