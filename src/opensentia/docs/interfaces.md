# Plugins, diagnostics and returned objects

[Index](INDEX.md) · [Extension overview](extensions.md)

Plugin names are relative to `opensentia`. Encoder and Transducer inherit the Processor hooks. Objects returned by the host are listed with their access paths.

## Perception plugins

| Interface | Meaning |
| --- | --- |
| `plugins.API_VERSION = 0.0.1alpha0` | Supported perception plugin API version. |
| `plugins.FLOW_VERSION = 0.0.1alpha0` | Serialized perception graph version. |
| `plugins.WGSL(source: str, constants: tuple = ()) -> None` | An evaluate(i:u32) function and optional immutable float32 constants. |
| `plugins.Context` | Node-local sample interval in ticks, optional eye and derived seed. No world access. |
| `plugins.Context.rng(stream=0)` | Return a fresh NumPy generator keyed by node seed, sample end tick and stream number. |
| `plugins.Context.seconds` | Sample end time in simulated seconds. |
| `plugins.Encoder(**config)` | A processing node whose output can change shape, representation and calibration. |
| `plugins.Encoder.close()` | Release private host resources when the environment closes. |
| `plugins.Layout( axes: tuple, shape: tuple, dtype: str, unit: str, semantic: str, color_space: str = 'none', bounds: tuple \| None = None, views: tuple = (), calibration: dict \| None = None, ) -> None` | One sample, without a time or world dimension. Bounds are inclusive. |
| `plugins.Layout.grouped` | Whether the leading sample axis is the view axis. |
| `plugins.Layout.size` | Number of scalar components in one sample, including any view axis. |
| `plugins.Layout.with_changes(**kw)` | Return a new validated layout with the specified field replacements. |
| `plugins.Pipeline(observer, target, policy=None)` | A cursor over named channels in an observer graph. Native policy disallows device transfers. |
| `plugins.Pipeline.branch()` | Return a separate cursor sharing the same observer, graph and current upstream samples. |
| `plugins.Pipeline.encode(op, **kw)` | Append a node and move to its outputs, or expand a configured preset. Node options include name or names, joint (default false), processing_ticks and delay_ticks (default zero) and device (auto, cpu or gpu). Sampling accepts origin_radius_m for bounded offsets. process and encode share this interface. |
| `plugins.Pipeline.export()` | Authorize the current outputs for port delivery and return the owning Observer. |
| `plugins.Pipeline.process(op, **kw)` | Append a node and move to its outputs, or expand a configured preset. Node options include name or names, joint (default false), processing_ticks and delay_ticks (default zero) and device (auto, cpu or gpu). Sampling accepts origin_radius_m for bounded offsets. process and encode share this interface. |
| `plugins.Pipeline.sampling(op, **options)` | Attach a Sampling node to a single camera source before image formation. |
| `plugins.Pipeline.use(op, **kw)` | Append a node and move to its outputs, or expand a configured preset. Node options include name or names, joint (default false), processing_ticks and delay_ticks (default zero) and device (auto, cpu or gpu). Sampling accepts origin_radius_m for bounded offsets. process and encode share this interface. |
| `plugins.Preset(**config)` | A reusable graph expansion into ordinary pipeline nodes and exports. |
| `plugins.Preset.close()` | Release private host resources when the environment closes. |
| `plugins.Preset.expand(pipeline)` | Build a chain using the same public pipeline methods. |
| `plugins.Processor(**config)` | A trusted transform of authorized samples with optional explicit, scoped history. |
| `plugins.Processor.close()` | Release private host resources when the environment closes. |
| `plugins.Processor.declare(inputs)` | Map input layouts to one layout or named layouts. The default preserves a single input. |
| `plugins.Processor.initial()` | Create independent state for one history scope. The default is an empty mapping. |
| `plugins.Processor.prepare(inputs)` | Prepare immutable tables once for this execution plan. |
| `plugins.Processor.reset(state)` | Return replacement state for a reset scope. The default calls initial(). |
| `plugins.Processor.restore(saved)` | Reconstruct one history scope from saved data. The default returns the supplied data. |
| `plugins.Processor.run(values, context, state)` | Map read-only NumPy inputs, sample context and mutable state to declared CPU outputs. |
| `plugins.Processor.snapshot(state)` | Return serializable history for one scope. The default returns the state itself. |
| `plugins.Processor.wgsl(inputs)` | Return a WGSL compute description for these input layouts or None for CPU-only support. |
| `plugins.ReceptorArray` | Same as `opensentia.ReceptorArray`. |
| `plugins.Sampling(**config)` | Replace camera acquisition with a local receptor plan before rendering. |
| `plugins.Sampling.close()` | Release private host resources when the environment closes. |
| `plugins.Sampling.plan(camera)` | Return a ReceptorArray in the local coordinate system of this camera. |
| `plugins.Transducer(**config)` | A processing node that maps a sampled stimulus to a sensory response. |
| `plugins.Transducer.close()` | Release private host resources when the environment closes. |
| `plugins.discover(manifest=None)` | Return installed entry points and optional local manifest metadata without loading providers. |
| `plugins.info(name, manifest=None)` | Return metadata for one unambiguous plugin ID without executing its implementation. |
| `plugins.load(name, manifest=None)` | Explicit host opt-in. The loaded Python package has normal process privileges. |
| `plugins.processor(name, *, version='0.0.1alpha0', deterministic=True)` | Decorate a pure one-array NumPy function that preserves its input layout. |

## Connector plugins

| Interface | Meaning |
| --- | --- |
| `connectors.API_VERSION = 0.0.1alpha0` | Supported connector plugin API version. |
| `connectors.ActionRequest(key: FrameKey, commands: dict) -> None` | A proposed command group tied to a specific exposure key, awaiting host action. |
| `connectors.Connection( plugin, *, calibration, stream=None, observer='default', world=0, mode='observe', views=None, max_bytes=134217728, actions=(), allow_poses=False, )` | One bound subscription, a latest-only queue, and a host-polled action mailbox. |
| `connectors.Connection.apply_pending(env, *, max_age_ticks)` | Explicitly submit through the normal host actuator path on the simulation thread. |
| `connectors.Connection.close(timeout=5.0)` | Request shutdown and discard pending action requests. Return True after clean closure. |
| `connectors.Connection.flush(timeout=5.0)` | Wait up to timeout seconds for a ready, idle worker. Return False on failure or timeout. |
| `connectors.Connection.publish(sample, *, index=-1, poses=None)` | Offer a row already obtained by the host. No device or network I/O here. |
| `connectors.Connection.publish_inspection(view)` | Offer a host view or rerender to an inspection subscription, preserving provenance. |
| `connectors.Connection.stats()` | Return queue, delivery, error and retained byte counts under the connection lock. |
| `connectors.Connection.take_action()` | Return only the latest request. Host must still authorize the current world and tick. |
| `connectors.Connection.wait_ready(timeout=5.0)` | Wait up to timeout seconds and report whether the consumer has opened and is active. |
| `connectors.Connector` | Same as `opensentia.Connector`. |
| `connectors.Context` | Public subscription, calibration, action permissions and request callback passed to open. |
| `connectors.FrameKey( branch_id: str, world: int, generation: int, end_tick: int, views: tuple, observer: str, stream: str, source: str, start_tick: int, )` | One routed exposure, including the channel, selected views and provenance. |
| `connectors.Packet` | A single sampled row. Reading pixels is deferred to the connector worker. |
| `connectors.Packet.__dlpack__( stream=None, *, copy=None, dl_device=None, max_version=None, )` | Export only one contiguous authorized row, retaining the entire source lease. |
| `connectors.Packet.__dlpack_device__()` | Return the backing CUDA device kind and ordinal. Unshared storage raises BufferError. |
| `connectors.Packet.branch_id` | Delivery branch identifier. |
| `connectors.Packet.device` | Storage location of the backing array, cpu or gpu. |
| `connectors.Packet.dtype` | Component data type on the source device. |
| `connectors.Packet.generation` | World generation for this delivery. |
| `connectors.Packet.numpy()` | Return a read-only host row in selected view order. A device row requires readback. |
| `connectors.Packet.observer` | Observer name bound to this row. |
| `connectors.Packet.retained_bytes` | Bytes retained by the backing allocation, including unselected rows. |
| `connectors.Packet.shape` | Selected sample shape with the view axis first for camera images. |
| `connectors.Packet.source` | Image provenance such as delivered, rerender or host_view. |
| `connectors.Packet.stream` | Exported signal name. |
| `connectors.Packet.views` | Selected camera view names in transmitted order. |
| `connectors.Packet.world` | World row in the source run. |
| `connectors.Poses( key: FrameKey, space: str, positions_m: tuple, orientations: tuple, ) -> None` | Camera-to-reference extrinsics at one retained exposure end. |
| `connectors.connect` | Same as `opensentia.connect`. |
| `connectors.discover()` | List installed connector entry points without resolving their targets. |
| `connectors.exposure_poses(track, frame, *, space='first_view')` | Read camera tables directly, without restoring or advancing the world. |
| `connectors.load(name)` | Load a connector class explicitly selected by the local host. |

## Host diagnostics

| Interface | Meaning |
| --- | --- |
| `inspection.physics(session)` | Return SI state, shape discrepancies and actual contacts at the current tick. |
| `inspection.overlay(session, camera=None, *, eye_index=0)` | Compare visible and contacting shapes in the current nominal pinhole, without noise. |

## Returned objects

| Interface | Meaning |
| --- | --- |
| `Plan` | A portable immutable description. Resource handles live only in the executor. Available from `Session.plan() or Batch.plan()`. |
| `Plan.describe() -> dict` | Return a detached description of the compiled streams, clocks, devices and host identities. |
| `CameraHandle` | Non-owning query handle. Only the scheduler can take a delivery sample. Available from `Session.camera()`. |
| `CameraHandle.branch_id` | Source observer branch identifier. |
| `CameraHandle.calibration` | Current camera calibration for this query handle. |
| `CameraHandle.frame_resources` | Return current renderer resource estimates without capturing an image. |
| `CameraHandle.key` | Name of the physical source camera stream. |
| `CameraHandle.project(point, eye_index=0)` | Project a world point through the current nominal pinhole. |
| `CameraHandle.tick` | Current host simulation tick. |
| `Exposure` | A host rerender, with no fictional arrival or read time. Available from `inspect_exposure()`. |
| `Calibration` | A public dictionary bound to a source once, outside the capture loop. Available from `Session.calibration or Recording.calibration`. |
| `Calibration.verify(world: int) -> None` | Raise CALIBRATION_MISMATCH if the world or public calibration differs from the binding. |
| `Source` | Identity of a delivery branch, observer, world row, generation, geometry and signal plan. Available from `Calibration.source`. |
| `Source.matches(branch_id, observer, world, generation)` | Test routing identity for a given branch, observer, world row and generation. |
