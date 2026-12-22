# OpenSentia technical reference

Bundled with `opensentia==0.0.1a2`. Imports below are relative to `opensentia`. Signatures omit `self`. The source links lead to files in this installation.

[Commands](cli.md) · [Recipe fields](config.md) · [Plugin APIs and returned objects](interfaces.md) · [Package guide](../AGENT.md)

| Topic | Python interfaces |
| --- | --- |
| [Worlds and scenes](worlds.md) | [`Scene`](worlds.md#scene) · [`World`](worlds.md#world) · [`Body`](worlds.md#body) · [`environment`](worlds.md#environment) · [`SceneDiff`](worlds.md#scenediff) · [`scene_schema`](worlds.md#scene_schema) |
| [Physics and actions](physics.md) | [`Actuator`](physics.md#actuator) · [`Collider`](physics.md#collider) |
| [Assets and collision geometry](assets.md) | [`MeshAsset`](assets.md#meshasset) · [`ImportLimits`](assets.md#importlimits) · [`fit_hulls`](assets.md#fit_hulls) · [`static_surface`](assets.md#static_surface) |
| [Rendering and optics](rendering.md) | [`Render`](rendering.md#render) · [`Canvas`](rendering.md#canvas) · [`Layer`](rendering.md#layer) |
| [Observers and motion](observers.md) | [`Observer`](observers.md#observer) · [`Frame`](observers.md#frame) · [`Joint`](observers.md#joint) · [`Drive`](observers.md#drive) · [`Trajectory`](observers.md#trajectory) |
| [Sensing and receptor arrays](sensors.md) | [`Sensor`](sensors.md#sensor) · [`ReceptorArray`](sensors.md#receptorarray) |
| [Timing and delivery](timing.md) | [`ticks`](timing.md#ticks) · [`ReadReceipt`](timing.md#readreceipt) |
| [Execution and devices](execution.md) | [`Session`](execution.md#session) · [`Batch`](execution.md#batch) · [`Devices`](execution.md#devices) · [`SentiaError`](execution.md#sentiaerror) |
| [Ports, arrays and calibration](data.md) | [`Port`](data.md#port) · [`Observation`](data.md#observation) · [`Stream`](data.md#stream) · [`Sample`](data.md#sample) · [`Cursor`](data.md#cursor) · [`RGBFrame`](data.md#rgbframe) · [`rgb_frame`](data.md#rgb_frame) · [`DeviceArray`](data.md#devicearray) |
| [Recording, replay and recovery](recording.md) | [`Recording`](recording.md#recording) |
| [Host inspection and comparisons](inspection.md) | [`inspect_frame`](inspection.md#inspect_frame) · [`inspect_exposure`](inspection.md#inspect_exposure) · [`inspect_views`](inspection.md#inspect_views) · [`inspect_visibility`](inspection.md#inspect_visibility) · [`inspect_observer`](inspection.md#inspect_observer) · [`inspect_receptors`](inspection.md#inspect_receptors) · [`inspect_cues`](inspection.md#inspect_cues) · [`compare_rgb`](inspection.md#compare_rgb) · [`compare_signals`](inspection.md#compare_signals) |
| [Perception plugins and connections](extensions.md) | [`Connector`](extensions.md#connector) · [`connect`](extensions.md#connect) · [`RGBMailbox`](extensions.md#rgbmailbox) |

## Examples

Both scripts run on the CPU with the base package. Paths are relative to this file.

- [Stereo and timing](../examples/stereo.py) reads a delayed pair and prints its clocks.
- [Independent branches](../examples/fork.py) changes one eye command after a shared prefix.
