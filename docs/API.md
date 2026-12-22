# Python API

Import these objects from `opensentia`. Each link leads to signatures, methods and implementation. Signatures omit `self`. `Unpack` lists named options. The wheel includes type information.

[Read](api/signals.md#portread) · [Act](api/signals.md#portact) · [Stereo](api/observers.md#observerstereo) · [Timing](REFERENCE.md) · [Errors](api/recipes.md#sentiaerror)

## From definition to execution

<!-- run: (120, 160, 3) 4240 4800 -->
```python
import opensentia as sentia

world = sentia.World(gravity=(0, 0, 0))
world.add_sphere("ball", position=(0, 1, 1.1), radius=0.08, color="#E8A23C")
eyes = sentia.Observer.head_eyes(resolution=(160, 120), baseline=0.064, frequency=60)
scene = sentia.Scene(world, eyes, render=sentia.Render("lit3d"))
scene.observer.configure(delay="5ms")
scene.render.shadows = False
scene.save("ball.yaml")
scene = sentia.Scene.load("ball.yaml")
plan = scene.validate(device="cpu")
with scene.run(device="cpu") as env:
    port = env.port()
    port.act(left_eye={"yaw": 0.6, "pitch": 0})
    env.advance(ms=100)
    sample = port.read()["rgb"].latest()
    print(sample.eye("left_eye").shape, sample.arrival, sample.read_time)
```

Edit `Scene`, then use `run` for one session or `batch` for GPU worlds. Validation and execution accept the same devices. `save` writes definitions to new files. Resume with `snapshot` and `restore`.

Positions, dimensions, observer parameters and actions accept correctly shaped NumPy arrays and numeric scalars, e.g. `port.act(left_eye={"yaw": np.float32(0.6), "pitch": 0})`. Batch actions have one row per selected world. Integer fields require integers. Numeric inputs reject booleans, nonfinite values, object arrays and invalid shapes. GPU tensors are never implicitly read back.

## Sessions and parallel worlds

[`Session`](api/runtime.md#session) · [`Batch`](api/runtime.md#batch)

## Ports and signals

[`Port`](api/signals.md#port) · [`Observation`](api/signals.md#observation) · [`Sample`](api/signals.md#sample) · [`Cursor`](api/signals.md#cursor) · [`Stream`](api/signals.md#stream) · [`RGBFrame`](api/signals.md#rgbframe) · [`rgb_frame`](api/signals.md#rgb_frame) · [`DeviceArray`](api/signals.md#devicearray)

## Observers and sensors

[`Observer`](api/observers.md#observer) · [`Frame`](api/observers.md#frame) · [`Joint`](api/observers.md#joint) · [`Drive`](api/observers.md#drive) · [`Trajectory`](api/observers.md#trajectory) · [`Sensor`](api/observers.md#sensor) · [`ReceptorArray`](api/observers.md#receptorarray) · [`Actuator`](api/observers.md#actuator)

## Worlds and assets

[`World`](api/world.md#world) · [`environment`](api/world.md#environment) · [`Body`](api/world.md#body) · [`MeshAsset`](api/world.md#meshasset) · [`ImportLimits`](api/world.md#importlimits) · [`Collider`](api/world.md#collider) · [`fit_hulls`](api/world.md#fit_hulls) · [`static_surface`](api/world.md#static_surface) · [`Canvas`](api/world.md#canvas) · [`Layer`](api/world.md#layer)

## Recording and connections

[`Recording`](api/recording.md#recording) · [`ReadReceipt`](api/recording.md#readreceipt) · [`RGBMailbox`](api/recording.md#rgbmailbox) · [`Connector`](api/recording.md#connector) · [`connect`](api/recording.md#connect)

## Host inspection

[`inspect_frame`](api/inspection.md#inspect_frame) · [`inspect_exposure`](api/inspection.md#inspect_exposure) · [`inspect_views`](api/inspection.md#inspect_views) · [`inspect_visibility`](api/inspection.md#inspect_visibility) · [`inspect_observer`](api/inspection.md#inspect_observer) · [`inspect_receptors`](api/inspection.md#inspect_receptors) · [`inspect_cues`](api/inspection.md#inspect_cues) · [`compare_rgb`](api/inspection.md#compare_rgb) · [`compare_signals`](api/inspection.md#compare_signals)

## Recipes and errors

[`Scene`](api/recipes.md#scene) · [`SceneDiff`](api/recipes.md#scenediff) · [`Render`](api/recipes.md#render) · [`Devices`](api/recipes.md#devices) · [`ticks`](api/recipes.md#ticks) · [`scene_schema`](api/recipes.md#scene_schema) · [`SentiaError`](api/recipes.md#sentiaerror)
