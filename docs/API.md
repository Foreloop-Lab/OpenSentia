# Python API

The [offline API index](../src/opensentia/docs/INDEX.md) covers all top-level exports, plugin interfaces and returned objects. Signatures omit `self`. The wheel includes type information and the same Markdown files. `opensentia docs --path` prints their directory.

[Read](../src/opensentia/docs/data.md#portread) · [Act](../src/opensentia/docs/data.md#portact) · [Stereo](../src/opensentia/docs/observers.md#observerstereo) · [Timing](REFERENCE.md) · [Errors](../src/opensentia/docs/execution.md#sentiaerror)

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

[Public interfaces by topic](../src/opensentia/docs/INDEX.md) · [Extension interfaces](../src/opensentia/docs/interfaces.md)
