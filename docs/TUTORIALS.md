# Hands-on tutorials

[Documentation](README.md) · [Installation](INSTALL.md) · [Python](API.md)

Save each standalone snippet as `lesson.py` and run `python lesson.py`. Use the base CPU package except for the optional asset exercise and lesson 10. Start lesson 7 in an empty directory. One second contains 48,000 ticks.

## 01 First frame

Expect `(1, 2, 48, 64, 3)` for the first stereo pair delivered at tick zero.

<!-- run: (1, 2, 48, 64, 3) -->
```python
from opensentia import Observer, Scene, World

world = World(backend="reference").add_sphere("ball", position=(0, 1, 1.1))
with Scene(world, Observer.stereo(resolution=(64, 48))).run(device="cpu") as env:
    port = env.port()
    rows = port.read()
    cursor = rows.cursor
    print(rows["rgb"].shape)
    assert not port.read()
```

Try `(96, 64)`. A second default read is empty because the first acknowledged this batch. See [port semantics](REFERENCE.md).

## 02 Occlusion and appearance

Expect `[0, 0]`. Add a green occluder and inspect ball visibility from a host camera.

<!-- run: [0, 0] -->
```python
from opensentia import Observer, Scene, World, inspect_visibility

world = World(backend="reference").add_sphere("ball", position=(0, 1, 1.1))
world.add_box("screen", position=(0, 0.6, 1.1), size=(0.24, 0.01, 0.28))
style = dict(profile="pbr", materials={"screen": {"base_color": [40, 120, 80]}})
with Scene(world, Observer.stereo(resolution=(64, 48)), render=style).run(
    device="cpu"
) as env:
    print(
        [eye["visible_pixels"] for eye in inspect_visibility(env, "ball")["eyes"]]
    )
```

Move the panel to X = `0.15`. Direct visibility measures geometry. Shadows and other indirect cues may remain. Keep host diagnostics out of model inputs.

**Optional asset exercise.** Run at the repository root. Import a bridge with local materials. Expect a positive count. Its fixed appearance has no collision shape. Add a [proxy](ENVIRONMENT.md) for contacts.

<!-- repo: asset -->
```python
from opensentia import MeshAsset, World

bridge = MeshAsset.load("examples/assets/bridge.obj")
world = World(backend="mujoco")
world.add_mesh("gate", bridge, (0, 1, 1.1), mobility="fixed", contact=False)
print(bridge.manifest["triangles"])
```

See [mesh assets](../src/opensentia/docs/assets.md#meshasset).

## 03 Eye order

Compare mono `(1, 48, 64, 3)` and stereo `(1, 2, 48, 64, 3)`. Check names and shapes.

<!-- run: ('left_eye', 'right_eye') (1, 2, 48, 64, 3) -->
```python
from opensentia import Observer, Scene, World

for make in (Observer.mono, Observer.stereo):
    with Scene(World(backend="reference"), make(resolution=(64, 48))).run(
        device="cpu"
    ) as env:
        rgb = env.port().read()["rgb"]
        print(rgb.eyes, rgb.values.shape)
```

Change width and height independently. Configuration uses width and height, arrays use rows and columns. Mono omits the eye axis. For multiple views use `eyes` and keep time separate. See [observers](OBSERVERS.md).

## 04 Delay

Expect the same zero exposure to arrive at 240 and 1,040 ticks and be read at 800 and 1,600 when polling once per frame. The inputs match.

<!-- run: 1040 1600 -->
```python
from opensentia import Observer, Scene, World, ticks

samples = []
for delay in (240, 1040):
    rig = Observer.stereo(resolution=(64, 48), delay=ticks(delay))
    with Scene(World(backend="reference"), rig).run(device="cpu") as env:
        port = env.port()
        assert not port.read()
        for _ in range(2):
            env.advance(frames=1)
            rows = port.read()
            if "rgb" in rows:
                rgb = rows["rgb"]
                print(int(rgb.timing[0, 3]), rgb.read_tick)
                samples.append(rgb.values[0].tobytes())
                break
assert len(samples) == 2 and samples[0] == samples[1]
```

240 ticks equals 5 ms and 1,040 is about 21.67 ms. Set the second delay to 800 to test the inclusive boundary. Application read time depends on polling.

![Host view, delivered stereo and timeline](assets/observation.png)

This [separate head motion example](../tools/illustrate.py) uses a privileged side view and nearest-neighbor enlargement of actual deliveries. Exposure ended at 8,800, arrival was 9,040 and read time was 9,600. See [timing](REFERENCE.md).

## 05 Change one action

Expect `[True, False]` for a left-eye turn and `[True, True]` for head rotation and lateral movement. Start each from rest with the same X and yaw axes.

<!-- run: [True, False] -->
```python
from opensentia import Joint, Observer, Scene, World

world = World(backend="reference", gravity=(0, 0, 0))
world.add_sphere("ball", position=(0, 1, 1.1))
eyes = Observer.head_eyes(resolution=(96, 64), joint=Joint(("x", "yaw"), 1))
for command in ({"left_eye": [0.6, 0]}, {"head": [0, 0.6]}, {"head": [0.3, 0]}):
    with Scene(world, eyes).run(device="cpu") as env:
        port = env.port()
        before = port.read()["rgb"].values[-1]
        port.act(**command)
        env.advance(frames=6)
        after = port.read()["rgb"].values[-1]
        print((before != after).any(axis=(1, 2, 3)).tolist())
```

Move left. Follow `port.actions` for axis order. Translation uses m/s and rotation rad/s. Echo confirms acceptance only. See [joints](../src/opensentia/docs/observers.md#joint).

## 06 Three clocks

Expect an echo at 0, the first visual arrival at 240 and inertial arrival at 440. Read the command copy first and then advance one interval.

<!-- run: rgb 240 800 -->
```python
from opensentia import Joint, Observer, Scene, World

eyes = Observer.stereo(
    resolution=(64, 48), joint=Joint.rotation(("yaw",)), delay="5ms"
)
eyes.add_imu("imu", parent="head", frequency=120, delay="40ticks")
eyes.add_echo("copy", "head")
with Scene(World(backend="reference"), eyes).run(device="cpu") as env:
    port = env.port()
    port.act(head={"yaw": 0.2})
    for _ in range(2):
        rows = port.read()
        for key, stream in rows.items():
            print(key, int(stream.timing[0, 3]), stream.read_tick)
        env.advance(frames=1)
```

Set visual delay to 1,040 and read again. Align by timing columns. One read may span several exposures. See [multiple observers](../examples/multisensory.py).

## 07 Check a recording

Expect `(800, 800, 800, 1040) 1600`. Locate an exposure and check its receipt.

<!-- run: (800, 800, 800, 1040) 1600 -->
```python
from opensentia import Observer, Recording, Scene, World

eyes = Observer.stereo(resolution=(64, 48), delay="5ms")
with Scene(World(backend="reference"), eyes).run(device="cpu") as env:
    with env.record("trace.osr"):
        for _ in range(2):
            env.advance(frames=1)
            env.port().read()
record = Recording("trace.osr")
assert record.verify()["integrity"]
frame = record.rgb_at(800)
print(frame.timing, frame.read_tick)
print([(r.first, r.stop, r.tick) for r in record.read_receipts])
```

Try `rgb_at(0)`. Arrival 1,040 is not an exposure key. Rerun in a fresh directory. Receipt batch intervals are half-open. See [recording](../src/opensentia/docs/recording.md#recording).

## 08 Fork

Expect `True`. Branch identical state with different actions.

<!-- run: True -->
```python
from opensentia import Observer, Scene, World

world = World(backend="reference", gravity=(0, 0, 0)).add_sphere(
    "ball", position=(0, 1, 1.1)
)
with Scene(world, Observer.head_eyes(resolution=(96, 64))).run(
    device="cpu"
) as base:
    base.read()
    with base.fork() as other:
        other.port().act(left_eye={"yaw": 0.6, "pitch": 0.0})
        a = base.advance(frames=6).read()["rgb"]
        b = other.advance(frames=6).read()["rgb"]
        assert (a.timing == b.timing).all()
        print(bool((a.values[-1, 0] != b.values[-1, 0]).any()))
```

Without the action expect `False`. Cursors belong to one queue. [Same-now](EXAMPLES.md#same-now) starts with different positions and velocities and compares a later crossing. See [recovery](ENVIRONMENT.md).

## 09 External control

Expect `800 -0.409` through `9600 -0.274`. Run the [full controller](MODELS.md#left-eye-only) in an empty directory. Reduce gain and check steering. Avoid resubmitting at the same tick after an empty read.

## 10 Reset one row

Requires `batch` and a compatible GPU. Expect `(800, 2400) (1, 0)`. Reset row zero of two shared-topology worlds.

<!-- hardware: cuda -->
```python
from opensentia import Observer, Scene, World

world = World(backend="mujoco").add_sphere("ball", position=(0, 1, 1.1))
with Scene(world, Observer.stereo(resolution=(96, 64))).batch(
    2, output="device"
) as env:
    list(env.advance(frames=2).drain())
    env.reset(worlds=[0])
    list(env.advance(frames=1).drain())
    print(env.world_ticks, env.generations)
```

Reset row one instead. Reading a single row leaves the others queued. See [batch behavior](ENVIRONMENT.md).

## 11 Export and restore a plugin

Expect `['negative'] (1, 2, 48, 64, 3)`. Deliver only inverted images and compare the next batch after restoration. Save the script to verify the implementation.

<!-- run: ['negative'] (1, 2, 48, 64, 3) -->
```python
from opensentia import Observer, Scene, Session, World
from opensentia.plugins import processor


@processor("lab.invert")
def invert(image):
    return 255 - image


world = World(backend="reference").add_sphere("ball", position=(0, 1, 1.1))
eyes = Observer.stereo(resolution=(64, 48))
eyes.use(invert, target="rgb", name="negative")
with Scene(world, eyes).run(device="cpu") as env:
    signals = env.port().read()
    print(list(signals), signals["negative"].values.shape)
    assert set(signals) == {"negative"}
    with Session.restore(env.snapshot(), plugins=[invert]) as restored:
        a = env.advance(frames=1).read()["negative"]
        b = restored.advance(frames=1).read()["negative"]
        assert a.values.tobytes() == b.values.tobytes()
```

Rename the output and its lookup to `inverted`. This transforms sRGB codes only. Restore needs the same trusted implementation. Channel-count changes require an `Encoder` layout. See [perception](PLUGINS.md) and [external connections](CONNECTORS.md).
