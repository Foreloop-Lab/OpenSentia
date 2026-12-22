# Ports, clocks and actions

[Home](../README.md) · [Install](INSTALL.md) · [Validation](VALIDATION.md) · [Python API](API.md) · [CLI](CLI.md) · [Fields](CONFIG.md)

## Choose the boundary first

| Object | Owner | Operations |
| --- | --- | --- |
| `World`, `Observer` | Host | Define geometry and mounts. Use `describe(world, device="cpu")` before simulation |
| `Session`, `Batch` | Host | Own physics, scheduling, actions and resources. Use `with` |
| `env.port()` | Agent | Inspect public `calibration` and `actions`, submit with `act` and receive arrivals with `read` |
| `Stream`, `RGBFrame` | Recipient | A group of timed rows or one displayable exposure with selected view order |
| `Recording` | Reader | Verify all streams with `verify()`, index exposures with `rgb_at(end_tick)` and inspect `read_receipts` |
| `inspect_frame`, `inspect_exposure`, `inspect_views` | Host | Check provenance, rerender retained state or query another viewpoint separately |

X right, Y forward, Z up. Use meters, seconds or integer ticks, radians except degrees for field of view. Default stereo is left then right with 0.064 m baseline. Specify width then height. Grouped RGB has sample, view, height, width, channel axes. Rays use pixel centers and optical-axis depth. Check actual export calibration.

`advance(steps=n)` advances physics steps. `advance(frames=n)` and `--frames n` advance n world intervals. Alternatively specify `ms`, `seconds` or `ticks`. Choose exactly one unit and land on a physics boundary. `env.time` measures seconds, `env.tick` integer ticks at 48,000/s.

Observers derive sensory noise unless overridden. Review `seed_report()` and `plan().describe()`. Echo arrival differs from actuation. `Drive.delay` aligns to ticks. `Actuator.delay` and `Actuator.duration` align to physics steps. Use `ms`, `s` or `ticks`.

## Read a port

`env.port(observer=None) -> Port` binds one observer. Read a copy of exported calibration and allowed commands with units. Keep privileged state, future data and diagnostics away from the model.

| API | Contract |
| --- | --- |
| `port.read(since=None)` | Named `Observation` with `.cursor`. Acknowledges returned batches without advancing. Share the result across consumers. Empty is valid |
| `Cursor.offset` | A retained batch position in one live queue. Reacquire after branching or restoring |
| `Stream.values`, `eyes` | Read-only NumPy or device arrays. Grouped images use `[T,V,H,W,C]`. Mono omits V. Follow calibration for other signals |
| `Stream.shape`, `timestamps`, `latest()` | Shape, exposure ends and the last sample from this read. `Sample.eye("left_eye")` keeps the device. See [sample fields](../src/opensentia/docs/data.md#sample) |
| `Stream.timing` | Start, end, processing completion, arrival. `read_tick` records application read. `release_tick` records queue release when available |
| `port.act(**commands)` | Name actions, using scalars, ordered vectors or complete maps such as `port.act(left_eye={"yaw": 0.6, "pitch": 0})`. Submit one group per tick. Returns `None`. Check axes and bounds for `ACTION_LIMIT` or duplicate time for `TIMING_ERROR` |
| `port.oldest_cursor()` | Resume at the earliest retained batch. Check source for `INVALID_CURSOR`. On `CURSOR_EXPIRED` record `witness.missing_batches` before accepting a gap |
| `ReadReceipt(first, stop, tick)` | Nonempty read of batches `[first,stop)` at the indicated tick, possibly across channels. A signal can have several receipts |
| `SentiaError.details` | Locate `field`, check `witness`, use `remedy` and decide from `retriable` |

`mode="stream"` releases acknowledged batches. `mode="buffer"` allows bounded rereads. See [queues](../src/opensentia/sensing/streams.py), [receipts](../src/opensentia/recording.py) and [device leases](MODELS.md).

## Decision cutoffs

With phase zero, 60 Hz, zero processing and 5 ms transmission, the 200 ms exposure at 9,600 arrives at 9,840. Read at 205 ms and distinguish arrival by 200 ms from application reads by then.

<!-- run: 8800 3 False -->
```python
from opensentia import Scene

with Scene.example().run(device="cpu") as env:
    rows = env.advance(ms=205).read()
    rgb = rows.until(9600)["rgb"]
    print(rgb.latest().exposure_end, len(rgb.window("50ms")), bool(rows.until(9600, by="read")))
```

Filtering only inspects this read and retains its cursor. `until` defaults to arrival. High-frequency signals may await a physics boundary for release. Use receipts and [Recording.until](../src/opensentia/docs/recording.md#recordinguntil) for actual application access. There is no interpolation or filling.

## Preflight

`opensentia schema scene --json` provides fields, presets, geometry, constraints and an example. Declare a version and choose `observer` or `observers`. Preserve group order or set `order` explicitly. The host authorizes plugins. Preflight may open resources and devices without running a solver or sampling. Runtime can still fail.

First run `opensentia init flight` in the working directory.

<!-- requires: flight.yaml -->
```python
from opensentia import Scene

options = dict(device="cpu", output="numpy")
scene = Scene.load("flight.yaml")
plan = scene.validate(**options)["plans"]["default"]
with scene.run(**options) as env:
    assert plan["digest"] == env.plan().digest
    print(plan["streams"], plan["signal_resources"])
```

Match devices and inputs before comparing digests. CLI output uses NumPy. Recipes reconstruct initial conditions. A privileged `snapshot()` supports `restore()`. An in-memory `fork()` inherits pending results and plugin history with independent delivery identity. Reset starts over. Batch replacement advances affected generations. Recordings alone cannot restore dynamics.

Read `code`, `field`, `witness`, `remedy` and `retriable` from errors. Correct a negative `observer.delay` and validate again. Choose new output paths. On `BACKPRESSURE` read arrivals before retrying. Use `--help`, shipped `py.typed` and English docstrings.

[Experiments](EXAMPLES.md) · [Control](../examples/feedback.py) · [Timing](../examples/multisensory.py) · [Perception](../examples/perception.py) · [Recipes](CONFIG.md)
