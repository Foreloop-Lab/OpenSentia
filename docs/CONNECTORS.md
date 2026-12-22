# Connector plugins

[Offline connector API](../src/opensentia/docs/interfaces.md#connector-plugins)

`opensentia.connectors` exposes host API `"0.0.1alpha0"`. The host forwards a selected row from an ordinary read to a viewer, device or local process. Slow or disconnected viewers need not block the study. For sampling and encoding use [perception plugins](PLUGINS.md).

## Run a local connector

From the repository root use the CPU package and built-in ball scene.

<!-- repo: flight -->
```python
from opensentia import Connector, Scene, connect


class Monitor(Connector):
    id = "monitor"
    api = "0.0.1alpha0"

    def send(self, packet):
        print(packet.key.stream, packet.timing, packet.numpy().shape)


env = Scene.example().run(device="cpu", output="numpy")
port = env.port()
with connect(Monitor(), calibration=port.calibration, stream="rgb") as link:
    if not link.wait_ready():
        raise RuntimeError(link.error or "Startup timed out")
    env.advance(frames=3)
    signals = port.read()
    cursor = signals.cursor
    accepted = link.publish(signals.get("rgb"))
    if not accepted or not link.flush():
        raise RuntimeError(link.error or "Sample not processed")
print(link.stats())
env.close()
```

Bind `port.calibration`, `batch.calibration_for(i)` or the recording calibration to the corresponding source. `send` gets the last row by default. Choose `index=0` for the first row of this read. Image packets use `[view,height,width,channel]`.

- For sessions pass an already read `Stream` or `rgb_frame(stream)`. Match observer names and source identity.
- For batch use `calibration=batch.calibration_for(2), world=2`. Publish `rows = batch.read()` with `link.publish(rows)` when the required block contains world 2. Avoid reading again.
- Replay via `Recording.rgb_frames()` or `rgb_at(end_tick)`.
- Select and order a synchronous group with `views=("left_eye", "right_eye")`. `packet.key` preserves branch, world, generation, observer, stream, order, provenance and interval. Rebind after fork, restore or reset. See [clocks](OBSERVATION.md).

## Threads, permissions and devices

`open(context)`, `send(packet)` and `close()` run on a dedicated worker. Context provides selected calibration, mounts, clock, mode and granted action access. The core supplies no environment, cursor or network credentials. Use trusted code in process. Isolate untrusted providers.

| Mode | Permission |
| --- | --- |
| `observe` | Forward host-selected deliveries. Poses require `allow_poses=True` |
| `inspect` | Explicit `publish_inspection` can also send bound host views or rerenders |
| `interact` | Grant named actions such as `actions=("left_eye",)`. Request with `context.request_action({"left_eye": [0.2, 0.0]}, key=packet.key)`. Review `take_action()` or call `link.apply_pending(env, max_age_ticks=800)` to check latest key, branch, generation and age before normal bounds and delay |

Read actual inspection geometry in `packet.calibration` and `packet.poses`, ordered by subscription. `context.calibration` describes ordinary delivery. A 100 mm diagnostic pair can differ from the 64 mm source. Inspect `packet.poses.positions_m`. Single-eye subscriptions accept that eye from a full group or selected rerender. Ordinary delivery needs separate pose permission. Declare supported `modes`. Retain enough session inspection history for dynamic extrinsics.

`publish` acknowledges enqueue only. One row can be processing and one pending. New samples can replace pending ones. `max_bytes` defaults to 128 MiB per retained source block. `stats()` reports replacements, rejections, completions and in-flight bytes. Additional plugin references are separate. Oversize, lock contention and closure can reject. On failure inspect `error`. Bound external I/O with timeouts. `flush()` helps shutdown and offline checks but cannot prove remote display.

`packet.numpy()` returns a read-only host array, reading back the selected GPU sample row. `output="dlpack"` allows continuous view ranges from one row on a matching device. Noncontiguous reorderings cannot export directly. Hold references through asynchronous completion. VR uses host pixels.

## Packaging and discovery

Import your subclass directly or declare an entry point in `pyproject.toml`.

```toml
[project.entry-points."opensentia.connectors"]
monitor = "lab_monitor:Monitor"
```

`opensentia connectors list` inspects installed metadata. `opensentia.connectors.load("monitor")` returns the class. `opensentia connectors run monitor ...` explicitly runs its CLI. Duplicate names and incompatible APIs fail. Recipes and recordings cannot select executable code.

## VR monitoring and replay

The general connector has local checks. Validate the device independently with the API string in `Monitor`, a real `opensentia.observer/0.0.1alpha0` calibration with eye order, source and timing, and an actual `opensentia.recording/0.0.1alpha0` recording. The connector release and headset protocol are versioned independently.

The optional `opensentia-vr-connector` and OpenSentia-VR Viewer v2 PC adapter are separate projects. This PowerShell example requires matching installations, adjacent checkouts and a fresh output path.

```powershell
$env:OPENSENTIA_VR_ADAPTER = (Resolve-Path ../OpenSentia-VR).Path
opensentia connectors list
opensentia demo flight --device cpu --frames 7 --out runs/vr-check
opensentia verify runs/vr-check
opensentia connectors run vr replay runs/vr-check --verify-only
```

`--verify-only` checks and indexes locally. Eight exposures give seven delivered pairs and one pending pair. For a live dry run import `Viewer` from `opensentia_vr_connector` and use `Viewer.connect(calibration=port.calibration, dry_run=True)`.

The external adapter targets live monitoring and single-track replay. Fixed parallel symmetric eyes can move with the head. Independently moving or asymmetric eyes cannot be sent as fixed stereo. Mono is an uncalibrated preview. Headset control, free cameras and diagnostics stay outside this connector. See the external project for pairing.
