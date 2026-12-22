# Stereo replay and live monitoring

Read the port once. Forward RGB from that read or inspect a recording by exposure. OpenSentia supplies pixels, calibration, timing and identity. The separate VR viewer handles adaptation, pairing, transport, projection and interaction. No headset SDK is required by the core.

## Verify a stereo pair

Install the [base package](INSTALL.md) in an isolated environment and choose a fresh output directory.

```powershell
opensentia demo flight --device cpu --frames 7 --out runs/observer-check
opensentia verify runs/observer-check
opensentia replay runs/observer-check --end-tick 800 --out runs/observer-check/pair.png
```

At 48,000 ticks/s with 240 ticks of delay, exposure two ends at 800, arrives at 1,040 and is read at 1,600. PNG joins raw eyes horizontally. Missing exposures raise an error. `--index 1` selects by delivery order.

<!-- requires: observer-check -->
```python
from opensentia import Recording

capture = Recording("runs/observer-check/signals.osr")
print(capture.verify(index_rgb=True))
frame = capture.rgb_at(800)
print(frame.key, frame.eyes, frame.timing, frame.read_tick)
pixels = frame.numpy()
```

- `verify()` streams the whole file. `index_rgb=True` stores locations for random access without loading all images.
- `frame.timing` holds start, end, processing and arrival. Distinguish `release_tick` from `read_tick`. The application may read later.
- `opensentia.recording/0.0.1alpha0` preserves stream order per block. `inspect_frame(recording, frame)` checks membership, four clock columns and selected pixels. External read times can differ. Nonempty reads enter the digest chain. `capture.read_receipts` retains repeated reads over zero-based half-open batch intervals including other streams. The indexed `read_tick` is the first recorded read, if any. Public metadata queries are isolated.
- Iterating `for tick, streams in capture` replays releases. To select read frames check `frame.read_tick is not None` in `capture.rgb_frames()`. Receipts cannot establish inference, network arrival or display. Record these separately and align clock domains.

## Select views for VR

<!-- requires: observer-check -->
```python
from opensentia import Recording

recording = Recording("runs/observer-check/signals.osr", stream="rgb")
source = recording.rgb_at(800)
pair = source.select("left_eye", "right_eye")
print(pair.key, pair.numpy().shape)
```

Use `port.read()`, `batch.read()` or `Recording` as the source. Never substitute a diagnostic render. `rgb_frame(stream)` also supports `select`. Keeping the whole group in order allows reuse. Selecting or reordering views can involve copies.

Per-eye intrinsics are `fx, fy, cx, cy`. Independent eye rotations invalidate a fixed extrinsic assumption. Select `env.camera("rgb", observer="a")` on the host, then use `inspect_views(track, exposure_tick=source)` for poses at exposure end. Ordinary recordings omit per-frame world coordinates. Use a fixed parallel pair with an [external connector](CONNECTORS.md). Asynchronous and compound views cannot serve as a synchronized stereo pair.

## Live handoff

Prefer `connect(...)`. If you already have a worker thread, use a mailbox.

<!-- illustration: mailbox callbacks -->
```python
from opensentia import RGBMailbox, rgb_frame

mailbox = RGBMailbox(max_bytes=96 << 20)


def advance(env):
    env.advance(frames=1)
    streams = env.read()
    cursor = streams.cursor
    if "rgb" in streams:
        mailbox.offer(rgb_frame(streams["rgb"]))
    return streams, cursor


def preview_once():
    frame = mailbox.take()
    if frame is not None:
        return frame.key, frame.timing, frame.read_tick, frame.numpy()
```

`offer()` hands off a reference without waiting for display, encoding or network. Use one producer, one consumer and one pending slot. `rgb_frame` defaults to the last exposure, or select `index`. `replaced` counts pending overwrites. `rejected` counts contention, oversize and closure. Neither counts unselected frames. Call `close()`. Use recording for lossless replay.

Retained device references keep allocations alive. Budget the full source array and separately account for items taken by the consumer. `frame.numpy()` incurs device readback.

## Resolution and limits

`Observer.stereo(resolution=(width, height))` accepts 32–4,096 pixels per dimension per eye. See `render.backends.wgpu.image_limits` in `opensentia doctor --json` and `env.camera("rgb").frame_resources`. Check worlds, views, supersampling, layers, RGB and diagnostic buffers and binding limits. CPU estimates host memory. Mitsuba also checks samples per tile. `FRAME_LIMIT` reports the resource, amount and limit without reducing quality.

These estimates cover major image allocations only. A Windows Vulkan heap size is a physical ceiling. Drivers, processes and additional resources reduce available capacity.

## Image provenance and indirect cues

| Source | Call | Time |
| --- | --- | --- |
| `delivered` | `inspect_frame(env, frame)` or `inspect_frame(recording, frame)` | Actual delivery, including original exposure and read timing |
| `rerender` | `inspect_exposure(env, frame)` | Controlled reconstruction from retained exposure state |
| `host_view` | `inspect_views` or `inspect_visibility` | Current or explicitly selected retained time |

Inspect `calibration` and `render_reference` for effective optics, profile, backend and related configuration. Distinguish current check time from original sampling. For two sessions with `inspection_capacity`, retain both delivered samples and select corresponding eyes.

<!-- requires: paired sessions -->
```python
from opensentia import inspect_cues, rgb_frame

a = rgb_frame(streams_a["rgb"])
b = rgb_frame(streams_b["rgb"])
report = inspect_cues("ball", (env_a, a), (env_b, b))
print(report["visibility"], report["delivered"]["eyes"])
print(report["replay_verified"], report["controls"])
```

Review `visibility` for direct pinhole area and `delivered` for actual per-eye byte differences. Both unmodified rerenders must match bytes and exposure intervals before a common enabled cue is disabled. `REPLAY_MISMATCH` skips the control. Use `controls=["shadows"]` for one cue. Check world, movements and viewpoints independently.

Controls include `shadows`, `environment_reflection`, `screen_reflection`, `screen_occlusion`, `auto_exposure` and `history`. The last removes previous temporal blending while retaining current jitter. Disabling `temporal_aa` via `inspect_exposure` removes jitter too. Single-frame controls reuse the original history and cannot isolate a unique cause. Rerun both sequences from matching initial states for long-term effects.

## Identity and calibration

- `frame.key` identifies branch, world, generation, local exposure, ordered eyes, observer, stream and source. For `rows = batch.read()` select the actual world in `rgb_frame`. Use `batch.calibration_for(i)` when mounts differ.
- Align time origins, intervals, physical eyes, projection and sampling. Sequence indices and nearby times alone are insufficient. Only the host can rerender from retained checkpoints.
- Send selected pixels, necessary calibration and authorized identifiers only. Avoid serializing whole frames, sessions, ports, recordings or privileged renders. Offline images cannot reveal new viewpoints. See [environment](ENVIRONMENT.md).
