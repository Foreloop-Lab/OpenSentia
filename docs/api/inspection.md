# Host inspection

[Python API](../API.md)

## inspect_frame

Check a delivered sample's owner, origin and timing. A recording also verifies membership and content at the specified exposure.

<!-- signature -->

```text
inspect_frame(owner, frame) -> dict
```

[`src/opensentia/observations.py`](../../src/opensentia/observations.py)

## inspect_exposure

Rerender a retained exposure. Check the unchanged render before disabling cues one at a time. A current world cannot stand in for missing historical checkpoints.

<!-- signature -->

```text
inspect_exposure(session, exposure_tick, *, disable=()) -> Exposure
```

[`src/opensentia/observations.py`](../../src/opensentia/observations.py)

## inspect_views

Query host viewpoints now or at a retained exposure. Default inspection quality can differ from delivery.

<!-- signature -->

```text
inspect_views(
    session,
    cameras=(None,),
    *,
    render='flat3d',
    exposure_tick=None,
) -> tuple[dict, ...]
```

[`src/opensentia/inspection.py`](../../src/opensentia/inspection.py)

## inspect_visibility

Compare pinhole first hits with isolated geometry per eye to distinguish visible, occluded and out-of-view objects. Indirect cues may remain.

<!-- signature -->

```text
inspect_visibility(
    session,
    name,
    camera=None,
    *,
    collision=False,
    exposure_tick=None,
) -> dict
```

[`src/opensentia/inspection.py`](../../src/opensentia/inspection.py)

## inspect_observer

Read world mounts, joints, optical axes and target projections on the host. Keep them out of ordinary ports.

<!-- signature -->

```text
inspect_observer(session, *, observer=None, target_m=None) -> dict
```

[`src/opensentia/inspection.py`](../../src/opensentia/inspection.py)

## inspect_receptors

Check geometry hits per receptor. Responses may differ from these diagnostics.

<!-- signature -->

```text
inspect_receptors(session, stream, *, observer=None) -> dict
```

[`src/opensentia/inspection.py`](../../src/opensentia/inspection.py)

## inspect_cues

Pair visibility and image differences for one object. Separate delivered data, unmodified rerenders and one-factor controls.

<!-- signature -->

```text
inspect_cues(name, left, right, *, controls=None) -> dict
```

[`src/opensentia/observations.py`](../../src/opensentia/observations.py)

## compare_signals

Compare two reads, identically named streams or recordings. Select `streams=["rgb", "imu"]` and explicitly allow `readback=True` for devices. Recordings pair blocks by release time and rows by exposure end. Different release times yield missing blocks. Check counts, gaps, layout, timing, changed rows, maximum absolute error and first divergence. Compare full calibration and receipts separately. Empty inputs cannot establish equality.

Default comparison is byte-exact. Floats support `atol + rtol * max(abs(a), abs(b))`. A difference alone does not establish its cause.

<!-- signature -->

```text
compare_signals(
    left,
    right,
    *,
    streams: collections.abc.Iterable[str] | None = None,
    atol: float = 0.0,
    rtol: float = 0.0,
    readback: bool = False,
) -> dict
```

[`src/opensentia/comparison.py`](../../src/opensentia/comparison.py)

## compare_rgb

Compare aligned RGB rows, selecting a row explicitly when needed. Hold devices, calibration, times and seeds fixed in paired studies.

<!-- signature -->

```text
compare_rgb(
    left,
    right,
    *,
    left_index=-1,
    right_index=-1,
    difference=False,
) -> dict
```

[`src/opensentia/observations.py`](../../src/opensentia/observations.py)
