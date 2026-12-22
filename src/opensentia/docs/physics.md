# Physics and actions

[Index](INDEX.md)

Reference physics supports a limited set of shapes and world-space forces. The `physics` extra adds MuJoCo contacts, joint effort and torque. MuJoCo Warp uses the `batch` extra and a compatible GPU. A visual mesh and its collision proxy can differ. A body's local origin, visual bounds center and center of mass can all be distinct.

Linear motion is in m/s. Initial angular velocity is body-local in rad/s. World-space force and torque have units N and N·m. Joint force acts along the declared translation or rotation axis. Actuator duration and delay are exact multiples of a physics step. Observer drives use tick-based delays.

[Body](worlds.md#body) · [Hulls and mass](assets.md) · [Commands](data.md#portact) · [Host diagnostics](interfaces.md#host-diagnostics)

## Actuator

Body actuator. Apply world force in N or torque in N·m through an authorized port. Positive `duration` is required. Optional `delay` and duration must be exact multiples of the physics step.

<!-- signature -->

```text
Actuator(
    body: str,
    kind: str,
    limit: float,
    duration: str,
    delay: str = '0ms',
) -> None
```

[`sensing/actions.py`](../sensing/actions.py)

### `Actuator.validate`

<!-- signature -->

Check the target body, backend and whole-step duration and delay without scheduling an action.

```text
Actuator.validate(world)
```

### `Actuator.prepare`

<!-- signature -->

Validate the SI magnitude and return echo components for a joint effort or world-space vector.

```text
Actuator.prepare(value)
```

## Collider

Declare a collision proxy in local body coordinates with dimensions and center in meters. Check coverage by host overlay.

<!-- signature -->

```text
Collider(
    kind: str,
    size: tuple = (),
    center: tuple = (0.0, 0.0, 0.0),
    angles_rad: tuple = (0.0, 0.0, 0.0),
    vertices: tuple = (),
) -> None
```

[`geometry/collision.py`](../geometry/collision.py)

### `Collider.append`

<!-- signature -->

Append this local shape and pose to a compound collision asset in place.

```text
Collider.append(asset)
```

### `Collider.capsule`

<!-- signature -->

Create a capsule from two distinct end-cap centers and a radius, in body-local metres.

```text
Collider.capsule(start, end, radius)
```
