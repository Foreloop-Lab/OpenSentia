# Scene recipes

[CLI](CLI.md) · [Python](API.md) · [Loader](../src/opensentia/scene.py) · [Schema](../src/opensentia/schema.py)

## Minimal experiment

Save as `ball.yaml` and run `opensentia validate ball.yaml --device cpu`. JSON also works. Match the version from `opensentia schema scene --json`.

```yaml
schema: opensentia.scene/0.0.1alpha0
world:
  backend: reference
  gravity: [0, 0, 0]
objects:
  ball:
    kind: sphere
    position_m: [0, 1, 1.1]
    parameters: {radius_m: 0.08}
observer:
  preset: stereo
  resolution: [96, 64]
  frequency: 60
  delay: 5ms
render: flat3d
```

## Top-level keys

| Key | Usage |
| --- | --- |
| `schema` | Use the exact supported version |
| `world` | `reference` is the default even with optional packages installed. `mujoco` requires the physics extra |
| `objects` | Map names to `kind`, `position_m` and optional parameters. See `shapes` and `reference_shapes` in `schema scene` |
| `assets` | Local `path` below the recipe directory, `limits`, `scale`, `up` and `origin`. Use `asset` in place of `kind` and specify `collision` separately. See [bridge](../examples/bridge.yaml) |
| `observer` | Defaults to stereo. Choose `mono`, `stereo`, `head_eyes` or `compound`. Specify width then height. Default height 1.1 m, stereo baseline 0.064 m |
| `observers` | Named mapping exclusive with `observer`. Graphs have `frames` and `sensors` with optional `order` and `flow`. Synchronous cameras share layout and clock, using explicit or declaration order |
| `actuators` | Map commands to bodies and limits, grouped by observer when needed. Rigid bodies require `duration` with optional `delay`. Joints use `drive.delay`. Use `10ms`, `0.01s` or `480ticks` |
| `render` | Profile name or overrides with `profile`. Check effective sampling and device. Compound receptors cannot use path tracing. See [rendering](ENVIRONMENT.md) |

Align `physics_hz`, `frame_hz` and sensor `frequency` to 48,000 ticks/s. Phase must be below the period. Choose either `focal_px` or field of view. Each dimension is 32–4,096 px per eye, subject to device, layers and samples. Only the host authorizes plugin execution.

## Correct a failed validation

In a fresh directory run `opensentia init flight` and change `observer.delay` from `5ms` to −1. Run `opensentia validate flight.yaml --device cpu --json`. Expect exit 2, `field` naming `observer.delay` and `witness.actual` of −1. Correct it to `1040ticks` and run the following.

```bash
opensentia validate flight.yaml --device cpu --json
opensentia run flight.yaml --device cpu --frames 35 --out custom --json
opensentia verify custom --json
```

Expect `checks.simulated_steps` of 0, matching `plans.default.digest` and `plan_digest`, 34 arrived pairs, 2 in transit and `dropped_batches` of 0. Adding both `observer` and `observers` must fail.

[Automation](../tools/agent_example.py) uses the current interpreter in an empty directory. Research assistants may inspect host reports with authorization. Experimental agents receive only their port's authorized inputs.

[Installed field dictionary](../src/opensentia/docs/config.md) · [Rendering](../src/opensentia/docs/rendering.md)
