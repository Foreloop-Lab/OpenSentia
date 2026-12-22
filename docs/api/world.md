# Worlds and assets

[Python API](../API.md)

## World

Right-handed coordinates with X right, Y forward and Z up. Place bodies with `add` and bind a separate appearance with `add_mesh`. See [physics](../ENVIRONMENT.md).

<!-- signature -->

```text
World(
    preset: str = 'empty',
    backend: str = 'reference',
    gravity: tuple = (0.0, 0.0, -9.81),
    floor_z_m: float | None = 0.0,
    physics_hz: int = 1200,
    frame_hz: int = 60,
    seed: int = 0,
    objects: dict[str, Body] = <factory>,
    background_rgb: tuple = (24, 35, 47),
    light_gain: float = 1.0,
    grid_m: float = 0.25,
    grid_offset_m: tuple = (0.0, 0.0, 0.0),
) -> None
```

`World.visuals` · `World.digest`

[`src/opensentia/worlds/layout.py`](../../src/opensentia/worlds/layout.py)

### `World.add`

`position_m` is the body origin in world meters. Set dimensions in `parameters` and motion type in `mobility`. Return the updated definition.

<!-- signature -->

```text
World.add(name: str, body: Body) -> Self
```

### `World.add_sphere`

Use center and radius in meters. `color` takes an RGB byte triple or `#RRGGBB`.

<!-- signature -->

```text
World.add_sphere(
    name: str,
    *,
    position: tuple[float, float, float],
    radius: float = 0.04,
    color: str | tuple[int, int, int] = (101, 148, 175),
    **options: Unpack[ShapeOptions],
) -> Self
```

### `World.add_box`

Use center and full X, Y and Z lengths. Fixed by default. Moving boxes require MuJoCo.

<!-- signature -->

```text
World.add_box(
    name: str,
    *,
    position: tuple[float, float, float],
    size: tuple[float, float, float] = (0.12, 0.12, 0.12),
    color: str | tuple[int, int, int] = (101, 148, 175),
    **options: Unpack[ShapeOptions],
) -> Self
```

### `World.add_capsule`

Use center, radius and straight length between the hemispheres. Requires MuJoCo.

<!-- signature -->

```text
World.add_capsule(
    name: str,
    *,
    position: tuple[float, float, float],
    radius: float = 0.03,
    shaft: float = 0.1,
    color: str | tuple[int, int, int] = (101, 148, 175),
    **options: Unpack[ShapeOptions],
) -> Self
```

### `World.add_mesh`

Bind appearance and collision proxies independently. Empty `collision` gives no basis for inferring contact from appearance. Inspect scale and mass sources on the host.

<!-- signature -->

```text
World.add_mesh(
    name: str,
    asset,
    position: tuple[float, float, float],
    *,
    collision=(),
    inertia_from_mesh: bool = False,
    **options: Unpack[ShapeOptions],
) -> Self
```

### `World.change`

<!-- signature -->

```text
World.change(name, **fields) -> Self
```

### `World.load`

<!-- signature -->

```text
World.load(path, *, assets=()) -> Self
```

### `World.parse`

<!-- signature -->

```text
World.parse(data, *, assets=()) -> Self
```

### `World.to_dict`

<!-- signature -->

```text
World.to_dict() -> dict
```

### `World.build`

<!-- signature -->

```text
World.build() -> Engine
```

## environment

Build a named world. Check backend geometry and contact support first.

<!-- signature -->

```text
environment(name, *, backend=None, seed=0) -> World
```

[`src/opensentia/worlds/layout.py`](../../src/opensentia/worlds/layout.py)

## Body

Specify position at the body origin. Mass, center of mass, inertia and visual center are distinct. See [reference points](../ENVIRONMENT.md).

<!-- signature -->

```text
Body(
    kind: str,
    position_m: tuple,
    parameters: dict = <factory>,
    angles_rad: tuple = (0.0, 0.0, 0.0),
    velocity_m_s: tuple = (0.0, 0.0, 0.0),
    angular_rad_s: tuple = (0.0, 0.0, 0.0),
    mobility: str = '',
    density_kg_m3: float = 600.0,
    rgb: tuple = (101, 148, 175),
    profile: str = 'hard',
    friction: tuple = (0.7, 0.005, 0.0001),
    contact: bool = True,
    visible: bool = True,
    joint_position: float = 0.0,
    joint_speed: float = 0.0,
    seed: int = 0,
    roughness: float | None = None,
    colliders: tuple = (),
    visual_id: str | None = None,
    mass_kg: float | None = None,
    center_of_mass_m: tuple | None = None,
    inertia_kg_m2: tuple | None = None,
    inertia_from_mesh: bool = False,
) -> None
```

`Body.has_inertial_override`

[`src/opensentia/worlds/layout.py`](../../src/opensentia/worlds/layout.py)

## MeshAsset

Load reusable local meshes. `manifest` describes provenance and resources. `digest` verifies restoration. See [import](../ENVIRONMENT.md).

<!-- signature -->

`MeshAsset.digest` · `MeshAsset.manifest` · `MeshAsset.vertices` · `MeshAsset.animated`

[`src/opensentia/geometry/visuals.py`](../../src/opensentia/geometry/visuals.py)

### `MeshAsset.parts_at`

<!-- signature -->

```text
MeshAsset.parts_at(time_s)
```

### `MeshAsset.mass_properties`

<!-- signature -->

```text
MeshAsset.mass_properties(*, mass_kg=None, density_kg_m3=600.0)
```

### `MeshAsset.surfaces`

<!-- signature -->

```text
MeshAsset.surfaces(anchor, time_s)
```

### `MeshAsset.load`

Load geometry with source, up axis, origin and scale. Check limits and manifest first. See [assets](../ENVIRONMENT.md).

<!-- signature -->

```text
MeshAsset.load(
    path,
    *,
    source='Local file',
    license_name='Unspecified - local use',
    scale=1.0,
    up=None,
    origin='center',
    limits=None,
    filter_override=None,
)
```

## ImportLimits

Budget bytes, texture dimensions, pixels and triangles for one import.

<!-- signature -->

```text
ImportLimits(
    bytes: int = 134217728,
    texture_edge: int = 8192,
    pixels: int = 67108864,
    triangles: int = 250000,
) -> None
```

[`src/opensentia/geometry/resources.py`](../../src/opensentia/geometry/resources.py)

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

[`src/opensentia/geometry/collision.py`](../../src/opensentia/geometry/collision.py)

### `Collider.append`

<!-- signature -->

```text
Collider.append(asset)
```

### `Collider.capsule`

<!-- signature -->

```text
Collider.capsule(start, end, radius)
```

## fit_hulls

Generate segmented convex proxies. Check concavities and actual contacts independently.

<!-- signature -->

```text
fit_hulls(asset, segments=1, *, adaptive=True) -> tuple[Collider, ...]
```

[`src/opensentia/geometry/collision.py`](../../src/opensentia/geometry/collision.py)

## static_surface

Decompose a surface into fixed collision shapes using a thickness in meters. For static geometry.

<!-- signature -->

```text
static_surface(asset, *, thickness_m) -> tuple[Collider, ...]
```

[`src/opensentia/geometry/collision.py`](../../src/opensentia/geometry/collision.py)

## Canvas

Layered 2D canvas with selectable colors and device. Monocular planar output lacks stereo depth.

<!-- signature -->

```text
Canvas(
    size_px: tuple = (192, 108),
    span_m: float = 3.2,
    background: tuple = (16, 29, 44),
) -> None
```

[`src/opensentia/rendering/canvas.py`](../../src/opensentia/rendering/canvas.py)

### `Canvas.draw`

<!-- signature -->

```text
Canvas.draw(layers, profile='color2d', *, device='auto', output='numpy')
```

## Layer

Planar shape and color. Layer order determines occlusion. Coordinates use meters.

<!-- signature -->

```text
Layer(
    kind: str,
    points: tuple,
    height: int,
    rgb: tuple,
    radius_m: float = 0,
    ink: bool = True,
) -> None
```

[`src/opensentia/rendering/canvas.py`](../../src/opensentia/rendering/canvas.py)

### `Layer.inside`

<!-- signature -->

```text
Layer.inside(x, y)
```
