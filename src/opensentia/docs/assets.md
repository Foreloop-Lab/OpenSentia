# Assets and collision geometry

[Index](INDEX.md)

Local glTF, GLB and OBJ/MTL files can supply geometry, materials and textures. Import resolves relative resources within the asset directory. Source units, up axis and origin determine the normalized placement. `MeshAsset.manifest` contains attribution, import parameters, channel names and a digest. File imports and volume integration run on the host.

[World.add_mesh](worlds.md#worldadd_mesh) accepts an appearance and separate collision geometry. Animated tracks require Session. The Batch path shares rigid geometry across worlds. [Collision primitives](physics.md#collider) use body-local coordinates.

## MeshAsset

Load reusable local meshes. `manifest` describes provenance and resources. `digest` verifies restoration.

<!-- signature -->

- `MeshAsset.digest` — Content identity of the normalized asset and its import settings.
- `MeshAsset.manifest` — Return an independent copy of the source, license, import metadata and digest.
- `MeshAsset.vertices` — Return concatenated rest vertices in local metres.
- `MeshAsset.animated` — Whether the asset has a time-dependent scene representation.

[`geometry/visuals.py`](../geometry/visuals.py)

### `MeshAsset.parts_at`

<!-- signature -->

Share immutable meshes and pixel storage, detach editable material metadata.

```text
MeshAsset.parts_at(time_s)
```

### `MeshAsset.mass_properties`

<!-- signature -->

Return volume (m³), density (kg/m³), mass (kg), local center (m) and central inertia (kg·m²).

The static mesh must be closed and consistently wound. Integration assumes
uniform density and disjoint solids without self-intersections. An explicit
mass sets the density. This query leaves the dynamics unchanged.

```text
MeshAsset.mass_properties(*, mass_kg=None, density_kg_m3=600.0)
```

### `MeshAsset.surfaces`

<!-- signature -->

Yield mesh and detached material pairs at time_s in seconds, placed at the anchor pose.

```text
MeshAsset.surfaces(anchor, time_s)
```

### `MeshAsset.load`

Load geometry with source, up axis, origin and scale. Check limits and manifest first.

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

[`geometry/resources.py`](../geometry/resources.py)

## fit_hulls

Generate segmented convex proxies. Check concavities and actual contacts independently.

<!-- signature -->

```text
fit_hulls(asset, segments=1, *, adaptive=True) -> tuple[Collider, ...]
```

[`geometry/collision.py`](../geometry/collision.py)

## static_surface

Decompose a surface into fixed collision shapes using a thickness in meters. For static geometry.

<!-- signature -->

```text
static_surface(asset, *, thickness_m) -> tuple[Collider, ...]
```

[`geometry/collision.py`](../geometry/collision.py)
