# Rendering and optics

[Index](INDEX.md)

The independent planar canvas uses `mono2d` or `color2d`. For 3D cameras, `flat3d`, `lit3d` and `pbr` support CPU and wgpu. `realtime` requires GPU rasterization. `pathtraced` uses the `raytracing` extra with Mitsuba CPU or CUDA and returns pixels through host memory. Batch cameras use instantaneous wgpu rendering.

Perspective calibration uses pixel centers. Orthographic projection requires a single view. Optical settings include shutter and rolling readout, distortion, aperture, noise and temporal processing. A positive startup phase must cover the full exposure window. Tick zero is instantaneous. [Timing](timing.md) separates collection from arrival.

[Profile defaults](config.md#renderdefaults) · [Camera options](observers.md#observeradd_camera) · [Host rerenders](inspection.md#inspect_exposure)

## Render

`Render("realtime", shadows=True, samples=4)` selects quality. Use `options` for camera, lighting and materials. `shadows=False` disables supported shadows. Path tracing requires physical shadows.

<!-- signature -->

```text
Render(
    profile: str = 'flat3d',
    shadows: bool | str | None = None,
    samples: int | None = None,
    options: dict = <factory>,
) -> None
```

[`execution.py`](../execution.py)

### `Render.parse`

<!-- signature -->

Accept an existing Render by reference or build one from a profile name or copied mapping.

```text
Render.parse(value)
```

### `Render.to_dict`

<!-- signature -->

Expand common controls before device and backend validation.

```text
Render.to_dict() -> dict
```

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

[`rendering/canvas.py`](../rendering/canvas.py)

### `Canvas.draw`

<!-- signature -->

Rasterize layers in ascending height order to uint8 [height, width, 3] at pixel centers.

The origin is at bottom left with +Y up. Later layers cover earlier layers.
color2d uses RGB and mono2d uses binary ink. CPU returns NumPy. Device and
DLPack outputs require GPU support. There is no stereo axis.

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

[`rendering/canvas.py`](../rendering/canvas.py)

### `Layer.inside`

<!-- signature -->

Return a Boolean mask for broadcastable x and y coordinate arrays in metres.

```text
Layer.inside(x, y)
```
