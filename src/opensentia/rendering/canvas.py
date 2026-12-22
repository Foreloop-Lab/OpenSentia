"""Independent pixel-center planar canvas. No camera baseline or depth channels."""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..specs import number, vector
from .config import SCHEMA, resolve


@dataclass(frozen=True)
class Layer:
    """A planar circle or polygon with points in metres and integer drawing order."""

    kind: str
    points: tuple
    height: int
    rgb: tuple
    radius_m: float = 0
    ink: bool = True

    def __post_init__(self):
        number(self.height, "height", -(10**6), 10**6, integer=True)
        vector(self.rgb, "rgb", 3, 0, 255, True)
        require(
            type(self.ink) is bool and self.kind in ("circle", "polygon"),
            "kind",
            "Use a circle or a polygon and a binary ink value.",
        )
        require(
            isinstance(self.points, (tuple, list))
            and (len(self.points) == 1 if self.kind == "circle" else 3 <= len(self.points) <= 4096),
            "points",
            "Provide a center or a polygon.",
        )
        for p in self.points:
            vector(p, "point", 2)
        if self.kind == "circle":
            number(self.radius_m, "radius_m", 1e-8, 1000)
        else:
            require(self.radius_m == 0, "radius_m", "Remove the radius from polygons.")

    def inside(self, x, y):
        """Return a Boolean mask for broadcastable x and y coordinate arrays in metres."""
        if self.kind == "circle":
            u, v = self.points[0]
            return (x - u) ** 2 + (y - v) ** 2 <= self.radius_m**2
        hit = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=bool)
        a, b = self.points[-1]
        for u, v in self.points:
            if v != b:
                hit ^= ((v > y) != (b > y)) & (x < (a - u) * (y - v) / (b - v) + u)
            a, b = u, v
        return hit


@dataclass(frozen=True)
class Canvas:
    """Planar canvas with width and height in pixels and horizontal span in metres."""

    size_px: tuple = (192, 108)
    span_m: float = 3.2
    background: tuple = (16, 29, 44)

    def draw(self, layers, profile="color2d", *, device="auto", output="numpy"):
        """Rasterize layers in ascending height order to uint8 [height, width, 3] at pixel centers.

        The origin is at bottom left with +Y up. Later layers cover earlier layers.
        color2d uses RGB and mono2d uses binary ink. CPU returns NumPy. Device and
        DLPack outputs require GPU support. There is no stereo axis.
        """
        cfg = resolve(
            profile if isinstance(profile, dict) else dict(schema=SCHEMA, profile=profile)
        )["settings"]
        require(cfg["dimension"] == 2, "profile", "Choose a planar canvas.")
        w, h = vector(self.size_px, "size_px", 2, 1, 4096, True)
        vector(self.background, "background", 3, 0, 255, True)
        scale = number(self.span_m, "span_m", 1e-6, 1000) / w
        from ..devices import device_info

        require(
            device in ("auto", "gpu", "cpu") and output in ("numpy", "device", "dlpack"),
            "device",
            "Choose a canvas device and output.",
        )
        if device == "gpu" or device == "auto" and device_info()["available"]:
            return draw_gpu(
                layers, w, h, self.background, scale, cfg["color"] == "silhouette", output
            )
        if device == "auto":
            import warnings

            warnings.warn("GPU unavailable. Using the CPU canvas.", RuntimeWarning, stacklevel=2)
        require(output == "numpy", "canvas", "Choose the GPU for device output.")
        x = (np.arange(w)[None, :] + 0.5) * scale
        y = (h - 0.5 - np.arange(h)[:, None]) * scale
        mono = cfg["color"] == "silhouette"
        rgb = np.empty((h, w, 3), dtype=np.uint8)
        rgb[:] = 0 if mono else self.background
        for item in sorted(layers, key=lambda obj: obj.height):
            rgb[item.inside(x, y)] = (255 * item.ink) if mono else item.rgb
        return rgb


_LAYERS = """
@group(0) @binding(0) var<storage,read> spec:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> result:array<u32>;
fn ink(n:u32)->vec3u{
    let w=u32(spec[0].x);
    let p=vec2f(f32(n%w)+.5,spec[0].y-.5-f32(n/w))*spec[0].z;
    var rgb=vec3u(spec[1].xyz);
    var i=2u;
    while i<u32(spec[0].w) {
        let count=u32(spec[i].w);
        var inside=false;
        if count==1u{
            inside=distance(p,spec[i+1u].xy)<=spec[i+1u].z;
        }else{
            var a=spec[i+count].xy;
            for(var j=0u;j<count;j++){
                let b=spec[i+j+1u].xy;
                if ((a.y>p.y)!=(b.y>p.y)) && (p.x<(a.x-b.x)*(p.y-b.y)/(a.y-b.y)+b.x) {inside=!inside;}
                a=b;
            }
        }
        if inside {rgb=vec3u(spec[i].xyz);}
        i+=count+1u;
    }
    return rgb;
}
@compute @workgroup_size(64)
fn canvas(@builtin(global_invocation_id) gid:vec3u){
    let n=gid.x+gid.y*65536u;
    let pixels=u32(spec[0].x)*u32(spec[0].y);
    if n*4u>=pixels{return;}
    var data=array<u32,3>(0u,0u,0u);
    for(var i=0u;i<4u;i++){
        if 4u*n+i>=pixels{break;}
        let color=ink(4u*n+i);
        for(var j=0u;j<3u;j++){
            let byte=i*3u+j;
            data[byte/4u]|=color[j]<<((byte%4u)*8u);
        }
    }
    for(var j=0u;j<3u;j++){if (n*3u+j)*4u<3u*pixels{result[n*3u+j]=data[j];}}
}
"""


def draw_gpu(layers, w, h, background, scale, mono, output):
    from ..devices import DeviceArray, dispatch, upload

    table = [[w, h, scale, 0], [*(background if not mono else (0, 0, 0)), 0]]
    for item in sorted(layers, key=lambda x: x.height):
        table.append([*((255 * item.ink,) * 3 if mono else item.rgb), len(item.points)])
        table.extend([x, y, item.radius_m, 0] for x, y in item.points)
    table[0][3] = len(table)
    data = upload(np.asarray(table, "f4"))
    img = DeviceArray((h, w, 3), shared=output == "dlpack")
    n = (w * h + 255) // 256
    dispatch(_LAYERS, "canvas", [data, img], (min(1024, n), (n + 1023) // 1024, 1))
    return img.numpy() if output == "numpy" else img
