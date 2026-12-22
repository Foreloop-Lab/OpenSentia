"""Causal integration on linear device frames, with independent eye histories."""

import numpy as np

from ..core.clock import CLOCK_HZ as CLOCK
from ..devices import DeviceArray, dispatch, pick, upload
from ..errors import require
from .optics import Optics, stream
from .snapshot import Frame

_ACCUMULATE = """
@group(0) @binding(0) var<storage,read> sample:array<f32>;
@group(0) @binding(1) var<storage,read> rows:array<f32>;
@group(0) @binding(2) var<storage,read_write> rgb:array<f32>;
@compute @workgroup_size(128)
fn add(@builtin(global_invocation_id) i:vec3u){
    let p=i.x+131072u*i.y;
    if p*5u>=arrayLength(&rgb){return;}
    let k=p*5u;
    let f=rows[3u+(p/u32(rows[0]))%u32(rows[1])];
    if rows[2]==1. {rgb[k]=sample[k];rgb[k+1u]=sample[k+1u];}
    for(var j=2u;j<5u;j++){
        var a=sample[k+j]*f;
        if rows[2]==0.{a+=rgb[k+j];}
        rgb[k+j]=a;
    }
}
"""

_TEMPORAL = """
@group(0) @binding(0) var<storage,read> now:array<f32>;
@group(0) @binding(1) var<storage,read> old:array<f32>;
@group(0) @binding(2) var<storage,read> c:array<vec4f>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
fn pixel(p:u32)->vec3f{
    let n=p*5u;
    return vec3f(now[n+2u],now[n+3u],now[n+4u]);
}
@compute @workgroup_size(128)
fn reproject(@builtin(global_invocation_id) i:vec3u){
    let p=i.x+131072u*i.y;
    if p*5u>=arrayLength(&now){return;}
    let n=p*5u;
    for(var k=0u;k<5u;k++){out[n+k]=now[n+k];}
    let z=now[n];
    if z<=0. {return;}
    let size=vec2u(c[0].xy);
    let eye=p/(size.x*size.y);
    let r=vec2u(p%size.x,(p/size.x)%size.y);
    let xy=((vec2f(r)+.5-c[0].xy*.5)*vec2f(1.,-1.)-c[1].xy)/c[0].z;
    let q=mat3x3f(c[2u+4u*eye].xyz,c[3u+4u*eye].xyz,c[4u+4u*eye].xyz)*vec3f(xy.x,1.,xy.y)*z+c[5u+4u*eye].xyz;
    if q.y<.002{return;}
    let uv=vec2i(floor(c[0].xy*.5+(q.xz*c[0].z/q.y+c[1].zw)*vec2f(1.,-1.)));
    if any(uv<vec2i(0))||any(uv>=vec2i(size)){return;}
    let base=eye*size.x*size.y;
    let b=(base+u32(uv.y)*size.x+u32(uv.x))*5u;
    if old[b+1u]!=now[n+1u]||abs(old[b]-q.y)>.01+.01*q.y{return;}
    var lo=pixel(p);
    var hi=lo;
    for(var a=0;a<4;a++){
        let offset=array<vec2i,4>(vec2i(0,1),vec2i(0,-1),vec2i(-1,0),vec2i(1,0))[a];
        let pt=vec2u(clamp(vec2i(r)+offset,vec2i(0),vec2i(size)-1));
        let value=pixel(base+pt.x+pt.y*size.x);
        lo=min(lo,value);hi=max(hi,value);
    }
    let history=vec3f(old[b+2u],old[b+3u],old[b+4u]);
    let value=mix(pixel(p),clamp(history,lo,hi),c[0].w);
    out[n+2u]=value.x;out[n+3u]=value.y;out[n+4u]=value.z;
}
"""

_METER = """
@group(0) @binding(0) var<storage,read> image:array<f32>;
@group(0) @binding(1) var<storage,read_write> gain:array<f32>;
var<workgroup> sums:array<f32,256>;
@compute @workgroup_size(256)
fn meter(@builtin(local_invocation_index) i:u32,@builtin(workgroup_id) group:vec3u){
    let n=arrayLength(&image)/(5u*arrayLength(&gain));
    var value=0.;
    for(var j=i;j<n;j+=256u){
        let k=5u*(group.x*n+j);
        value+=dot(vec3f(image[k+2u],image[k+3u],image[k+4u]),vec3f(.2126,.7152,.0722));
    }
    sums[i]=value;
    for(var d=128u;d>0u;d/=2u){
        workgroupBarrier();
        if i<d{sums[i]+=sums[i+d];}
    }
    if i==0u{gain[group.x]=clamp(.18/max(sums[0]/f32(n),1e-5),.125,8.);}
}
"""


_ENCODE = """
@group(0) @binding(0) var<storage,read> input:array<f32>;
@group(0) @binding(1) var<storage,read> gain:array<f32>;
@group(0) @binding(2) var<storage,read> controls:array<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<u32>;
fn pixel_count()->u32{return arrayLength(&input)/5u;}
fn pixel(id:u32)->vec3u{
    let k=id*5u;
    let color=vec3f(input[k+2u],input[k+3u],input[k+4u]);
    let eye=id/(pixel_count()/arrayLength(&gain));
    return encode(color,id,gain[eye]*controls[0],controls[1],controls[2],bitcast<u32>(controls[3]));
}
"""


def _grid(n):
    return min(1024, n), (n + 1023) // 1024, 1


def _temporal(req, prev, current, history, weight, groups):
    p = np.zeros((2 + 4 * len(req.eyes), 4), "f4")
    p[0] = [req.width, req.height, req.focal, weight]
    p[1] = np.concatenate([stream(cam, 0, "jitter").uniform(-0.5, 0.5, 2) for cam in (req, prev)])
    for i, eye in enumerate(req.eyes):
        rot = prev.rotation(eye).T
        p[2 + 4 * i : 5 + 4 * i, :3] = (rot @ req.rotation(eye)).T
        p[5 + 4 * i, :3] = rot @ (req.origin(eye) - prev.origin(eye))
    result = DeviceArray(current.shape, "f4")
    dispatch(_TEMPORAL, "reproject", [current, history, upload(p), result], groups)
    return result


class DeviceOptics(Optics):
    def reset(self):
        super().reset()
        self.transforms = {}

    def state(self, arrays):
        data = super().state(arrays)
        data["transforms"] = list(self.transforms)
        for t, v in self.transforms.items():
            arrays[f"transform_{t}"] = v
        return data

    def restore(self, state, arrays, resources):
        from .optics import unpack_exposure

        self.reset()
        self.previous_end = state["previous_end"]
        for pair in state["samples"]:
            self.retain(*unpack_exposure(pair, resources))
        self.transforms = {t: arrays[f"transform_{t}"] for t in state["transforms"]}
        if state["prior"]:
            self.prior = unpack_exposure(state["prior"], resources)
            self.history = {"image": arrays["optics_image"]}

    def retain(self, scene, req, poses=None):
        super().retain(scene, req)
        if poses is not None and self.span:
            self.transforms = {t: v for t, v in self.transforms.items() if t in self.samples}
            self.transforms[req.end_tick] = pick(poses, [0])

    def integrate(self, renderer, scene, req, cfg, poses=None):
        from ..version import native_module
        from .raster import context

        c = self.control
        now = req.end_tick
        require(
            self.previous_end is None or self.previous_end < now,
            "history",
            "Reset between branches.",
            "TIMING_ERROR",
        )
        self.retain(scene, req, poses)
        schedule = self._schedule(now, req.height)
        self.previous_end = now
        eye_count = len(req.eyes)
        pixels = req.width * req.height * eye_count
        runner = context(eye_count == 2)
        groups = _grid((pixels + 127) // 128)
        image = DeviceArray((eye_count, req.height, req.width, 5), "f4")
        lens = c["lens_samples"] if c["aperture_radius_m"] else 1
        ticks = sorted({t for _, _, times in schedule for t in times}, reverse=True)
        animated = any(asset.animated for asset in renderer._assets.values())
        for t in ticks:
            sample, camera = self.samples[t] if self.span else (scene, req)
            rows = np.zeros(3 + req.height, "f4")
            rows[:2] = req.width, req.height
            for a, b, times in schedule:
                rows[3 + a : 3 + b] = times.count(t) / (len(times) * lens)
            for i in range(lens):
                params = dict(cfg, _pupil=i) if lens > 1 else cfg
                data = runner.render(
                    sample,
                    camera,
                    params,
                    raw=True,
                    poses=self.transforms.get(t, poses),
                    prepared=None if animated else renderer._prepared,
                )
                rows[2] = t == now and i == 0
                dispatch(_ACCUMULATE, "add", [data, upload(rows), image], groups)
        if c["temporal_aa"]:
            if self.prior:
                image = _temporal(
                    req, self.prior[1], image, self.history["image"], c["temporal_aa"], groups
                )
            self.history = {"image": image}
            self.prior = (scene, req)
        gain = upload(np.ones(eye_count, "f4"))
        if c["auto_exposure"]:
            dispatch(_METER, "meter", [image, gain], (eye_count, 1, 1))
        post = cfg["postprocess"]
        params = np.array(
            [
                2.0 ** post["exposure_ev"],
                ("none", "reinhard", "filmic").index(post["tone"]),
                np.hypot(renderer.noise, c["noise_std_codes"]),
                0,
            ],
            "f4",
        )
        params.view("u4")[3] = (now * 0x85EBCA6B + req.seed + renderer.noise_seed) & 0xFFFFFFFF
        rgb = DeviceArray(
            (1, eye_count, req.height, req.width, 3), shared=renderer.output == "dlpack"
        )
        dispatch(
            _ENCODE + native_module().ENCODE,
            "resolve",
            [image, gain, upload(params), rgb],
            _grid((pixels + 255) // 256),
        )
        if renderer.output == "numpy":
            rgb = rgb.numpy()[0]
        receipt = dict(clock_hz=CLOCK, start_tick=min(ticks), end_tick=now, rows=schedule)
        guide = Frame(rgb, None, None)
        if renderer.diagnostic:
            guide = runner.render(scene, req, cfg, linear=True)
            receipt["exposure_gain"] = (gain.numpy() * params[0]).tolist()
        return guide, rgb, receipt
