"""Signal sampling on wgpu. Host clocks are integer ticks, device ages are local."""

import numpy as np

from ..core.clock import CLOCK_HZ
from ..devices import DeviceArray, dispatch, upload
from ..errors import require
from .modalities import CONTACT_CHANNELS, signal_bounds
from .sound import Transducer

_SAMPLE = """
@group(0) @binding(0) var<storage,read> sources:array<f32>;
@group(0) @binding(1) var<storage,read> args:array<f32>;
@group(0) @binding(2) var<storage,read_write> result:array<f32>;
fn vec(k:u32)->vec3f{return vec3f(args[k],args[k+1u],args[k+2u]);}
fn inertial(i:u32)->f32{
    if i<3u{return dot(vec(16u+3u*i),(vec(28u)-vec(25u))*args[10]-vec(31u));}
    let old=mat3x3f(vec(34u),vec(37u),vec(40u));
    let r=transpose(old)*mat3x3f(vec(16u),vec(19u),vec(22u));
    let axis=.5*vec3f(r[1].z-r[2].y,r[2].x-r[0].z,r[0].y-r[1].x);
    let sine=length(axis);
    let cosine=.5*(r[0].x+r[1].y+r[2].z-1.);
    return axis[i-3u]*args[10]*select(1.,atan2(sine,cosine)/sine,sine>1e-7);
}
fn signal(i:u32)->f32{
    if args[0]==2.{return sources[0];}
    if args[0]==3.{return inertial(i);}
    let audio=args[0]==0.;
    let row=select(i,i/u32(max(1.,args[14])),audio);
    let t=args[8]+f32(row)*args[9];
    let length_slots=u32(args[2]);
    let count=u32(args[3]);
    var value=0.;
    for(var j=0u;j<count;j++){
        let slot=(u32(args[4])+length_slots+1u-count+j)%length_slots;
        let base=1u+u32(args[1])*slot;
        for(var k=0u;k<u32(sources[base]);k++){
            let offset=base+1u+8u*k;
            var dt=(t+f32(count-1u-j)*args[5]+sources[offset+7u])/CLOCK_RATE;
            if dt<0.{continue;}
            var amp=sources[offset+3u];
            var freq=sources[offset+4u];
            if audio{
                let ear=vec(16u+3u*i);
                let d=distance(ear,vec3f(sources[offset],sources[offset+1u],sources[offset+2u]));
                if d>args[6]{continue;}
                dt-=d/343.;
                amp/=.15+d;
            }else{
                if sources[offset+6u]==0.{continue;}
                freq*=.18; amp*=40.;
            }
            if dt>=0.&&dt<.25{
                let phase=6.2831853*freq*dt;
                value+=amp*(sin(phase)+select(0.,.22*sin(1.57*phase),audio))*exp(-dt/sources[offset+5u]);
            }
        }
    }
    return value;
}
@compute @workgroup_size(64)
fn sample_signal(@builtin(global_invocation_id) id:vec3u){
    let i=id.x;
    if i>=arrayLength(&result){return;}
    var value=signal(i);
    if args[7]>0.{value+=args[7]*gaussian(bitcast<u32>(args[11])+i);}
    if args[15]>0.{value=round(value/args[15])*args[15];}
    result[i]=clamp(value,args[12],args[13]);
}
""".replace("CLOCK_RATE", str(CLOCK_HZ) + ".")


class Signals:
    def __init__(self, engine, spec, output):
        self.spec = spec
        self.noise_key = spec.device_key
        self.engine = engine
        self.output = output
        self.modes = None
        self.source = None
        self.args = None
        self.mode = ("sound", "vibration", "touch", "imu").index(spec.kind)
        self.lanes = (
            6 if spec.kind == "imu" else 2 if spec.kind == "sound" and spec.ear_spacing_m else 1
        )
        self.bounds = signal_bounds(spec) if spec.kind in CONTACT_CHANNELS else (-1e30, 1e30)
        if spec.kind in CONTACT_CHANNELS:
            if hasattr(engine, "gather"):
                from .impacts import ImpactBuffer

                self.modes = ImpactBuffer(engine, spec)
            else:
                self.modes = Transducer(spec)
        self.neutral = upload(np.zeros(1, "f4"))

    def observe(self, tick):
        e = self.engine
        m = self.modes
        if hasattr(m, "ring"):
            m.observe()
            self.source = m.ring
            self.args = [m.width, m.length, min(e.tick + 1, m.length), e.tick % m.length, m.period]
        else:
            m.observe(tick, e.contacts(), e.world)
            values = [m.pressure_pa, len(m.sources)]
            for item in m.sources:
                values.extend(
                    [
                        *item.position_m,
                        item.impulse_ns,
                        item.frequency_hz,
                        item.decay_s,
                        self.spec.kind == "vibration" and self.spec.contact_mount in item.pair,
                        tick - item.tick,
                    ]
                )
            self.source = upload(np.array(values, "f4"))
            self.args = [1, 1, 1, 0, 0]
            m.expire(tick)

    def sample(self, tick, ticks=None, positions=None, motion=None):
        from ..version import native_module

        s = self.spec
        mode, lanes = self.mode, self.lanes
        low, high = self.bounds
        n = 1 if ticks is None else len(ticks)
        data = np.zeros(43 if positions is None else 16 + 6 * n, "f4")
        data[:14] = [
            mode,
            *(self.args or [0] * 5),
            s.audio_range_m if s.kind == "sound" else 0,
            s.noise_std,
            0 if ticks is None else ticks[0] - tick,
            0 if n == 1 else ticks[1] - ticks[0],
            s.frequency,
            0,
            low,
            high,
        ]
        data[14] = lanes
        data[15] = s.quantization
        data.view("u4")[11] = (tick * 0x85EBCA6B + self.noise_key) & 0xFFFFFFFF
        if positions is not None:
            data[16:] = positions.ravel()
        if motion is not None:
            old, current, v0, v1 = motion
            require(
                np.trace(old.T @ current) > -0.999998,
                "imu",
                "Increase IMU frequency to resolve rotation.",
                "TIMING_ERROR",
            )
            data[16:] = np.concatenate(
                [current.T.ravel(), v0, v1, self.engine.world.gravity, old.T.ravel()]
            )
        result = DeviceArray((n, lanes), "f4", shared=self.output == "dlpack")
        dispatch(
            native_module().ENCODE.partition("fn encode")[0] + _SAMPLE,
            "sample_signal",
            [self.source if mode != 3 else self.neutral, upload(data), result],
            ((n * lanes + 63) // 64, 1, 1),
        )
        return result

    def snapshot(self):
        return self.modes.snapshot() if self.modes else {}

    def restore(self, state):
        if self.modes:
            self.modes.restore(state)


_BATCH_INERTIAL = """
@group(0) @binding(0) var<storage,read> rows:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> result:array<f32>;
@compute @workgroup_size(64)
fn inertial_rows(@builtin(global_invocation_id) i:vec3u){
    let b=i.x*8u;
    if b>=arrayLength(&rows){return;}
    let old=mat3x3f(rows[b].xyz,rows[b+1u].xyz,rows[b+2u].xyz);
    let current=mat3x3f(rows[b+3u].xyz,rows[b+4u].xyz,rows[b+5u].xyz);
    let motion=transpose(old)*current;
    let axis=vec3f(motion[1].z-motion[2].y,motion[2].x-motion[0].z,motion[0].y-motion[1].x)*.5;
    let sine=length(axis);
    let cosine=.5*(motion[0].x+motion[1].y+motion[2].z-1.);
    let gravity=vec3f(rows[b].w,rows[b+1u].w,rows[b+2u].w);
    let hz=rows[b+3u].w;
    let specific=transpose(current)*((rows[b+7u].xyz-rows[b+6u].xyz)*hz-gravity);
    let rate=axis*hz*select(1.,atan2(sine,cosine)/sine,sine>1e-7);
    let noise=rows[b+4u].w;
    let resolution=rows[b+5u].w;
    for(var j=0u;j<6u;j++){
        var v=select(specific[j%3u],rate[j%3u],j>=3u);
        if noise>0.{v+=noise*gaussian(bitcast<u32>(rows[b+6u].w)+j);}
        if resolution>0.{v=round(v/resolution)*resolution;}
        result[6u*i.x+j]=v;
    }
}
"""


def inertial_rows(graphs, history, mask, s, seeds, shared):
    """Pack a single small motion table and evaluate all active IMUs on device."""
    from ..version import native_module

    rows = np.zeros((len(graphs), 8, 4), "f4")
    for i in np.flatnonzero(mask):
        g = graphs[i]
        j = g.index[s.frame]
        current = g.global_table[j, :3, :3].copy()
        v = g.rate[j, 0].copy()
        old = history[i]
        history[i] = (current, v)
        if old is None:
            mask[i] = False
            continue
        require(
            np.sum(old[0] * current) > -0.999998,
            "imu",
            "Increase IMU rate to resolve rotation.",
            "TIMING_ERROR",
        )
        rows[i, :3, :3] = old[0].T
        rows[i, 3:6, :3] = current.T
        rows[i, 6:, :3] = old[1], v
        rows[i, :6, 3] = [*g.world.gravity, s.frequency, s.noise_std, s.quantization]
        rows.view("u4")[i, 6, 3] = (int(seeds[i]) + g.tick * 0x85EBCA6B) & 0xFFFFFFFF
    if not mask.any():
        return None
    out = DeviceArray((len(graphs), 6), "f4", shared=shared)
    dispatch(
        native_module().ENCODE.partition("fn encode")[0] + _BATCH_INERTIAL,
        "inertial_rows",
        [upload(rows), out],
        ((len(graphs) + 63) // 64, 1, 1),
    )
    return out
