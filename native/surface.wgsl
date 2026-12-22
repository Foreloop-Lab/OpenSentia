// Metric world coordinates: right, forward, up. Matrices are explicit column vectors.
struct Pose { p: vec4f, x: vec4f, y: vec4f, z: vec4f }
struct Part { base: vec4f, finish: vec4f, glow: vec4f, uv: vec4f, flags: vec4f }
@group(0) @binding(0) var<uniform> c: array<vec4f,UNIFORM_ROWS>;
@group(0) @binding(1) var<storage,read> parts: array<Part>;
@group(0) @binding(2) var<storage,read> poses: array<Pose>;
@group(1) @binding(0) var albedo: texture_2d<f32>;
@group(1) @binding(1) var s0: sampler;
@group(1) @binding(2) var normals: texture_2d<f32>;
@group(1) @binding(3) var s1: sampler;
@group(1) @binding(4) var roughness: texture_2d<f32>;
@group(1) @binding(5) var s2: sampler;
@group(1) @binding(6) var metallic: texture_2d<f32>;
@group(1) @binding(7) var s3: sampler;
@group(1) @binding(8) var ao: texture_2d<f32>;
@group(1) @binding(9) var s4: sampler;
@group(1) @binding(10) var glow: texture_2d<f32>;
@group(1) @binding(11) var s5: sampler;
@group(1) @binding(12) var alpha: texture_2d<f32>;
@group(1) @binding(13) var s6: sampler;
@group(2) @binding(0) var shadow: texture_depth_2d;
@group(2) @binding(1) var backdrop: texture_2d_array<f32>;
@group(2) @binding(2) var shadow_slope: texture_2d<f32>;

struct Vertex {
    @location(0) pos:vec3f, @location(1) n:vec3f,
    @location(2) uv:vec2f, @location(3) t:vec4f,
    @builtin(instance_index) id:u32,
}
struct Pixel {
    @builtin(position) screen:vec4f, @location(0) pos:vec3f,
    @location(1) n:vec3f, @location(2) uv:vec2f, @location(3) tangent:vec4f,
    @location(4) @interpolate(flat) item:u32,
    @location(5) @interpolate(flat) eye:u32,
    @location(6) @interpolate(flat) layer:u32,
    @location(7) depth:f32,
}
fn sun(p:vec3f)->vec3f{
    let d=(p-c[12].xyz)/c[8].w;
    return vec3f(dot(c[9].xyz,d),dot(c[10].xyz,d),0.5-0.5*dot(c[11].xyz,d));
}
fn transform(v:Vertex, view:u32, light:bool)->Pixel{
    var r:Pixel;
    let count=u32(c[15].x);
    let eyes=u32(c[4].w);
    r.item=v.id%count;
    r.eye=(v.id/count)%eyes+view;
    let world=v.id/count/eyes;
    r.layer=world*eyes+r.eye;
    let base=CAMERA_BASE+r.layer*CAMERA_COLS;
    let pose=poses[world*count+r.item];
    let m=mat3x3f(pose.x.xyz,pose.y.xyz,pose.z.xyz);
    let part=parts[r.item];
    r.pos=pose.p.xyz+m*v.pos;
    r.n=m*v.n;
    r.tangent=vec4f(m*v.t.xyz,v.t.w);
    let uv=select(v.uv,vec2f(1.-v.uv.x,v.uv.y),part.flags.x>0.5)*part.uv.xy;
    r.uv=vec2f(uv.x,1.-uv.y);
    let rel=r.pos-c[base+3u].xyz;
    let d=dot(rel,c[base+1u].xyz);
    r.depth=d;
    let xy=vec2f(dot(rel,c[base].xyz),dot(rel,c[base+2u].xyz));
    let f=vec2f(c[base].w,c[base+1u].w);
    let center=vec2f(c[base+2u].w,c[base+3u].w);
    let shift=(2.*center/c[4].xy-1.)*vec2f(1.,-1.);
    let clip=xy*(2.*f)/c[4].xy+(c[14].zw+shift)*d;
    r.screen=vec4f(clip,(d-0.002)*(100./99.998),d);
    if c[3].w>0. {
        r.screen=vec4f(xy*(2.*c[4].x/c[3].w)/c[4].xy,(d-0.002)/99.998,1.);
    }
    if light {r.screen=vec4f(sun(r.pos),1.);}
    return r;
}
@vertex fn camera(v:Vertex, @builtin(view_index) view:i32)->Pixel{return transform(v,u32(view),false);}
@vertex fn light(v:Vertex)->Pixel{return transform(v,0u,true);}
fn opacity(p:Pixel,front:bool)->f32{
    let part=parts[p.item];
    let value=textureSample(alpha,s6,p.uv).r*part.finish.w;
    if value<=0. || value<part.glow.w || (!front && (part.flags.y>0.5 || part.flags.z>0.)){discard;}
    return select(value,1.,part.glow.w>=0.);
}
@fragment fn shadow_mask(p:Pixel,@builtin(front_facing) front:bool)->@location(0) vec2f{
    // Orthographic light-space depth is affine over a triangle. Keep the
    // actual surface gradient, independent of smoothed or mapped normals.
    let dz=vec2f(dpdx(p.screen.z),dpdy(p.screen.z));
    _=opacity(p,front);
    return dz;
}
fn shadow_tap(q:vec2i,delta:vec2f,depth:f32,slope:vec2f,bias:f32)->f32{
    let blocker=textureLoad(shadow,q,0);
    let receiver_at_tap=depth+dot(slope,delta);
    if receiver_at_tap<=blocker+bias {return 1.;}
    // At a lit crease the receiver's tangent plane can run underneath its
    // neighbor. Require the blocker to be in front at the receiver too.
    let blocker_at_receiver=blocker-dot(textureLoad(shadow_slope,q,0).xy,delta);
    return step(depth-bias,blocker_at_receiver);
}
// A quadratic B-spline fades each tap to zero as it leaves the footprint.
// At radius one this uses the same nine depth samples as a 3x3 box filter.
fn shadow_weight(delta:vec2f, scale:f32)->f32{
    let x=abs(delta)*scale;
    let outer=max(vec2f(0.),vec2f(1.5)-x);
    let inner=max(vec2f(0.),vec2f(.5)-x);
    let w=.5*(outer*outer-3.*inner*inner);
    return w.x*w.y;
}
fn visibility(pos:vec3f,g:vec3f)->f32{
    let ls=sun(pos);
    let uv=ls.xy*vec2f(0.5,-0.5)+0.5;
    if any(uv<vec2f(0.)) || any(uv>=vec2f(1.)) || ls.z<=0. || ls.z>=1. {return 1.;}
    let dims=vec2f(textureDimensions(shadow));
    let px=uv*dims;
    let nl=max(0.12,dot(g,c[11].xyz));
    let slope=vec2f(dot(c[9].xyz,g),-dot(c[10].xyz,g))/(nl*dims);
    let bias=(0.25+0.5*(1.-nl))/dims.x;
    let radius=i32(c[8].z);
    let center=vec2i(px);
    if radius==0 {
        return shadow_tap(center,vec2f(center)+0.5-px,ls.z,slope,bias);
    }
    let scale=1.5/(f32(radius)+0.5);
    var accum=0.;
    var total=0.;
    let lo=max(vec2i(-radius),-center);
    let hi=min(vec2i(radius),vec2i(dims)-center-1);
    for(var i=lo.x;i<=hi.x;i++){
        for(var j=lo.y;j<=hi.y;j++){
            let q=center+vec2i(i,j);
            let delta=vec2f(q)+0.5-px;
            let w=shadow_weight(delta,scale);
            accum+=w*shadow_tap(q,delta,ls.z,slope,bias);
            total+=w;
        }
    }
    return accum/total;
}
fn sky(r:vec3f,rough:f32)->vec3f{
    let h=smoothstep(-0.35,0.9,r.z);
    let env=mix(vec3f(.07,.061,.05),vec3f(.37,.49,.71),h)*c[7].z;
    let a=c[8].x;
    let u=vec3f(r.x*cos(a)-r.y*sin(a),r.x*sin(a)+r.y*cos(a),r.z);
    let k=max(0.,dot(u,normalize(vec3f(-.7,-.55,.75))));
    let edge=max(0.,dot(u,normalize(vec3f(.78,.23,.5))));
    return env+c[7].w*(mix(vec3f(.045,.027,.022),vec3f(.32,.55,.95),h)+
      (vec3f(13.,10.,6.)*pow(k,mix(45.,2.,rough))+vec3f(2.,5.,9.)*pow(edge,mix(80.,3.,rough)))/(1.+15.*rough));
}
struct Result {
    @location(0) color:vec4f,
    @location(1) normal:vec4f,
    @location(2) witness:vec2f,
}
@fragment fn shade(p:Pixel,@builtin(front_facing) front:bool)->Result{
    let part=parts[p.item];
    let q=p.uv;
    let al=textureSample(albedo,s0,q).rgb;
    let tn=textureSample(normals,s1,q).xyz*2.-1.;
    let rough=max(0.045,part.finish.x*textureSample(roughness,s2,q).r);
    let metal=part.finish.y*textureSample(metallic,s3,q).r;
    let occ=part.finish.z*textureSample(ao,s4,q).r;
    let emission=part.glow.xyz*textureSample(glow,s5,q).rgb;
    let a=opacity(p,front);
    let g=normalize(select(-p.n,p.n,front));
    var n=g;
    if part.uv.z!=0. {
        let t=normalize(p.tangent.xyz-g*dot(g,p.tangent.xyz));
        let b=sign(p.tangent.w)*cross(g,t);
        n=normalize(t*tn.x*part.uv.z+b*tn.y*part.uv.w+g*max(0.001,tn.z));
    }
    let k=select(part.base.rgb*al,vec3f(select(0.,1.,part.base.w>1.5)),c[7].y>0.);
    let base=CAMERA_BASE+p.layer*CAMERA_COLS;
    let v=normalize(c[base+3u].xyz-p.pos);
    let nv=max(.0001,dot(n,v));
    let f0=mix(vec3f(.04),k,metal);
    var color=k+emission;
    if c[7].x>0. {
        color=emission+k*occ*c[6].xyz;
        let F=f0+(1.-f0)*pow(max(0.,1.-nv),5.);
        let reflected=select(vec3f(0.),sky(reflect(-v,n),rough)*F*occ*(1.-.72*rough),c[13].w>0.);
        color+=reflected+sky(n,1.)*k*(.28*occ*c[7].w);
        for(var i=0u;i<u32(c[6].w);i++){
            let l=c[16u+i*3u];let power=c[17u+i*3u];let cone=c[18u+i*3u];
            let delta=l.xyz-p.pos*min(1.,l.w);
            let ld=normalize(delta);
            let nl=dot(n,ld);
            if nl<=0. || dot(g,ld)<=0. {continue;}
            var flux=power.xyz*(nl/select(1.,max(.0001,dot(delta,delta)),l.w>0.));
            if l.w>1.5 {flux*=smoothstep(cone.w,power.w,-dot(ld,cone.xyz));}
            if i32(c[8].y)==i32(i) {flux*=visibility(p.pos,g);}
            if c[7].x>1.5 {
                let h=normalize(ld+v);
                let nh=max(0.,dot(n,h));
                let vh=clamp(dot(v,h),0.,1.);
                let fres=f0+(1.-f0)*pow(1.-vh,5.);
                let a2=rough*rough*rough*rough;
                let denom=nh*nh*(a2-1.)+1.;
                let d=a2/(3.14159265*denom*denom);
                let vis=.5/(nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2));
                color+=flux*((1.-fres)*(1.-metal)*k/3.14159265+fres*d*vis);
            }else{color+=flux*k/3.14159265;}
        }
    }
    color*=c[5].w;
    if part.flags.z>0. {
        let ray=refract(-v,n,1./part.flags.w);
        let bend=ray+v;
        let offset=vec2f(dot(bend,c[base].xyz),-dot(bend,c[base+2u].xyz))*c[12].w*vec2f(c[base].w,c[base+1u].w)*c[4].z/max(.001,p.depth);
        let size=vec2i(textureDimensions(backdrop));
        let xy=clamp(vec2i(p.screen.xy+offset),vec2i(0),size-1);
        let bg=textureLoad(backdrop,xy,i32(p.layer),0).rgb;
        let r=(part.flags.w-1.)/(part.flags.w+1.);
        color=mix(color,bg*k,part.flags.z*(1.-r*r)*(1.-pow(1.-nv,5.)));
    }
    return Result(vec4f(color,a),vec4f(n,rough),vec2f(p.depth,part.base.w));
}
