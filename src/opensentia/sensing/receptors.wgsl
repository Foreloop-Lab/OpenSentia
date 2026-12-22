// One invocation integrates one receptor. Coordinates are right, forward, up.
@group(0) @binding(0) var<storage,read> c:array<vec4f>;
@group(0) @binding(1) var<storage,read> rays:array<vec4f>;
@group(0) @binding(2) var<storage,read> objects:array<vec4f>;
@group(0) @binding(3) var<storage,read> nodes:array<vec4f>;
@group(0) @binding(4) var<storage,read> vertices:array<vec4f>;
@group(0) @binding(5) var<storage,read> poses:array<vec4f>;
@group(0) @binding(6) var<storage,read> pixels:array<u32>;
@group(0) @binding(7) var<storage,read_write> output:array<f32>;

fn channel(i:u32)->f32{
    let a=f32((pixels[i/4u]>>((i%4u)*8u))&255u)/255.;
    return select(pow((a+.055)/1.055,2.4),a/12.92,a<=.04045);
}
fn cube(d:vec3f,world:u32,res:u32)->vec3f{
    var depth=-1.;
    var face=0u;
    for(var j=0u;j<6u;j++){
        let z=dot(c[3u+3u*j].xyz,d);
        if z>depth{depth=z;face=j;}
    }
    let q=2u+3u*face;
    let uv=vec2f(dot(d,c[q].xyz),-dot(d,c[q+2u].xyz))/depth;
    let xy=vec2u(clamp((uv+1.)*.5*f32(res),vec2f(0.),vec2f(f32(res-1u))));
    let i=3u*(((world*6u+face)*res+xy.y)*res+xy.x);
    return vec3f(channel(i),channel(i+1u),channel(i+2u));
}
fn trace(origin:vec3f,dir:vec3f,world:u32)->vec3f{
    var rgb=c[1].xyz;
    var distance=1e20;
    let count=u32(c[1].w);
    for(var i=0u;i<count;i++){
        let base=4u*(world*count+i);
        let r=transpose(mat3x3f(poses[base+1u].xyz,poses[base+2u].xyz,poses[base+3u].xyz));
        let p=r*(origin-poses[base].xyz);
        let d=r*dir;
        let inv=select(vec3f(1e20),1./d,abs(d)>vec3f(1e-16));
        if objects[2u*i+1u].y>0. && abs(d.z)>1e-10{
            let t=-p.z/d.z;
            if t>1e-7 && t<distance{distance=t;rgb=objects[2u*i].xyz;}
            continue;
        }
        var b=u32(objects[2u*i].w);
        let last=u32(objects[2u*i+1u].x);
        while b<last{
            let low=nodes[3u*b];
            let high=nodes[3u*b+1u];
            let t0=(low.xyz-p)*inv;
            let t1=(high.xyz-p)*inv;
            let near=min(t0,t1);
            let far=max(t0,t1);
            if max(max(near.x,near.y),max(near.z,0.))>min(min(far.x,far.y),min(far.z,distance)){
                b=u32(low.w);continue;
            }
            let start=u32(nodes[3u*b+2u].x);
            for(var j=start;j<start+u32(high.w);j++){
                let v=vertices[j*3u].xyz;
                let a=vertices[j*3u+1u].xyz-v;
                let h=vertices[j*3u+2u].xyz-v;
                let q=cross(d,h);
                let det=dot(a,q);
                if abs(det)<1e-12{continue;}
                let diff=p-v;
                let u=dot(diff,q)/det;
                let perp=cross(diff,a);
                let w=dot(d,perp)/det;
                let t=dot(h,perp)/det;
                if u>=0. && w>=0. && u+w<=1. && t>1e-7 && t<distance{
                    distance=t;rgb=objects[2u*i].xyz;
                }
            }
            b++;
        }
    }
    return rgb;
}
@compute @workgroup_size(64)
fn sample_array(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+65536u*id.y;
    let channels=u32(c[0].z);
    if i*channels>=arrayLength(&output){return;}
    let n=u32(c[0].x);
    let samples=u32(c[0].y);
    let world=i/n;
    let k=20u+4u*world;
    let r=mat3x3f(c[k+1u].xyz,c[k+2u].xyz,c[k+3u].xyz);
    var color=vec3f(0.);
    for(var j=0u;j<samples;j++){
        let idx=((i%n)*samples+j)*3u;
        let p=rays[idx];
        let d=rays[idx+1u].xyz;
        var value=vec3f(0.);
        if c[0].w>0.{value=cube(d,world,u32(c[0].w));}
        else{value=trace(c[k].xyz+r*p.xyz,r*d,world);}
        color+=value*rays[idx+2u].xyz*p.w;
    }
    if channels==1u{output[i]=dot(color,vec3f(.2126,.7152,.0722));}
    else{for(var t=0u;t<3u;t++){output[3u*i+t]=color[t];}}
}
