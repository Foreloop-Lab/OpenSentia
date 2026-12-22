// Resolve subpixels on device. A thread owns up to four interleaved RGB pixels.
@group(0) @binding(0) var<uniform> c: array<vec4f,UNIFORM_ROWS>;
@group(0) @binding(1) var hdr:texture_2d_array<f32>;
@group(0) @binding(2) var geom:texture_2d_array<f32>;
@group(0) @binding(3) var ids:texture_2d_array<f32>;
@group(0) @binding(4) var<storage,read_write> output:array<u32>;
@group(0) @binding(5) var<storage,read_write> extra:array<f32>;

fn resolve_at(p:vec2i,l:i32)->vec3f{
    let z=textureLoad(ids,p,l,0).x;
    var rgb=textureLoad(hdr,p,l,0).rgb;
    if z<=0. {return rgb;}
    if c[13].x>0. {
        var occlusion=0.;
        for(var i=0;i<8;i++){
            let t=f32(i)*.785398;
            let q=p+vec2i(round(vec2f(cos(t),sin(t))*4.*c[4].z));
            let d=textureLoad(ids,q,l,0).x;
            if d>0. && d<z-.001 && d>z-.2 {occlusion+=.125;}
        }
        rgb*=1.-c[13].x*occlusion;
    }
    if c[13].y>0. {
        let a=textureLoad(geom,p,l,0);
        let size=vec2f(textureDimensions(hdr));
        let base=CAMERA_BASE+u32(l)*CAMERA_COLS;
        let center=vec2f(c[base+2u].w,c[base+3u].w)*c[4].z;
        let f=vec2f(c[base].w,c[base+1u].w)*c[4].z;
        let xy=(vec2f(p)+.5-center)*vec2f(1.,-1.)/f;
        let pos=vec3f(xy.x,1.,xy.y)*z;
        let cam=mat3x3f(c[base].xyz,c[base+1u].xyz,c[base+2u].xyz);
        let r=reflect(normalize(pos),transpose(cam)*a.xyz);
        for(var i=1;i<=20;i++){
            let pt=pos+r*(f32(i)*.026);
            if pt.y<0.002 {break;}
            let uv=pt.xz/pt.y*f*vec2f(1.,-1.)+center;
            if any(uv<vec2f(0.)) || any(uv>=size){break;}
            let d=textureLoad(ids,vec2i(uv),l,0).x;
            if d>0. && pt.y>=d && pt.y-d<.035 && abs(d-z)>.006 {
                rgb=mix(rgb,textureLoad(hdr,vec2i(uv),l,0).rgb,c[13].y*(1.-a.w));break;
            }
        }
    }
    return mix(c[5].rgb,rgb,exp(-z*c[11].w));
}
fn pixel(id:u32)->vec3u{
    let wh=vec2u(c[4].xy);
    let scale=i32(c[4].z);
    let layer=i32(id/(wh.x*wh.y));
    var xy=vec2i(i32(id%wh.x),i32((id/wh.x)%wh.y));
    if any(c[14].xy!=vec2f(0.)){
        let center=c[4].xy*.5;
        let off=vec2f(xy)+.5-center;
        let d2=dot(off,off)/(c[2].w*c[2].w);
        xy=vec2i(floor(center+off*(1.+c[14].x*d2+c[14].y*d2*d2)));
    }
    let p=xy*scale;
    var color=vec3f(0.);
    for(var j=0;j<scale;j++){
        for(var i=0;i<scale;i++){ color+=resolve_at(p+vec2i(i,j),layer); }
    }
    color/=f32(scale*scale);
    let stride=u32(c[15].y);
    if stride>0u{
        let info=textureLoad(ids,p+scale/2,layer,0).xy;
        let n=stride*id;
        extra[n]=info.x;extra[n+1u]=info.y;
        if stride==5u {extra[n+2u]=color.r;extra[n+3u]=color.g;extra[n+4u]=color.b;}
    }
    let stride_world=wh.x*wh.y*u32(c[4].w);
    let world=id/stride_world;
    let key=bitcast<u32>(c[SEED_BASE+world/4u][world%4u]);
    return encode(color,id%stride_world,c[9].w,c[10].w,c[13].z,key);
}
fn pixel_count()->u32{return u32(c[4].x)*u32(c[4].y)*textureNumLayers(hdr);}
