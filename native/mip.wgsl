@group(0) @binding(0) var img:texture_2d<f32>;
@group(0) @binding(1) var s:sampler;
struct Point { @builtin(position) p:vec4f, @location(0) uv:vec2f }
@vertex fn vertex(@builtin(vertex_index) i:u32)->Point {
    let uv=vec2f(f32((i<<1u)&2u),f32(i&2u));
    return Point(vec4f(uv*vec2f(2.,-2.)+vec2f(-1.,1.),0.,1.),uv);
}
@fragment fn sample_color(v:Point)->@location(0) vec4f{
    return textureSampleLevel(img,s,v.uv,0.);
}
