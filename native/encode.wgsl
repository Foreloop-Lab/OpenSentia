fn hash(x:u32)->f32{
    var k=x;
    k=(k^(k>>16u))*0x7feb352du;
    k=(k^(k>>15u))*0x846ca68bu;
    return (f32(k^(k>>16u))+.5)/4294967296.;
}
fn gaussian(x:u32)->f32{
    return sqrt(-2.*log(max(1e-9,hash(x))))*cos(6.2831853*hash(x^0xbc42fd23u));
}
fn encode(input:vec3f,id:u32,exposure:f32,tone:f32,noise:f32,key:u32)->vec3u{
    var color=input;
    color=max(vec3f(0.),color*exposure);
    if tone==1.{color=color/(1.+color);}
    if tone==2.{color=(color*(2.51*color+.03))/(color*(2.43*color+.59)+.14);}
    color=clamp(color,vec3f(0.),vec3f(1.));
    color=select(1.055*pow(color,vec3f(1./2.4))-.055,12.92*color,color<=vec3f(.0031308));
    var codes=color*255.;
    if noise>0.{
        let seed=id*3u+key;
        codes+=vec3f(gaussian(seed),gaussian(seed+1u),gaussian(seed+2u))*noise;
    }
    return vec3u(clamp(round(codes),vec3f(0.),vec3f(255.)));
}
@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) gid:vec3u){
    let start=4u*(gid.x+gid.y*65536u);
    let count=pixel_count();
    if start>=count{return;}
    var packed=array<u32,3>(0u,0u,0u);
    for(var i=0u;i<min(4u,count-start);i++){
        let rgb=pixel(start+i);
        for(var j=0u;j<3u;j++){
            let byte=i*3u+j;
            packed[byte/4u]|=rgb[j]<<((byte%4u)*8u);
        }
    }
    for(var i=0u;i<3u;i++){
        if start*3u+i*4u<count*3u{output[start/4u*3u+i]=packed[i];}
    }
}
