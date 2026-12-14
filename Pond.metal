#include <metal_stdlib>
using namespace metal;
struct Params {
    float4 clock, eye, right, up, forward, sun;
    float4 drops[RING_COUNT];
};
constant float bedWidth=8.;
constant float receiver=.10;
constant float eta=1./1.333;
constexpr sampler linearSampler(coord::normalized, address::mirrored_repeat, filter::linear);
float2 rot(float2 p){return float2(.8*p.x-.6*p.y,.6*p.x+.8*p.y);}
float3 hash(float2 q){
    float3 p=fract(q.xyx*float3(.1031,.1030,.0973));
    p+=dot(p,p.yxz+33.33);
    return fract((p.xxy+p.yxx)*p.zyx);
}
float noise(float2 p) {
    float2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
    return mix(mix(hash(i).x,hash(i+float2(1,0)).x,f.x),mix(hash(i+float2(0,1)).x,hash(i+1.).x,f.x),f.y);
}
float fbm(float2 p) {
    float n=0.,amp=.5;
    for(int i=0;i<6;i++){n+=amp*noise(p);p=rot(p*2.11)+5.31;amp*=.51;}
    return n;
}
// Local ellipsoids in several independent size classes. Bake only once.
kernel void makeBed(texture2d<half,access::write> dest [[texture(0)]],uint2 gid [[thread_position_in_grid]]){
    float2 p=((float2(gid)+.5)/float(dest.get_width())-.5)*bedWidth;
    float m=fbm(p*3.+12.), vein=fbm(36.*p), grain=hash(float2(gid)).x;
    float h=.03+.115*m+.023*vein;
    float z=h;
    float3 albedo=float3(.58,.416,.244)*(.48+vein*.61+.27*grain);
    float density=fbm(p*1.15+9.);
    float margin=smoothstep(1.33,2.5,length(p*float2(.87,1.2)));
    float2 q=p;
    for(int layer=0;layer<6;layer++){
        float size=.023*pow(1.86,float(layer));
        q=rot(q)+3.215;
        float2 cell=q/size, base=floor(cell);
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            float2 id=base+float2(i,j);
            float3 seed=hash(id);
            float3 shape=hash(id+12.61);
            float r=(.09+.39*seed.z);
            // Taper the stone size through changes in sediment density.
            float abundance=density*2.65-.93-float(layer)*.135+margin*.46;
            r*=mix(smoothstep(-.26,.14,abundance-shape.z),1.,1.-step(.016,shape.z));
            if(r<.006)continue;
            float2 d=(cell-id-.08-.84*seed.xy)/r;
            float2 axis=normalize(shape.xy-.5+1e-5);
            d=float2(dot(d,axis),dot(d,float2(-axis.y,axis.x))*(1.+.88*shape.x));
            float v=1.-dot(d,d)+.42*(vein-.5);
            if(v<=0.)continue;
            float top=h+size*r*((.45+.52*shape.y)*sqrt(v)-.18);
            if(top<=z)continue;
            z=top;
            float3 tint=hash(id+34.43);
            albedo=mix(float3(.21,.237,.219),float3(.44,.287,.157),tint.x);
            albedo=mix(albedo,float3(.64,.58,.453),smoothstep(.6,1.,tint.y));
            albedo*=.22+1.13*tint.z;
            float line=abs(fbm(16.*p+seed.xy)-.43);
            albedo+=float3(.22,.19,.16)*(1.-smoothstep(.006,.024,line))*step(.6,shape.y);
            albedo*=.56+.76*vein+.13*grain;
        }
    }
    // Larger cobbles gathered toward the banks.
    for(int i=0;i<24;i++){
        float3 seed=hash(float2(i+93,1));
        float a=6.283185*(float(i)+seed.x*.81)/24.;
        float2 center=float2(1.8*cos(a),1.30*sin(a))*(.83+.39*seed.y);
        float radius=.105+.196*seed.z;
        float2 v=(p-center)/radius;
        v.y+=.36*sin(float(i)*37.)*v.x;
        v.y*=1.32;
        float k=1.-dot(v,v)+.57*(m-.5)+.22*(vein-.5);
        if(k<=0.)continue;
        float top=h+radius*(.81*sqrt(k)-.13)+.024*(vein-.5);
        if(top<=z)continue;
        z=top;
        float3 base=mix(float3(.098,.091,.079),float3(.48,.42,.315),seed.x);
        float strata=fbm(5.*p+seed.xy);
        base*=.42+.85*vein+.29*grain+.19*cos(38.*strata);
        float moss=smoothstep(.48,.65,m*.54+vein*.36+grain*.1);
        albedo=mix(base,float3(.13,.165,.042)*(.41+grain),moss);
    }
    dest.write(half4(float4(albedo,z)),gid);
}

// A directional wave spectrum, with analytic first derivatives for refraction.
kernel void makeWater(texture2d<half,access::write> out [[texture(0)]],constant Params& u [[buffer(0)]],uint2 gid [[thread_position_in_grid]]){
    float2 p=(float2(gid)/float(out.get_width()-1)-.5)*u.eye.w;
    float t=u.clock.x;
    float3 field=0.;
    for(int i=0;i<32;i++){
        float fi=float(i), a=fi*2.39996+sin(fi*13.1)*.35;
        float2 d=float2(cos(a),sin(a));
        float k=12.*exp2(fi*.077);
        float phase=k*dot(d,p)-sqrt(9.81*k)*t*.285+fi*fi;
        float slope=.029*(1.-.49*smoothstep(40.,67.,k));
        field+=float3(d*cos(phase),sin(phase)/k)*slope;
    }
    field*=u.clock.z;
    for(int i=0;i<RING_COUNT;i++){
        float4 drop=u.drops[i];
        float age=t-drop.z;
        if(drop.w==0.||age<0.||age>6.)continue;
        float2 v=p-drop.xy;
        float r=sqrt(dot(v,v)+.00001);
        float x=r-age*.66, width=.102+.100*age;
        float amp=.010*drop.w*exp(-.98*age-x*x/(width*width))*smoothstep(0.,.055,age);
        float phase=54.*x-4.*age;
        field.z+=amp*cos(phase);
        field.xy-=amp*(54.*sin(phase)+2.*x/(width*width)*cos(phase))*v/r;
    }
    out.write(half4(float4(field,1)),gid);
}
struct Ray {float4 position [[position]];float2 source;};
vertex Ray sunRay(uint id [[vertex_id]],constant Params &u [[buffer(0)]],texture2d<half,access::read> water [[texture(0)]]){
    uint n=water.get_width();
    uint2 coord=uint2(id%n,id/n);
    float2 p=float2(coord)/float(n-1)-.5;
    float3 w=float3(water.read(coord).xyz);
    // Resolve short waves in the sunlight pass only. Their small heights
    // barely move the surface, but their curvature splits the larger folds.
    float t=u.clock.x;
    float2 fine=0.;
    for(int i=0;i<10;i++){
        float a=2.4*i+.82;
        float2 d=float2(cos(a),sin(a));
        float k=68.+7.*i;
        float phase=k*dot(d,p*u.eye.w)-sqrt(9.81*k)*t*.285+float(i*i);
        float slope=.0105*82./k;
        fine+=d*cos(phase)*slope;
    }
    w.xy+=fine*u.clock.z;
    float3 dir=refract(-u.sun.xyz,normalize(float3(-w.xy,1)),eta);
    float2 hit=p+(receiver-u.clock.y-w.z)*dir.xy/dir.z/u.eye.w;
    return {float4(hit*float2(2,-2),0,1),p};
}
// Screen derivatives of the inverse map give incident area per receiver area.
// Folded triangles all contribute via additive blending.
fragment half flux(Ray in [[stage_in]]){
    float2 a=dfdx(in.source)*float(LIGHT_SIZE),b=dfdy(in.source)*float(LIGHT_SIZE);
    return half(min(abs(a.x*b.y-a.y*b.x),18.));
}
struct Screen {float4 position [[position]];float2 uv;};
vertex Screen fullscreen(uint id [[vertex_id]]){
    float2 p=float2(id==1?3.:-1.,id==2?3.:-1.);
    return {float4(p,0,1),p};
}
float4 floorAt(texture2d<half> bed,float2 p){return float4(bed.sample(linearSampler,p/bedWidth+.5));}
float3 wavesAt(texture2d<half> water,float2 p,float span) {
    float n=float(water.get_width());
    return float3(water.sample(linearSampler,p/span*((n-1.)/n)+.5).xyz);
}
// Offset the three soft filter centers slightly along the sunlight direction
// to approximate dispersion while sharing the same nine light samples.
float3 caustic(texture2d<half> light,float2 p,float2 shift,float span){
    float2 q=p/span+.5;
    float3 sum=0.;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        float2 delta=float2(i,j);
        float w=(i==0?2.:1.)*(j==0?2.:1.);
        float v=float(light.sample(linearSampler,q+delta*.78/float(LIGHT_SIZE)).r);
        float offset=dot(delta,shift);
        sum+=v*w*float3(1.-offset,1.,1.+offset);
    }
    return sum/16.;
}
float3 film(float3 c) {
    c=max(c,0.);
    c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);
    return pow(saturate(c),float3(.4545));
}
// Leaf centers, radii and orientation on the water plane.
constant float4 pads[]={
    {1.56,.78,.22,3.8},{1.32,.65,.14,5.4},{1.73,.46,.195,1.35},
    {1.08,.81,.10,3.2},{1.36,.33,.109,2.4},{1.12,.49,.067,.4},
    {1.51,.22,.063,2.6},{1.36,.93,.125,4.5},{1.73,.94,.14,2.7},
    {-1.23,-1.22,.165,-.9},{-1.01,-1.08,.121,3.2},{-1.065,-1.34,.095,0.7},
    {-1.37,-.98,.12,3.5},{-.852,-1.278,.053,1.9},{-1.09,-.87,.051,4.9},
    {-.66,1.29,.172,1.1},{-.91,1.16,.094,5.}, {-.49,1.06,.097,4.},
    {1.96,-.74,.205,.1},{2.17,-.94,.18,1.3},{1.76,-.86,.067,3.2}
};
float3 plants(float3 c,float2 p,constant Params& u){

    if(abs(p.x)<.67&&abs(p.y)<.86)return c;
    for(int i=0;i<int(sizeof(pads)/sizeof(float4));i++){
        float4 leaf=pads[i];
        float2 offset=p-leaf.xy;
        if(dot(offset,offset)>pow(leaf.z*1.3+.014,2.))continue;
        float seed=float(i)*43.1;
        float time=u.clock.x*.38;
        leaf.xy+=.008*u.clock.z*float2(cos(time+seed),sin(time*.75+seed));
        float2 q=(p-leaf.xy)/leaf.z;

        if(dot(q,q)>1.6)continue;
        float2 axis=float2(cos(leaf.w+.03*sin(time)),sin(leaf.w+.03*sin(time)));
        q=float2(dot(axis,q),dot(float2(-axis.y,axis.x),q)*1.08);
        float a=atan2(q.y,q.x);
        float r=length(q);
        float edge=1.+.018*sin(13.*a+seed)+.012*cos(a*23.)+.052*cos(4.*a+seed)+.006*sin(a*55.);
        float notch=q.x*(.15+.12*sin(seed))-abs(q.y+.035*q.x*sin(6.*q.x+seed));
        float d=max(r-edge,notch);
        if(d>.096)continue;
        float bank=1.-smoothstep(.01,.096,abs(d));
        c*=1.-bank*.64;
        c+=float3(.107,.165,.138)*(1.-smoothstep(.002,.022,abs(d-.032)))*(.47+.4*sin(6.*a+seed));
        if(d>.018)continue;
        float grain=fbm(q*9.+seed);
        float mottling=fbm(q*2.7+seed);
        float sector=a*8.+.28*sin(a*5.+seed)+.26*sin(6.*r);
        float vein=exp(-abs(sin(sector))*r*19.);
        float branches=exp(-abs(sin(2.*sector+sin(24.*r)))*11.);
        float3 pigment=mix(float3(.021,.076,.026),float3(.19,.315,.048),saturate(.8*mottling+.32*cos(seed)+.18));
        pigment*=.48+.75*grain+.25*r+.115*sin(sector*2.);
        pigment+=float3(.22,.22,.051)*(.52*vein+.22*branches+.43*smoothstep(-.05,.0,d)+.85*exp(-17.*r));
        float lightness=.73+.36*dot(q,axis)+.19*cos(3.*a+seed)*r+.28*smoothstep(.32,.63,mottling);
        float lit=smoothstep(.31,.60,fbm(3.5*p+u.sun.xy*1.4));
        float3 col=pigment*lightness*(.36+.68*lit);
        col+=float3(.034,.087,.124)*(.3+.45*sin(3.*a+seed)*r+.38*grain);
        // Small beads of water catch the sun on the waxy upper surface.
        for(int j=0;j<6;j++){
            float3 h=hash(float2(i+1,j+1));
            float2 v=(q-(h.xy-.5)*1.37)/(.011+.034*h.z);
            float m=length(v);
            if(m<1.)col=col*(.39+1.3*saturate(v.y))+.86*exp(-13.*length(v-float2(-.32,.39)))+float3(.27)*pow(m,8.);
        }
        float aa=.0022/leaf.z;
        c=mix(c,col,1.-smoothstep(-aa,aa,d));
    }
    return c;
}
fragment float4 scene(Screen in [[stage_in]],constant Params &u [[buffer(0)]],
    texture2d<half> water [[texture(0)]],texture2d<half> light [[texture(1)]],texture2d<half> bed [[texture(2)]]) {
    float3 eye=u.eye.xyz;
    float3 rd=normalize(u.forward.xyz+u.right.xyz*in.uv.x*u.clock.w+u.up.xyz*in.uv.y);
    float level=u.clock.y;
    float3 surface=eye+rd*((level-eye.z)/rd.z);
    for(int i=0;i<2;i++)surface=eye+rd*((level+wavesAt(water,surface.xy,u.eye.w).z-eye.z)/rd.z);
    float3 field=wavesAt(water,surface.xy,u.eye.w);
    float3 n=normalize(float3(-field.xy,1.));
    // A gentler camera normal keeps fine details legible. The sun uses the full gradient.
    float3 ray=refract(rd,normalize(float3(-field.xy*.33,1.)),eta);
    float3 hit=surface;
    float start=min(.40,level);
    float upper=start,lower=0.;
    // Concentrate ray samples near sand level to resolve small pebbles.
    for(int i=0;i<16;i++){
        float fraction=float(i)/16.;
        float z=start*(1.-fraction)*(1.-.48*fraction);
        float2 p=surface.xy+ray.xy*((z-surface.z)/ray.z);
        if(floorAt(bed,p).w>z){lower=z;break;}
        upper=z;
    }
    for(int i=0;i<5;i++){
        float z=(upper+lower)*.5;
        float2 p=surface.xy+ray.xy*((z-surface.z)/ray.z);
        if(floorAt(bed,p).w>z)lower=z;else upper=z;
    }
    hit=surface+ray*((upper-surface.z)/ray.z);
    float4 floorTex=floorAt(bed,hit.xy);
    float2 dx=float2(.0025,0),dy=dx.yx;
    float3 normal=normalize(float3(floorAt(bed,hit.xy-dx).a-floorAt(bed,hit.xy+dx).a,
                                floorAt(bed,hit.xy-dy).a-floorAt(bed,hit.xy+dy).a,.005));
    float3 sun=u.sun.xyz;
    float3 L=-refract(-sun,float3(0,0,1),eta);
    float shadow=1.;
    for(int i=1;i<=14;i++){
        float3 pt=hit+L*(float(i*i)*.0017+.002);
        shadow=min(shadow,smoothstep(-.006,.001,pt.z-floorAt(bed,pt.xy).w));
    }
    float ao=0.;
    for(int i=0;i<8;i++){
        float a=float(i)*2.39996;
        float d=.011*float(i+1);
        ao+=saturate((floorAt(bed,hit.xy+float2(cos(a),sin(a))*d).w-hit.z)/d);
    }
    ao=exp(-.39*ao);
    // Project the rock back to the receiver plane along the mean refracted ray.
    float2 projected=hit.xy+(receiver-hit.z)*L.xy/L.z;
    float3 focus=caustic(light,projected,L.xy*.88,u.eye.w);
    float3 direct=float3(1.39,1.22,1.005)*pow(focus,1.10)*shadow*saturate(dot(normal,L));
    float2 canopy=hit.xy+L.xy*(1.2-hit.z)/L.z;
    float shade=fbm(canopy*2.65);
    float shadeMask=smoothstep(.51,.79,min(.80,.52*length(hit.xy*float2(.78,1.10)))+.99*(shade-.5));
    direct*=mix(1.,.035,shadeMask);
    float2 shadePos=hit.xy+L.xy*(level-hit.z)/L.z;
    if(abs(shadePos.x)>.67||abs(shadePos.y)>.86)
    for(int i=0;i<int(sizeof(pads)/sizeof(float4));i++){
        float4 leaf=pads[i];
        direct*=mix(.04,1.,smoothstep(leaf.z-.019,leaf.z+.019,distance(shadePos,leaf.xy)));
    }
    float3 color=floorTex.rgb*(direct+float3(.074,.126,.15)*ao)*ao;
    float dist=length(hit-surface)+(surface.z-hit.z)/L.z;
    float3 through=exp(-float3(.685,.365,.29)*dist);
    color=mix(float3(.001,.054,.067),color,through);
    float2 micro=float2(noise(surface.xy*103.+u.clock.x),noise(rot(surface.xy)*131.-u.clock.x))-.5;
    float3 refl=reflect(rd,normalize(n+float3(micro*.022*u.clock.z,0.)));
    float3 sky=mix(float3(1.5,1.93,2.25),float3(.33,.66,1.07),saturate(refl.z));
    float canopyHeight=fbm(refl.xy*4.5)+.56-refl.z*.76;
    float tree=smoothstep(.35,.47,canopyHeight);
    sky=mix(sky,float3(.044,.111,.064),tree);
    sky+=float3(190.,152.,109.)*pow(saturate(dot(refl,sun)),9500.)+float3(1.7,1.48,.94)*pow(saturate(dot(refl,sun)),230.);
    float fresnel=.021+.979*pow(1.-saturate(dot(n,-rd)),5.);
    color=mix(color,sky,fresnel);
    color*=1.-.14*dot(in.uv,in.uv);
    color=plants(color,eye.xy+rd.xy*((level-eye.z)/rd.z),u);
    return float4(film(color*1.17),1.);
}
