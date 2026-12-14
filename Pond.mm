#import <Cocoa/Cocoa.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/QuartzCore.h>
#include <simd/simd.h>
#include <algorithm>
#include <vector>
#include <cmath>
using namespace simd;
constexpr int grid = 704, lightSize = 1792, bedSize = 4096, rings = 12;
struct Params {
    float4 clock;  // seconds, water level, wave energy, aspect
    float4 eye, right, up, forward, sun; // eye.w holds the simulated patch width
    float4 drops[rings];
};
struct State {
    float time=3.2, depth=.68, waves=1, strength=1, sunAngle=122, altitude=51;
    float yaw=0, pitch=57, distance=3.18, x=0, y=0;
    bool paused=false;
    int next=0;
    Params p{};
    void update(float aspect) {
        constexpr float rad=M_PI/180;
        float a=yaw*rad, b=pitch*rad, s=sunAngle*rad, e=altitude*rad;
        float3 r={cosf(a),sinf(a),0}, f={-sinf(a)*cosf(b),cosf(a)*cosf(b),-sinf(b)};
        // Cap the horizontal field of view in very wide windows.
        float3 center={x,y,depth*.5f};
        float scale=.36f*std::min(1.f,1.95f/aspect);
        p.eye=simd_make_float4(center-f*distance,0);
        p.right=simd_make_float4(r*scale,0);
        p.up=simd_make_float4(cross(r,f)*scale,0);
        p.forward=simd_make_float4(f,0);
        p.sun={cosf(s)*cosf(e),sinf(s)*cosf(e),sinf(e),0};
        p.clock={time,depth,waves,aspect};
        // Extend the simulated patch when a wide, low camera sees past its edges.
        p.eye.w=7.2f;
        for(float u:{-1.f,1.f})for(float v:{-1.f,1.f}){
            float3 pt=surfacePoint(u,v);
            p.eye.w=std::max(p.eye.w,2.f*std::max(fabsf(pt.x),fabsf(pt.y))+.4f);
        }
    }
    float3 surfacePoint(float u,float v) const {
        float3 d=p.forward.xyz+p.right.xyz*(u*p.clock.w)+p.up.xyz*v;
        return p.eye.xyz+d*((depth-p.eye.z)/d.z);
    }
    void drop(float u,float v) {
        float3 pt=surfacePoint(u,v);
        p.drops[next]={pt.x,pt.y,time-.025f,strength};
        next=(next+1)%rings;
    }
};

static void fail(NSString *message) {
    NSLog(@"%@",message);
    exit(1);
}
struct Pond {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> bedPass, wavePass;
    id<MTLRenderPipelineState> lightPass, viewPass;
    id<MTLTexture> bed, water, light;
    id<MTLBuffer> triangles;
    State state;
    id<MTLTexture> texture(int w,int h,MTLPixelFormat format, MTLTextureUsage usage,bool shared=false) {
        auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        d.usage=usage;
        d.storageMode=shared?MTLStorageModeShared:MTLStorageModePrivate;
        return [dev newTextureWithDescriptor:d];
    }
    id<MTLComputePipelineState> kernel(NSString *name) {
        NSError *error=nil;
        auto k=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        if(!k) fail(error.localizedDescription);
        return k;
    }
    id<MTLRenderPipelineState> pipeline(NSString* vs,NSString* fs,MTLPixelFormat format,bool additive) {
        auto d=[MTLRenderPipelineDescriptor new];
        d.vertexFunction=[lib newFunctionWithName:vs];
        d.fragmentFunction=[lib newFunctionWithName:fs];
        auto c=d.colorAttachments[0];
        c.pixelFormat=format;
        if(additive) {
            c.blendingEnabled=YES;
            c.sourceRGBBlendFactor=MTLBlendFactorOne;
            c.destinationRGBBlendFactor=MTLBlendFactorOne;
        }
        NSError *error=nil;
        auto rp=[dev newRenderPipelineStateWithDescriptor:d error:&error];
        if(!rp)fail(error.localizedDescription);
        return rp;
    }
    void compute(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pass,id<MTLTexture> dest) {
        auto c=[cb computeCommandEncoder];
        [c setComputePipelineState:pass];
        [c setTexture:dest atIndex:0];
        [c setBytes:&state.p length:sizeof(Params) atIndex:0];
        [c dispatchThreads:MTLSizeMake(dest.width,dest.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [c endEncoding];
    }
    Pond() {
        dev=MTLCreateSystemDefaultDevice();
        if(!dev)fail(@"Metal GPU unavailable");
        queue=[dev newCommandQueue];
        NSError *error=nil;
        NSString *path=[[NSBundle mainBundle] pathForResource:@"Pond" ofType:@"metal"];
        NSString *src=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
        if(!src)fail(error.localizedDescription);
        auto options=[MTLCompileOptions new];
        options.preprocessorMacros=@{@"LIGHT_SIZE":@(lightSize), @"RING_COUNT":@(rings)};
        lib=[dev newLibraryWithSource:src options:options error:&error];
        if(!lib)fail(error.localizedDescription);
        bedPass=kernel(@"makeBed"); wavePass=kernel(@"makeWater");
        lightPass=pipeline(@"sunRay",@"flux",MTLPixelFormatR16Float,true);
        viewPass=pipeline(@"fullscreen",@"scene",MTLPixelFormatBGRA8Unorm,false);
        bed=texture(bedSize,bedSize,MTLPixelFormatRGBA16Float,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
        water=texture(grid+1,grid+1,MTLPixelFormatRGBA16Float,MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite);
        light=texture(lightSize,lightSize,MTLPixelFormatR16Float,MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead);
        std::vector<uint32_t> idx;
        idx.reserve(grid*grid*6);
        for(int j=0;j<grid;j++)for(int i=0;i<grid;i++){
            uint32_t a=j*(grid+1)+i,b=a+grid+1;
            idx.insert(idx.end(),{a,a+1,b,b,a+1,b+1});
        }
        triangles=[dev newBufferWithBytes:idx.data() length:idx.size()*4 options:MTLResourceStorageModeShared];
        auto cb=[queue commandBuffer];
        compute(cb,bedPass,bed);
        [cb commit];
    }
    id<MTLRenderCommandEncoder> beginPass(id<MTLCommandBuffer> cb,id<MTLTexture> dest,id<MTLRenderPipelineState> pipe){
        auto d=[MTLRenderPassDescriptor renderPassDescriptor];
        auto c=d.colorAttachments[0];
        c.texture=dest;c.loadAction=MTLLoadActionClear;c.storeAction=MTLStoreActionStore;
        auto enc=[cb renderCommandEncoderWithDescriptor:d];
        [enc setRenderPipelineState:pipe];
        [enc setVertexBytes:&state.p length:sizeof(Params) atIndex:0];
        [enc setFragmentBytes:&state.p length:sizeof(Params) atIndex:0];
        return enc;
    }
    id<MTLCommandBuffer> draw(id<MTLTexture> target,id<CAMetalDrawable> drawable=nil) {
        state.update(float(target.width)/target.height);
        auto cb=[queue commandBuffer];
        compute(cb,wavePass,water);
        auto e=beginPass(cb,light,lightPass);
        [e setVertexTexture:water atIndex:0];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:grid*grid*6 indexType:MTLIndexTypeUInt32 indexBuffer:triangles indexBufferOffset:0];
        [e endEncoding];
        e=beginPass(cb,target,viewPass);
        [e setFragmentTexture:water atIndex:0];[e setFragmentTexture:light atIndex:1];[e setFragmentTexture:bed atIndex:2];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        if(drawable)[cb presentDrawable:drawable];
        [cb commit];
        return cb;
    }
    void benchmark() {
        auto t=texture(1808,1130,MTLPixelFormatBGRA8Unorm,MTLTextureUsageRenderTarget);
        std::vector<double> times;
        for(int i=0;i<70;i++) {
            state.time+=1.f/60.f;
            if(i==10)state.drop(0,0);
            auto cb=draw(t);
            [cb waitUntilCompleted];
            if(cb.error)fail(cb.error.localizedDescription);
            if(i>=10)times.push_back((cb.GPUEndTime-cb.GPUStartTime)*1000);
        }
        std::sort(times.begin(),times.end());
        NSLog(@"%@ 1808 × 1130, 60 frames with ripple, median %.2f ms, p95 %.2f ms GPU",dev.name,times[30],times[56]);
    }
    bool capture(NSString *path,int w,int h) {
        auto t=texture(w,h,MTLPixelFormatBGRA8Unorm,MTLTextureUsageRenderTarget,true);
        auto cb=draw(t);
        [cb waitUntilCompleted];
        if(cb.error)fail(cb.error.localizedDescription);
        auto rep=[[NSBitmapImageRep alloc] initWithBitmapDataPlanes:NULL pixelsWide:w pixelsHigh:h bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:w*4 bitsPerPixel:32];
        unsigned char *data=rep.bitmapData;
        [t getBytes:data bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
        for(int i=0;i<w*h*4;i+=4)std::swap(data[i],data[i+2]);
        return [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:path atomically:YES];
    }
};

#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

struct Control {
    NSString *name;
    float State::*member;
    float low,high;
    NSString *format;
};
static const Control controls[]={
    {@"Wave intensity",&State::waves,0,1.65,@"%.2f×"},
    {@"Ripple strength",&State::strength,.2,2,@"%.2f×"},
    {@"Water level",&State::depth,.41,1.05,@"%.2f m"},
    {@"Sun direction",&State::sunAngle,0,360,@"%.0f°"},
    {@"Sun elevation",&State::altitude,22,88,@"%.0f°"}
};
constexpr int controlCount=sizeof(controls)/sizeof(Control);

@interface PondView : MTKView <MTKViewDelegate> {
    Pond *_pond;
    double _last;
    double _pixelBudget;
    int _frameNumber;
    id<MTLCommandBuffer> _sample;
    NSPoint _anchor;
    BOOL _dragging;
    NSVisualEffectView *_toolbar, *_panel;
    NSButton *_playButton;
    NSSlider *_sliders[controlCount];
    NSTextField *_values[controlCount];
}
-(instancetype)initWithFrame:(NSRect)frame pond:(Pond*)pond;
@end

@implementation PondView
-(BOOL)acceptsFirstResponder {return YES;}
-(BOOL)acceptsFirstMouse:(NSEvent*)event {return YES;}
-(NSVisualEffectView*)glass:(NSRect)frame {
    auto view=[[NSVisualEffectView alloc] initWithFrame:frame];
    view.blendingMode=NSVisualEffectBlendingModeWithinWindow;
    view.material=NSVisualEffectMaterialHUDWindow;
    view.state=NSVisualEffectStateActive;
    view.appearance=[NSAppearance appearanceNamed:NSAppearanceNameVibrantDark];
    view.autoresizingMask=NSViewMinXMargin|NSViewMinYMargin;
    view.wantsLayer=YES;
    view.layer.cornerRadius=16;
    view.layer.masksToBounds=YES;
    view.layer.borderWidth=.65;
    view.layer.borderColor=[NSColor colorWithWhite:1 alpha:.2].CGColor;
    [self addSubview:view];
    return view;
}
-(NSTextField*)label:(NSString*)text rect:(NSRect)rect {
    auto l=[NSTextField labelWithString:text];
    l.frame=rect;
    l.font=[NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
    l.textColor=NSColor.whiteColor;
    [_panel addSubview:l];
    return l;
}
-(NSButton*)tool:(NSString*)icon hint:(NSString*)hint at:(int)x action:(SEL)action {
    auto b=[NSButton buttonWithImage:[NSImage imageWithSystemSymbolName:icon accessibilityDescription:hint] target:self action:action];
    b.frame=NSMakeRect(x,2,34,32);
    b.bordered=NO;
    b.toolTip=hint;
    b.contentTintColor=NSColor.whiteColor;
    [_toolbar addSubview:b];
    return b;
}
-(void)sync {
    for(int i=0;i<controlCount;i++){
        float value=_pond->state.*(controls[i].member);
        _sliders[i].floatValue=value;
        _values[i].stringValue=[NSString stringWithFormat:controls[i].format,value];
    }
    NSString *tip=_pond->state.paused?@"Resume (Space)":@"Pause (Space)";
    _playButton.image=[NSImage imageWithSystemSymbolName:_pond->state.paused?@"play.fill":@"pause.fill" accessibilityDescription:tip];
    _playButton.toolTip=tip;
}
-(instancetype)initWithFrame:(NSRect)frame pond:(Pond*)pond {
    if((self=[super initWithFrame:frame device:pond->dev])){
        _pond=pond;
        _pixelBudget=2050000;
        self.colorPixelFormat=MTLPixelFormatBGRA8Unorm;
        self.autoResizeDrawable=NO;
        self.preferredFramesPerSecond=60;
        self.delegate=self;
        float w=frame.size.width,h=frame.size.height;
        _toolbar=[self glass:NSMakeRect(w-130,h-52,114,36)];
        _playButton=[self tool:@"pause.fill" hint:@"Pause (Space)" at:4 action:@selector(togglePause:)];
        [self tool:@"camera" hint:@"Save frame (⌘S)" at:40 action:@selector(saveFrame:)];
        [self tool:@"slider.horizontal.3" hint:@"Pond settings (H)" at:76 action:@selector(settings:)];
        _panel=[self glass:NSMakeRect(w-288,h-62-380,272,380)];
        _panel.hidden=YES;
        auto heading=[self label:@"Pond settings" rect:NSMakeRect(18,339,156,24)];
        heading.font=[NSFont systemFontOfSize:17 weight:NSFontWeightSemibold];
        auto reset=[NSButton buttonWithTitle:@"Reset" target:self action:@selector(reset:)];
        reset.frame=NSMakeRect(189,338,72,26);
        reset.toolTip=@"Reset camera, water and light (R)";
        [_panel addSubview:reset];
        for(int i=0;i<controlCount;i++){
            auto &c=controls[i];
            int y=304-i*53;
            [self label:c.name rect:NSMakeRect(18,y,160,18)];
            _values[i]=[self label:@"" rect:NSMakeRect(179,y,75,18)];
            _values[i].alignment=NSTextAlignmentRight;
            _values[i].font=[NSFont monospacedDigitSystemFontOfSize:12 weight:NSFontWeightRegular];
            _values[i].textColor=[NSColor colorWithRed:.7 green:.92 blue:.9 alpha:1];
            auto slider=[NSSlider sliderWithValue:0 minValue:c.low maxValue:c.high target:self action:@selector(adjust:)];
            slider.frame=NSMakeRect(16,y-23,240,22);
            slider.trackFillColor=[NSColor colorWithRed:.46 green:.84 blue:.76 alpha:1];
            slider.continuous=YES;
            slider.tag=i;
            [slider setAccessibilityLabel:c.name];
            [_panel addSubview:slider];
            _sliders[i]=slider;
        }
        auto hint=[self label:@"Click for ripples  ·  Drag to orbit\nScroll to zoom  ·  Option-drag to pan" rect:NSMakeRect(18,15,240,38)];
        hint.maximumNumberOfLines=2;
        hint.font=[NSFont systemFontOfSize:12];
        hint.textColor=[NSColor colorWithWhite:1 alpha:.76];
        [self sync];
    }
    return self;
}
-(void)setFrameSize:(NSSize)size {
    [super setFrameSize:size];
    if(_pond&&self.paused)[self draw];
}
-(void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {}
-(void)drawInMTKView:(MTKView*)view {
    NSSize s=[self convertSizeToBacking:self.bounds.size];
    if(s.width<1||s.height<1)return;
    double budget=self.paused?2050000:_pixelBudget;
    double k=std::min(1.,sqrt(budget/(s.width*s.height)));
    CGSize size=CGSizeMake(round(s.width*k),round(s.height*k));
    if(!CGSizeEqualToSize(self.drawableSize,size))self.drawableSize=size;
    auto drawable=self.currentDrawable;
    if(!drawable)return;
    double now=CACurrentMediaTime();
    if(_last&&!_pond->state.paused)_pond->state.time+=std::min(now-_last,.05);
    _last=now;
    auto cb=_pond->draw(drawable.texture,drawable);
    // Sample completed frames without blocking. Hysteresis limits changes
    // near the target. Only the live preview adapts to GPU load.
    if(!self.paused&&++_frameNumber%45==0){
        if(_sample.status==MTLCommandBufferStatusCompleted){
            double ms=1000.*(_sample.GPUEndTime-_sample.GPUStartTime);
            if(ms>19.)_pixelBudget=std::max(1150000.,_pixelBudget-300000.);
            if(ms<11.)_pixelBudget=std::min(2050000.,_pixelBudget+300000.);
        }
        _sample=cb;
    }
}
-(void)refresh {
    if(self.paused)[self draw];
}
-(void)adjust:(NSSlider*)slider {
    int i=int(slider.tag);
    _pond->state.*(controls[i].member)=slider.floatValue;
    _values[i].stringValue=[NSString stringWithFormat:controls[i].format,slider.floatValue];
    [self refresh];
}
-(void)settings:(id)sender {
    _panel.hidden=!_panel.hidden;
    _toolbar.hidden=NO;
    [self.window makeFirstResponder:self];
}
-(void)togglePause:(id)sender {
    self.paused=_pond->state.paused=!_pond->state.paused;
    _last=0;
    [self sync];
    [self refresh];
}
-(void)reset:(id)sender {
    _pond->state=State{};
    _pond->state.paused=self.paused;
    [self sync];
    [self refresh];
}
-(void)saveFrame:(id)sender {
    auto dialog=[NSSavePanel savePanel];
    dialog.allowedContentTypes=@[UTTypePNG];
    dialog.nameFieldStringValue=@"Sunpool.png";
    State snapshot=_pond->state;
    double aspect=self.bounds.size.width/self.bounds.size.height;
    int width=round(2560*std::min(1.,aspect)),height=round(width/aspect);
    [dialog beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result){
        if(result!=NSModalResponseOK)return;
        State live=self->_pond->state;
        self->_pond->state=snapshot;
        bool ok=self->_pond->capture(dialog.URL.path,width,height);
        self->_pond->state=live;
        if(!ok)NSBeep();
    }];
}
-(void)mouseDown:(NSEvent*)event {
    [self.window makeFirstResponder:self];
    _anchor=event.locationInWindow;
    _dragging=NO;
}
-(void)mouseDragged:(NSEvent*)event {
    NSPoint pt=event.locationInWindow;
    if(!_dragging&&hypot(pt.x-_anchor.x,pt.y-_anchor.y)<3)return;
    _dragging=YES;
    auto &s=_pond->state;
    if(event.modifierFlags&NSEventModifierFlagOption){
        float a=s.yaw*M_PI/180.f,k=s.distance*.72/self.bounds.size.height;
        float dx=event.deltaX*k,dy=event.deltaY*k/sinf(s.pitch*M_PI/180.f);
        s.x=std::clamp(s.x-dx*cosf(a)-dy*sinf(a),-.86f,.86f);
        s.y=std::clamp(s.y-dx*sinf(a)+dy*cosf(a),-.86f,.86f);
    }else{
        s.yaw=fmodf(s.yaw-event.deltaX*.25f,360);
        s.pitch=std::clamp(s.pitch+float(event.deltaY)*.21f,40.f,89.f);
    }
    [self refresh];
}
-(void)mouseUp:(NSEvent*)event {
    if(_dragging)return;
    NSPoint pt=[self convertPoint:event.locationInWindow fromView:nil];
    auto size=self.bounds.size;
    auto &s=_pond->state;
    s.update(size.width/size.height);
    s.drop(pt.x*2/size.width-1,pt.y*2/size.height-1);
    [self refresh];
}
-(void)zoom:(float)factor {
    auto &s=_pond->state;
    s.distance=std::clamp(s.distance*factor,1.55f,4.55f);
    [self refresh];
}
-(void)scrollWheel:(NSEvent*)event {
    [self zoom:expf(-event.scrollingDeltaY*(event.hasPreciseScrollingDeltas?.0045f:.075f))];
}
-(void)magnifyWithEvent:(NSEvent*)event {[self zoom:expf(-event.magnification)];}
-(void)keyDown:(NSEvent*)event {
    NSString *key=event.charactersIgnoringModifiers.lowercaseString;
    if([key isEqual:@" "])[self togglePause:nil];
    else if([key isEqual:@"h"])[self settings:nil];
    else if([key isEqual:@"r"])[self reset:nil];
    else if([key isEqual:@"-"])[self zoom:1.1];
    else if([key isEqual:@"="]||[key isEqual:@"+"])[self zoom:1/1.1];
    else if([key isEqual:@"i"]){_toolbar.hidden=!_toolbar.hidden;_panel.hidden=YES;}
    else if(event.keyCode==53)_panel.hidden=YES;
    else [super keyDown:event];
}
@end

@interface AppDelegate : NSObject <NSApplicationDelegate>
@property (strong) NSWindow *window;
@property (assign) Pond *renderer;
@end
@implementation AppDelegate
-(BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender{return YES;}
-(void)applicationDidFinishLaunching:(NSNotification*)notification {
    NSRect screen=NSScreen.mainScreen.visibleFrame;
    CGFloat width=std::min({1200.,screen.size.width*.93,screen.size.height*1.39});
    NSRect frame=NSMakeRect(0,0,width,round(width/1.6));
    self.window=[[NSWindow alloc] initWithContentRect:frame styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable|NSWindowStyleMaskResizable backing:NSBackingStoreBuffered defer:NO];
    self.window.title=@"Sunpool";
    self.window.releasedWhenClosed=NO;
    self.window.contentMinSize=NSMakeSize(610,470);
    self.window.appearance=[NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    auto v=[[PondView alloc] initWithFrame:frame pond:self.renderer];
    self.window.contentView=v;
    auto bar=[NSMenu new];
    auto appMenu=[NSMenu new];
    auto pondMenu=[[NSMenu alloc] initWithTitle:@"Pond"];
    [bar addItemWithTitle:@"" action:nil keyEquivalent:@""].submenu=appMenu;
    [bar addItemWithTitle:@"" action:nil keyEquivalent:@""].submenu=pondMenu;
    [appMenu addItemWithTitle:@"Hide Sunpool" action:@selector(hide:) keyEquivalent:@"h"];
    [appMenu addItemWithTitle:@"Quit Sunpool" action:@selector(terminate:) keyEquivalent:@"q"];
    [pondMenu addItemWithTitle:@"Save Frame…" action:@selector(saveFrame:) keyEquivalent:@"s"].target=v;
    [pondMenu addItemWithTitle:@"Settings" action:@selector(settings:) keyEquivalent:@","].target=v;
    [pondMenu addItemWithTitle:@"Pause or Resume" action:@selector(togglePause:) keyEquivalent:@" "].target=v;
    [pondMenu itemAtIndex:2].keyEquivalentModifierMask=0;
    [pondMenu addItemWithTitle:@"Reset" action:@selector(reset:) keyEquivalent:@"r"].target=v;
    [pondMenu addItem:[NSMenuItem separatorItem]];
    [pondMenu addItemWithTitle:@"Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"].keyEquivalentModifierMask=NSEventModifierFlagControl|NSEventModifierFlagCommand;
    [pondMenu addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"];
    NSApp.mainMenu=bar;
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
    [self.window makeFirstResponder:v];
    [NSApp activateIgnoringOtherApps:YES];
}
@end

int main(int argc,const char **argv){
    @autoreleasepool{
        Pond pond;
        if(argc==2&&!strcmp(argv[1],"--benchmark")){pond.benchmark();return 0;}
        if(argc>=3&&!strcmp(argv[1],"--capture")){
            auto &s=pond.state;
            if(argc>3)s.time=atof(argv[3]);

            if(argc>5)s.yaw=atof(argv[5]);
            if(argc>6)s.pitch=atof(argv[6]);
            if(argc>7)s.distance=atof(argv[7]);
            if(argc>4&&atof(argv[4])>0){s.update(1.6);s.drop(0,0);s.time+=atof(argv[4]);}
            return pond.capture(@(argv[2]),1920,1200)?0:1;
        }
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        auto app=[AppDelegate new];
        app.renderer=&pond;
        NSApp.delegate=app;
        [NSApp run];
    }
}
