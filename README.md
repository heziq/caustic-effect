# Sunpool

A shallow pond rendered locally with C++17, Objective-C++ and Metal. The included build runs on Apple silicon and targets macOS 13 or later. It was tested on an Apple M1 with macOS 26.6.2. All textures are generated on the Mac. There are no downloads, accounts or network calls.

![Sunlight on the pond floor](Screenshots/Sunpool.png)

## Personal Notes at Beginning

About 3 years ago, my friends and I spend over 2 weeks reading dozens pages of pdf and debugging KD-trees for the computer graphics final project, just for several static pictures of caustic effects. But we failed at the time of submission, perhaps some memory related bug. 

Today, Dec 13th 2026, with a few sentences, GPT-6.3 Astra build this interactive pond in under 20 minutes, using less than 20% of my five hour allowance. 

Anyone today with access to a capable AI coding agent could make one. It is amazing but also frustrating. 

## Run

Double-click **Sunpool.app** in Finder. If an older test window is open, quit it with **⌘Q** first. The shader compiles and the pond bed is generated at launch.

Try clicking near the middle, then press Space while the rings are spreading. Drag to see the frozen light pattern from another angle. Press H and change the sun direction to see the caustics slide over the rocks.

| Input | Action |
| --- | --- |
| Click | Send out a circular wave. Up to 12 ripples can overlap. |
| Drag | Orbit and tilt |
| Option-drag | Pan |
| Scroll, pinch, + or − | Zoom |
| Space | Pause or resume time. Camera and light controls stay active. |
| H or sliders icon | Adjust wave intensity, ripple strength, water level, sun direction and elevation |
| I | Hide or show the toolbar |
| R | Reset the pond, camera and lighting |
| ⌘S or camera icon | Save the current view to a PNG without controls, 2560 pixels on the long edge |
| Control-⌘F | Toggle full screen |

For a single isolated ripple, set wave intensity to zero and click. Ripple strength applies to new clicks. Water level is measured from the base plane. The sand and stones rise above it.

## Rebuild

Use a Mac with Apple's Command Line Tools or Xcode. From Terminal in the project directory, run

```sh
./build.sh
open Sunpool.app
```

The build script compiles the app, copies the shader into the bundle and signs locally. Edit `Pond.mm` for the renderer, camera and native controls, or `Pond.metal` for the water, light and pond bed. Rebuild and relaunch after edits. No separate Metal compiler or package manager is required.

## Rendering

- A compute shader builds the bed's height and color map once at startup. Each frame the camera follows refracted rays into the relief, sampling surface normals, shadows and occlusion.
- A second compute shader sums 32 directional waves and damped circular wave packets. Analytic gradients give the local surface normals.
- Each frame the GPU refracts sunlight through a 704 × 704 grid of water cells. The triangles land on an underwater plane. The ratio between incoming area and projected area sets brightness. Folded triangles add light at the same pixels, creating the moving caustics. A small weighted filter softens the focus and approximates color dispersion.
- The floor samples this light field along the mean underwater light direction. Sky reflections use Fresnel weighting, with depth-dependent absorption and scattering beneath them.

The light map uses a single reference depth, so the focus on tall stones is approximate. View refraction uses a reduced gradient to keep pebbles legible. The wave model supports interference and damping but does not simulate shoreline collisions. The live preview adjusts resolution under GPU load. Export resolution is independent of the preview.

## Reproduce the screenshots

The optional capture arguments are simulation start time in seconds, elapsed time after a centered click (zero skips the click), yaw and pitch in degrees, and camera distance in meters. These commands render 1920 × 1200 PNGs without opening a window.

```sh
app=./Sunpool.app/Contents/MacOS/Sunpool
"$app" --capture pond.png 3.2
"$app" --capture ripple.png 7 .84 0 61 3.07
"$app" --capture shallows.png 11.6 0 -42 42 3.6
"$app" --benchmark
```

The benchmark reports median and 95th percentile GPU time for 60 offscreen frames at 1808 × 1130 after 10 warmup frames. Other GPU work, including another open Sunpool window, affects the measurement.

[Expanding ripple](Screenshots/Ripple.png) · [Lower camera angle](Screenshots/Shallows.png)
