# Photoreal interiors with Forma

A reproducible benchmark and production pipeline for photorealistic interior renders:
Forma builds and validates the geometry, materials, lights and camera. One staged scene
then renders through either backend:

| Backend | What it is | When to use |
|---|---|---|
| **Lucerna** (`render(engine="lucerna")`) | Forma's own pure-Rust CPU path tracer: textures, GGX with energy compensation, thin glass, physical sky + HDRI, SVGF-style denoiser, Blender-matched AgX | No Blender installed; CI and servers; look-dev; 64–256 spp finals |
| **Cycles** (`render(engine="cycles")`, via `forma eval --photo`) | Blender's production path tracer, driven headless through `blender/forma_photo.py` | Hero shots: refraction, translucency, OIDN, GPU speed |
| studio preview (`--render`) | Orthographic rasteriser | Geometry checks only. It cannot see inside a closed room. |

Read `REPORT.md` for measurements, limitations and the recommended architecture.

## Layout

```
lib/materials.forma     physical material library (m_oak_floor, m_glass, m_brass, ...)
lib/lighting.forma      sky / HDRI / lamp (lumens -> W) / camera / render presets
scenes/living_room.forma  benchmark room: 5.2 x 6.0 x 2.8 m, 2 windows, door, 56 parts
scenes/calib/            one-effect calibration scenes (open ground, glass pane, sky view, ...)
stagings/*.forma        day_sky, day_hdri, evening: lights + world + camera, same geometry
tools/render.sh         one command per (staging, engine, spp) -> PNG/EXR/PFM
tools/run_benchmark.sh  regenerate every reference, final and metric (regression suite)
tools/sheet.py          labelled comparison sheets
tools/metrics.py        objective metrics: PSNR, SSIM, CIEDE2000, noise, detail, WB, clipping
tools/hdri_calibrate.py measure an HDRI's illuminance + sun direction, compute strength/rotation
tools/agx_fit/          regenerates Lucerna's Blender-matched AgX looks
results/                baseline (original pipeline), reference (Cycles 2048 spp), final, heatmaps, metrics_*.json
```

## Run

```bash
# once
cargo build --release -p forma-cli --features lucerna     # from the repo root
examples/photoreal/fetch_assets.sh                        # CC0 Poly Haven textures + HDRI (~110 MB)
# Blender 4.2+ on PATH (or BLENDER_BIN=/path/to/blender) for engine=cycles; uv for metrics.

cd examples/photoreal
tools/render.sh stagings/day_sky.forma lucerna 64  work/day_lucerna.png      # ~35 s on 10 CPU cores
tools/render.sh stagings/day_sky.forma cycles  256 work/day_cycles.png       # ~35 s on Apple M2 Pro GPU
EXPOSURE=2.5 tools/render.sh stagings/evening.forma cycles 256 work/evening.png
tools/render.sh stagings/day_hdri.forma cycles 256 work/hdri.png

uv run tools/metrics.py --ref results/reference/day_sky_cycles_ref.png work/day_lucerna.png work/day_cycles.png
uv run tools/metrics.py --heatmap-dir work/heat --ref results/reference/day_sky_cycles_ref.png work/day_lucerna.png

tools/run_benchmark.sh                       # all stagings x engines x spp + metrics (~35 min)
ENGINES=lucerna tools/run_benchmark.sh       # after a Lucerna change: re-render Lucerna only
```

`FORMA_LUCERNA_DEBUG=1` also writes the noisy, albedo and normal buffers next to a Lucerna render.

## Writing your own scene

1. Model in real metres. Give every part a material macro from `lib/materials.forma`, and keep
   coplanar contacts clean: `forma lint` must report no floating parts and no interpenetration.
2. Bevel visible hard edges (`bevel(all, 0.003-0.01)`). Perfectly sharp edges look CG.
3. Stage in a separate file: one world (`sky_day`, `sky_dusk`, `hdri_world`), real lamp fluxes
   (`bulb("x", ..., lm=800)`), and a level `cam_interior` (shift the lens; don't tilt it).
4. Render a draft at 960×540 / 64 spp, check `metrics.py` (clipping, white balance), then render the final.
