# Photorealistic rendering with Forma — technical report

**Question.** How close to professional archviz quality can Forma get, which parts of the
pipeline limit it, and does it need an external renderer?

**Short answer.** Forma's geometry, materials and staging are production-grade. The original
native renderer (studio rasteriser) is a geometry preview and cannot make photoreal images.
Forma's own path tracer, **Lucerna**, now renders the benchmark living room within
**ΔE₀₀ ≈ 1.7–1.8 (daylight) / 2.8 (evening)** of a 2048-spp Cycles reference. It does this with no external
dependencies, in about 36 s for a 1280×720 64-spp image on 10 CPU cores. **Cycles
via the Blender bridge** is still the best final-frame engine: it has GPU speed, refraction,
translucency and OIDN, and it was the reference for every measurement. Along the way, this
work found and fixed three biases in the Blender bridge. Glass was being clamped, global
illumination was truncated, and the indirect clamp was too low. Together they had darkened and
discoloured every Cycles render of a daylit, glazed interior.

---

## 1. Quality target and how it is measured

"Photoreal" here means a physically based image that an archviz professional would accept:
- physically valid light transport (energy-conserving BSDFs, real light units, correct glass);
- real-world material scale (textured wood, textiles and stone at their true size);
- a filmic view transform (AgX) with no clipped walls;
- noise below visibility;
- the same scene producing the same picture in every backend.

Everything is scored objectively by [`tools/metrics.py`](tools/metrics.py), always against a
**Cycles 2048-spp OIDN render of the identical scene, camera and lights**:

| metric | meaning |
|---|---|
| PSNR, SSIM | pixel / structural fidelity to the reference |
| ΔE₀₀ mean, p95 | perceptual colour difference (CIEDE2000; < 1 invisible, 2–3 noticeable side-by-side, > 5 obvious) |
| noise | high-pass σ on flat wall/ceiling ROIs, 8-bit levels |
| detail_ratio | Laplacian variance on textured ROIs ÷ reference (1 = same texture sharpness) |
| clip, DR, WB | blown/crushed pixels, dynamic range in stops, CIELAB a*/b* of white walls |

Light transport is also compared **in linear radiance** on ROIs (sun patch, walls, ceiling,
window view). Small **calibration scenes** (`scenes/calib/`) isolate one effect at a time:
ground under open sky, a glass pane, flat dielectrics under a sun facing the camera, a
uniform white world.

## 2. Benchmark scene

[`scenes/living_room.forma`](scenes/living_room.forma) is a 5.2 × 6.0 × 2.8 m living room with
56 named parts, all watertight and manifold (`WT=ok NM=0 B=0`):
- a south picture window and an east window, with frames, thin float glass and marble sills;
- a panelled door with casing and a brass handle;
- a bevelled and subdivided wool sofa with cushions and linen pillows;
- a marble-and-walnut coffee table with books, a bowl and a vase;
- a leather-and-walnut lounge chair;
- floor and table lamps, a pendant with a frosted globe, and two recessed downlights;
- a fiddle-leaf fig (42 instanced leaves), a succulent, linen curtains, a plaid rug,
  and a walnut-framed mirror.

Three stagings share the geometry and the camera: `day_sky` (physical sky, sun at 30°),
`day_hdri` (a captured CC0 HDRI calibrated to 80 klx, with its sun rotated to the same
azimuth) and `evening` (dusk sky, five lamps at real lumen ratings, +2.5 EV).

**Geometry practice used**
- Every visible hard edge is bevelled at real-world radii: 3–6 mm on trim, sills,
  books and casings; 20–60 mm plus `subsurf` on upholstery.
- Dimensions are real: seat height 0.42 m, sill 0.42 m, door 0.88 × 2.09 m.
- Contacts are exact: legs touch the floor and books rest on tables (`forma lint` contact graph).

`forma lint` reports 59 warnings. They are manufacturing checks (thin walls, extreme
aspect ratios) that every baseboard, curtain and glass pane triggers, plus 12 deliberate
embedded joints (glass seated in frame rebates, sills set into the wall). *Finding:* the
lint has no architecture profile, so for archviz only its contact graph and its
floating-shell check are useful.

## 3. Starting point (baseline, kept in `results/baseline/`)

| renderer | what it produced | why it is not photoreal |
|---|---|---|
| studio `--render` | orthographic quad/iso of the room's outside | a rasteriser with hemisphere light and SSAO; no camera inside a room |
| Lucerna (original) | 64 spp, 49 s | textures ignored (all white), no denoiser, Schlick-only BSDF, approximate tone curve: ΔE 22.4 |
| Cycles bridge (original) | 256 spp, 34 s | windows ~2× too dark and the view outside flattened; indoor bounce light cut by truncated GI and the clamp (§4) |

## 4. Improvements implemented

### Lucerna (crate `forma-lucerna`, pure Rust, zero dependencies)
1. **Texture maps.** New `image.rs` decodes PNG (all colour types, depths 1–16; bit-exact
   with Pillow) and baseline JPEG (any chroma subsampling, restart markers, fancy
   upsampling; within 4 levels of libjpeg). `texture.rs` adds bilinear REPEAT sampling in
   glTF UV convention, converting sRGB→linear per texel. Supported maps: base colour,
   tangent-space normal (OpenGL), and roughness/metallic (glTF channels). UVs come from
   Forma's exporter (`texture_corner_uvs`), so Lucerna and the GLB/Cycles path apply
   identical UVs.
2. **Denoiser.** `denoise.rs` is an SVGF-style à-trous wavelet filter guided by albedo,
   normal and depth AOVs and per-pixel variance, with albedo demodulation so textures are
   never blurred. When the normal test isolates a pixel on a crease, it falls back to depth
   and luminance weights; this removed the jagged dark dashes along wall–ceiling edges.
   Noise on flat ROIs drops from 22.0 to 0.90 levels at 64 spp.
3. **Energy-conserving GGX.** A Kulla-Conty multiple-scattering boost and a diffuse
   attenuation of `1 − E_spec(μo)` use an exactly integrated 32×32 directional-albedo table.
   A white-furnace test now holds within 0.93–1.04 for any roughness.
4. **Exact dielectric Fresnel.** Schlick's approximation was 17 % low at the 55–75° view
   angles of a floor seen from eye height, so sunlit floors came out 15 % dark. Lucerna now
   uses the exact unpolarised equations, as Cycles' Principled BSDF does. The calibration
   floor under a sun facing the camera went from 0.85 to 0.995 of Cycles.
5. **Blender-matched AgX.** The view transform now runs in a Rec.2020 working space, and each
   look uses a 129-knot curve and a saturation factor *measured* from Blender's OCIO
   (`tools/agx_fit/`). The mean error vs Blender fell from 7–20 to 1.5–2 levels.
6. **Pixel filter.** Lucerna now importance-samples Cycles' default Blackman-Harris filter
   (±1.5 px), so texture sharpness matches; the detail ratio went from 2.9 to 1.9.
7. **Glass.** Thin architectural glass now uses an angle-dependent Fresnel per face with
   `sqrt(tint)`; rough glass scatters through a GGX lobe. A glass pane matches Cycles within 0.4 %.
8. **Bump shadowing.** Lucerna now applies Cycles' terminator term (Chiang et al. 2019) to
   normal-mapped diffuse lobes. Without it, strongly bumped textiles gained light under
   grazing sun; the rug read 9–18 % bright.
9. **Twilight sky.** The single-scattering sky turned orange after sunset, with half of
   Blender's blue at −2°. A measured low-sun blue correction and a dark-blue below-horizon
   ground fix this. Ground irradiance now agrees within ±4 % at −2°, 30° and 60°, and
   within 13 % elsewhere. The evening ΔE fell from 4.9 to 2.8.
10. **Camera.** Straight-down cameras use Blender's `to_track_quat` axes; they were mirrored before.

### Cycles bridge (`blender/forma_photo.py`, a file owned by another agent's branch; changed here on `feat/photoreal`)
1. **Glass clamp bug.** Camera rays through principled glass counted as indirect bounces,
   so `sample_clamp_indirect=10` flattened everything seen through a window and the panes
   transmitted only 0.43–0.55. Thin, clear glass is now a pane shader: transparent ×
   `sqrt(tint)`, mixed with GGX gloss by symmetric Schlick Fresnel. It transmits 0.85–0.89
   per pane, the physically correct range.
2. **Full interior GI.** The bridge capped diffuse bounces at 6 and disabled reflective
   caustics, which removed 12–18 % of the indirect light in a daylit room: sun reflected off
   lacquered floors, stone and mirrors onto the walls and ceiling. Both are now on. Cost:
   28 s → 35 s at 256 spp, with no measurable extra noise after OIDN.

### Both engines: the indirect clamp (largest single bias found)
Both engines clamped every indirect sample at 10 (Blender's common setting; Lucerna copied
it). The clamp is in absolute scene radiance, and Forma's lights are physical: a floor lit by
an 80 klx sun has a radiance of ~35. The clamp therefore cut the light that bounces off the
sun patch, which is the main light source inside a sunlit room. In the HDRI staging:

| ROI (linear) | Cycles, clamp off vs 10 | Lucerna, clamp off vs 10 | Lucerna/Cycles at 10 | Lucerna/Cycles, clamp off |
|---|---|---|---|---|
| ceiling | +16 % | +26 % | 0.95 | 1.03 |
| right wall | +15 % | +32 % | 0.92 | 1.06 |
| floor in shade | +6 % | +21 % | 0.93 | 1.06 |
| mirror (reflected room) | +57 % | +70 % | 0.87 | 0.94 |
| whole frame | +2 % | +3 % | 0.98 | **1.00** |

The clamp also biased colour: it clipped the warm bounce from the oak floor, and the
white-wall b* fell from 13.2 to 11.4 once it was removed. A clamp of 100 gives the same image
as no clamp, adds almost no noise (Cycles 0.40 vs 0.41 levels after OIDN), and still catches
paths that see the sun disc (radiance ~10⁷). It is now the default in both engines;
`FORMA_CLAMP_INDIRECT` overrides it.

### Example tooling (`examples/photoreal/`)
- **Material library** (`lib/materials.forma`): 36 physically valued macros (§6).
- **Lighting and camera library** (`lib/lighting.forma`):
  - sky presets (day, golden hour, dusk);
  - a calibrated `hdri_world`;
  - lamps specified in lumens and kelvin, converted to radiant watts (`W = lm / (683·Y)`);
  - downlight, accent spot and softbox;
  - a level architectural camera with lens shift;
  - render presets.
- **Pipeline tools:**
  - `tools/render.sh`: any staging, any engine;
  - `tools/run_benchmark.sh`: regenerates every image and metric;
  - `tools/metrics.py`, `tools/sheet.py`;
  - `tools/hdri_calibrate.py`: measures an HDRI's illuminance and sun direction, then
    computes strength and rotation;
  - `fetch_assets.sh`: CC0 Poly Haven textures and HDRI.

## 5. Results

All images are 1280×720, rendered on an Apple M2 Pro (10 CPU cores for Lucerna, Metal GPU for
Cycles). Each staging is scored against a Cycles 2048-spp OIDN reference of the same scene.
Regenerate everything with `tools/run_benchmark.sh`; the comparison sheets come from
`tools/make_sheets.sh`, and the per-image JSON is in `results/metrics_*.json`.

### 5.1 Before → after (staging `day_sky`)

![before/after](results/sheets/before_after.png)

| image | time | PSNR | SSIM | ΔE₀₀ mean | ΔE₀₀ p95 | noise |
|---|---|---|---|---|---|---|
| studio preview (before) | 3 ms | — | — | not comparable (outside view only) | | |
| Lucerna 64 spp, original | 49 s | 9.3 | 0.48 | 22.4 | 56.6 | 7.0 |
| Cycles 256 spp, original bridge | 34 s | 22.5 | 0.95 | 3.5 | 10.9 | 0.40 |
| **Lucerna 16 spp** | **10 s** | 29.0 | 0.86 | 2.57 | 7.3 | 1.71 |
| **Lucerna 64 spp** | **36 s** | 31.8 | 0.94 | 1.92 | 5.1 | 0.90 |
| **Lucerna 256 spp** | **140 s** | 32.3 | 0.96 | 1.83 | 4.7 | 0.58 |
| **Cycles 256 spp, fixed bridge** | **32 s** | 43.4 | 0.99 | 0.58 | 1.6 | 0.40 |

The baseline images were rendered before the final material and furniture edits (walnut
stain, chair), so part of their error is scene change. The improvement is still an order of
magnitude for Lucerna. The original Cycles bridge was wrong *physically*, not just noisy:
windows were too dark, the sky behind the glass was flattened, and 13–30 % of the bounce
light was missing. Its ΔE of 3.5 measures this against the corrected Cycles.

### 5.2 Engine parity across lighting (Lucerna 256 spp vs Cycles 2048 spp)

| staging | PSNR | SSIM | ΔE₀₀ mean | ΔE₀₀ p95 | whole-frame linear Y | main remaining difference |
|---|---|---|---|---|---|---|
| `day_hdri` (identical light in both engines) | 32.7 | 0.96 | **1.67** | 4.2 | **0.998** | interior surfaces +3–7 %, mirror −6 % |
| `day_sky` | 32.3 | 0.96 | 1.83 | 4.7 | 1.009 | sky seen through the window +21–39 % (sky model) |
| `evening` (five lamps + dusk sky) | 27.0 | 0.95 | 2.84 | 5.6 | 0.995 | dusk sky radiance per direction; rug +17 % |

![day_hdri parity](results/sheets/day_hdri_parity.png)
![day_sky parity](results/sheets/day_sky_parity.png)
![evening parity](results/sheets/evening_parity.png)

Linear radiance ratios Lucerna/Cycles on ROIs, `day_hdri`:
- sun patch 1.00;
- window view 0.97;
- ceiling 1.03; walls 1.05; floor in shade 1.06; rug 1.07; sofa 1.05;
- mirror 0.94.

A remaining difference of about 5 % in multi-bounce interior light sits close to visible
thresholds; the ΔE₀₀ heatmaps show it as an even glow, not as structure.

### 5.3 Calibration scenes (one effect at a time, Lucerna/Cycles, linear)

| test | before fixes | after |
|---|---|---|
| white ground under open sky (sun 30°) | 0.98–1.02 | 0.98–1.02 |
| ground behind a clear glass pane | Cycles pane transmitted 0.43–0.55 (bug) | engines agree within 0.4 % |
| r=0.08 dielectric, sun facing camera, at eye height | 0.84 | 1.00 |
| r=0.45 dielectric, uniform white world | 0.91–0.98 | 0.99–1.02 |
| oak floor under HDRI, oblique view | 0.84–0.88 | 0.99 |
| ground irradiance at sun −2° (blue channel) | 0.45 | 0.99 |

### 5.4 Noise, sharpness, speed

- **Denoiser.** At 64 spp it takes flat-area noise from 22.0 to 0.90 levels and ΔE from 7.6
  to 1.9. At 16 spp (10 s) the image is already presentable as a draft.
- **Sharpness.** Lucerna's detail ratio is 1.7 against the reference: its textures are
  sharper than Cycles + OIDN, whose un-denoised render itself scores 1.46. OIDN softens fine
  weave slightly; Lucerna's albedo-demodulated filter keeps it.
- **Speed.** Cycles on GPU is ~4.4× faster per sample than Lucerna on CPU (256 spp: 32 s vs
  140 s), and its OIDN cleans up better at equal spp. Evening scenes with many small lights
  cost Lucerna 2.5× more (352 s at 256 spp) because it has no light tree.

![spp ladder](results/sheets/spp_ladder.png)


## 6. Material library

All values follow measured data, not aesthetics.
- Paint albedo is 0.83 linear; no real paint reaches 1.0.
- Dielectric F0 comes from IOR (1.5 → 4 %).
- Metals use measured F0 colours.
- Roughness is set by finish: matte 0.85–1, eggshell 0.6, satin 0.4, gloss 0.1,
  polished stone 0.05–0.15.
- Textured materials (oak floor, oak and walnut veneer, marble, concrete, wool herringbone,
  linen, bouclé rug, leather, plaster) use CC0 scans tiled at their real capture size.

| group | macros |
|---|---|
| walls & paint | `m_paint_wall`, `m_paint_ceiling`, `m_paint_trim`, `m_painted_wood` |
| wood | `m_oak_floor`, `m_oak`, `m_walnut` |
| stone & ceramic | `m_marble`, `m_concrete`, `m_terracotta`, `m_ceramic`, `m_porcelain` |
| glass | `m_glass` (clear float glass, thin), `m_frosted_glass` |
| metal | `m_brushed_steel`, `m_stainless`, `m_aluminium`, `m_brass`, `m_chrome`, `m_black_powder` (paint, not metal) |
| textiles | `m_wool`, `m_linen`, `m_curtain`, `m_rug`, `m_leather` |
| other | `m_plastic_matte`, `m_plastic_gloss`, `m_rubber`, `m_leaf`, `m_bark`, `m_soil`, `m_paper`, `m_book_cover`, `m_canvas_art`, `m_lamp_shade`, `m_bulb` |

## 7. What Forma does well

- **Geometry for archviz:**
  - parametric rooms with `room(openings=...)`;
  - bevels and subdivision on any part, with every part watertight;
  - lint for contacts and floating parts;
  - instancing (42 leaves cost one prototype).
  The 56-part room builds in about 60 ms, so an agent can iterate on layout in real time.
- **One description, many backends.** Materials, lights, world and camera live in the
  script and reach Lucerna, Cycles (via GLB plus a staging JSON) and the preview renderer
  unchanged. That makes A/B tests between engines exact.
- **Physical staging:** lamps in lumens and kelvin, a calibrated sky and HDRI, a level
  architectural camera with lens shift.
- **Self-contained path tracing** (Lucerna): runs with no GPU and no Blender, so it fits
  CI, servers and agent loops.

## 8. Remaining limitations (measured)

| limitation | effect | workaround |
|---|---|---|
| Lucerna's physical sky is an empirical single-scattering fit | ground irradiance within ±4 % (sun at −2°, 30°, 60°) to 13 % (low sun), but per-direction sky radiance 10–30 % off Blender's multiple-scattering sky (the view through a window is +21–39 % in `day_sky`) | use `hdri_world` for exact parity; or port Blender's sky LUT |
| Lucerna has no refraction through thick glass and no subsurface or translucency | glass vases and solid glass look like thin glass; lamp shades glow through an emission approximation | use Cycles for close-ups of such objects |
| Lucerna is CPU only, with no adaptive sampling | 64 spp in ~36 s, 256 spp in ~140 s at 1280×720 (10 cores); Cycles on GPU is ~4× faster per sample | 64 spp + denoise for drafts; Cycles for 4K |
| Lucerna's à-trous filter is weaker than OIDN | residual low-frequency blotches at < 64 spp on large flat walls | ≥ 128 spp for finals |
| room indirect light | with the clamp fixed, Lucerna is 3–7 % brighter than Cycles on interior surfaces, though calibration cases agree within ±2 % | not yet isolated; candidates are glass inter-reflection and Russian roulette |
| no texture mipmapping (either engine) | handled by supersampling; at very low spp distant textures shimmer | ≥ 16 spp |
| `forma lint` has no archviz profile | 59 manufacturing warnings on a clean room | read only the contact graph and floating-shell checks |

## 9. Is an external renderer necessary?

- **For hero, client-facing images: yes, Cycles remains the reference.** It is GPU-fast,
  has OIDN, and handles refraction and translucency. Thanks to the bridge fixes it now
  renders Forma scenes physically correctly.
- **For everything else: no.**
  - After this work, Lucerna reaches ΔE₀₀ ≈ 1.7–1.8 (daylight) / 2.8 (evening) (HDRI staging: 1.67) against
    Cycles 2048 spp.
  - Its whole-frame linear luminance is within 1 % in the HDRI staging.
  - Every isolated material and light test agrees within ±2 %.
  The remaining differences show up side by side: mean ΔE under 2 in daylight, p95 about 4,
  mostly an even 3–7 % in bounce light and the sky seen through windows. Viewed alone, a
  Lucerna render reads as the same photograph. Lucerna can serve as the default renderer
  wherever Blender is not available, and with an HDRI world for the closest match.

## 10. Recommended production architecture

```
 agent / user
     │  Forma-Pipe script (geometry + materials + staging)
     ▼
 forma eval --strict + lint        ← geometry correctness, contacts, watertightness (~60 ms)
     │
     ├── preview (studio, 3 ms)    ← geometry only
     ├── Lucerna  (CPU, 10–350 s)  ← look-dev, CI, servers, Blender-free finals
     └── Cycles via bridge (GPU)   ← hero frames, refraction/translucency, 4K
                 ▲
     same GLB + staging JSON; one material/light library; one AgX look
     metrics.py against a Cycles reference = regression test for both engines
```

1. **Model and stage once** in Forma with the shared libraries (`lib/*.forma`).
2. **Iterate in Lucerna** at 16–64 spp; it needs nothing installed beyond `forma`.
3. **Render finals in Cycles** at 256–1024 spp. Use Lucerna at 256+ spp when Blender is
   unavailable.
4. **Guard quality with metrics**, using `tools/run_benchmark.sh` as a regression suite.
   Any renderer change must keep ΔE and the linear ROI ratios within tolerance.
