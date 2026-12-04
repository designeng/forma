# How to render photoreal interiors

Forma models the room. Blender Cycles renders it. This guide covers four steps: build a room with window and door openings, add textured materials, stage cameras, lights and daylight in the same script, and render a photoreal still with one command.

![Living room rendered with forma eval --photo](../../assets/interior_photo.jpg)

*The script below rendered in 30 s at 1280×720 and 128 samples with Cycles on an Apple GPU (Metal). The textures are simple procedural test maps. Use any PNG or JPEG PBR set instead (for example CC0 maps from ambientCG or Poly Haven).*

## Requirements

- Blender 4.2 or newer. Forma finds it through `BLENDER_BIN`, then `blender` on `PATH`, then `/Applications/Blender.app` on macOS. Development used Blender 5.3.
- Native `forma` / `forma-mcp`, or npm `forma-3d` / `forma-3d-mcp`. Both bridges run the same script, [`blender/forma_photo.py`](../../blender/forma_photo.py).

The built-in `--render` preview is a fast exterior rasterizer for checking geometry. It cannot see inside a closed room. Use `--photo` for interiors.

## 1. Build the room

`room(w, d, h, t=0.15, openings=[...])` returns the wall ring. The inner floor area is `w × d`, centred on the origin, and the walls run from z = 0 to z = `h`. Each opening is a tuple `(side, offset, z0, width, height)`:

| Field | Meaning |
| --- | --- |
| `side` | `"n"`, `"s"`, `"e"`, `"w"`: the +Y, −Y, +X or −X wall. |
| `offset` | Distance along the wall from its centre (+X on n/s walls, +Y on e/w walls). |
| `z0` | Sill height. Use `0` for a door. |
| `width`, `height` | Size of the opening. |

Forma rejects openings that run past the wall or above the ceiling. Add the floor and ceiling as separate slabs so they can have their own materials:

```text
W = 4.6
D = 5.2
H = 2.8
T = 0.2
walls = room(W, D, H, t=T, openings=[("s", 0, 0.6, 2.4, 1.9), ("n", -1.2, 0, 0.9, 2.1)])
floor = box(W + 2*T, D + 2*T, 0.2, z0=-0.2)
ceiling = box(W + 2*T, D + 2*T, 0.2, z0=H)
```

## 2. Texture materials

`mat()` accepts image maps:

| Argument | Effect |
| --- | --- |
| `tex="oak.jpg"` | Base colour map. It is multiplied by `color=`, so use white `(1, 1, 1)` for the true texture colour. |
| `normal_tex=` | Tangent-space normal map (OpenGL +Y, as glTF expects). `normal_strength=1` scales it. |
| `rough_tex=` | Grayscale roughness map. |
| `tile=1.2` | Metres per texture repeat. Faces without `unwrap()` UVs get world-scale box-projected UVs, so planks, plaster and tiles keep the same scale across every part. |
| `tile="fit"` | One repeat across the part's bounding box. Use it for rugs, artwork and screens. |

The maps are embedded in the scene `.glb` as standard glTF images. Only PNG and JPEG are accepted.

## 3. Stage the shot

```text
env("sky", sun_elev=28, sun_azimuth=245, strength=1)
camera("main", pos=(1.95, 2.3, 1.3), target=(-1.1, -1.4, 1.3), lens=20, shift=(0, -0.06))
light("point", pos=(-1.95, -1.15, 1.48), power=35, temp=2700, radius=0.04, name="lamp_bulb")
render(samples=128, size=(1280, 720), exposure=0)
```

- **`camera(name, pos=, target=, fov=73.7 | lens=24, shift=(x, y))`**: `fov` is the horizontal field of view, or give `lens` in mm on a 36 mm sensor. For straight verticals, keep `pos.z == target.z` and reframe with a vertical `shift` instead of tilting the camera. The most recently defined camera renders, unless `render(camera=)` names another one.
- **`light(kind, ...)`**:
  - `"point"` and `"spot"`: lamps, with `power` in watts, `radius` for soft shadows, and `angle` / `blend` for spots.
  - `"area"`: a rectangle, `size=(w, h)`, e.g. a softbox or a window fill.
  - `"sun"`: `dir=`, with `power` in W/m².
  - Colour comes from `temp=` (kelvin) or `color=`. Lights are auto-named `kind_N` unless you pass `name=`.
- **`env(...)`**:
  - `"sky"`: physical daylight. `sun_azimuth` is measured counter-clockwise from +X, so 270 is due south (−Y).
  - `"color"`: a flat background.
  - `"hdri"`: `path="studio.hdr"`, with `rotation=`.
  - `"none"`: removes the environment.
- **`render(engine="cycles" | "eevee", samples=128, size=(w, h), denoise=true, exposure=0, look="medium_high_contrast", camera=, bounces=8)`**.

Staging is part of the transactional scene. A failed `eval` restores it, `checkpoint` / `rollback` / `undo` restore it, and `del("name")` removes a camera or light. The observation shows a one-line summary such as `staging: cams=1 (active=main) lights=1 [point:1] env=sky(sun_elev=28) render=cycles 1280x720 spp=128`.

## 4. Render

```bash
forma eval --critique --photo living_room.png living_room.forma        # native
npx -y forma-3d eval --photo living_room.jpg living_room.forma         # npm / WASM
```

From MCP, pass `photo` to `eval` or `export`. PNGs up to 4 MB come back inline:

```json
{ "name": "eval", "arguments": { "code": "...", "photo": "living_room.png" } }
```

`--photo` always renders every named part with the scene's staging. With no camera it frames the scene from a 3/4 view. With no lights and no environment it uses a neutral studio world. You can also export `.glb` with `--scene` and open it in Blender or a three.js viewer: the camera becomes a glTF camera, and point, spot and sun lights use `KHR_lights_punctual`.

Glass needs `mat(..., transmission=1, roughness=0)`. The bridge makes transmissive materials transparent to shadow and diffuse rays, the usual archviz approach for thin glass, so sunlight and skylight reach the room without noisy caustics.

## Full example

```text
# Living room, 4.6 x 5.2 m, 2.8 m ceiling. Window on the south wall, door on the north wall.
W = 4.6
D = 5.2
H = 2.8
T = 0.2

walls = room(W, D, H, t=T, openings=[("s", 0, 0.6, 2.4, 1.9), ("n", -1.2, 0, 0.9, 2.1)])
  | mat("plaster", color=(1, 1, 1), roughness=0.9, tex="textures/plaster.jpg", tile=2)
floor = box(W + 2*T, D + 2*T, 0.2, z0=-0.2)
  | mat("oak", color=(1, 1, 1), roughness=0.5, tex="textures/oak_planks.jpg", normal_tex="textures/oak_normal.png", rough_tex="textures/oak_rough.png", tile=1.2)
ceiling = box(W + 2*T, D + 2*T, 0.2, z0=H) | mat("ceiling", color=(0.96, 0.96, 0.95), roughness=0.9)

# Window: frame + mullion + glass inside the south opening.
wy = -D/2 - T/2
frame = box(2.4, 0.08, 1.9, at=(0, wy, 0), z0=0.6) | cut(box(2.24, 0.3, 1.74, at=(0, wy, 0), z0=0.68))
  | add(box(0.06, 0.08, 1.74, at=(0, wy, 0), z0=0.68))
  | mat("frame", color=(0.95, 0.95, 0.93), roughness=0.4)
glass = box(2.3, 0.012, 1.8, at=(0, -D/2 - 0.03, 0), z0=0.65) | mat("glass", color=(1, 1, 1), roughness=0, transmission=1, ior=1.5)
sill = box(2.6, 0.2, 0.04, at=(0, -D/2 + 0.1, 0), z0=0.56) | mat("stone", color=(0.85, 0.84, 0.82), roughness=0.3)

# Sofa against the west wall, facing east.
sx = -W/2 + 0.45
sofa_base = box(0.9, 2.2, 0.25, at=(sx, 0.3, 0), z0=0.12) | bevel(all, 0.02) | mat("fabric", color=(0.42, 0.47, 0.43), roughness=0.95)
sofa_back = box(0.2, 2.2, 0.45, at=(-W/2 + 0.1, 0.3, 0), z0=0.37) | bevel(all, 0.04) | mat("fabric", color=(0.42, 0.47, 0.43), roughness=0.95)
sofa_arms = box(0.7, 0.18, 0.26, at=[(sx + 0.1, -0.71, 0), (sx + 0.1, 1.31, 0)], z0=0.37) | bevel(all, 0.04) | mat("fabric", color=(0.42, 0.47, 0.43), roughness=0.95)
cushions = box(0.68, 0.9, 0.15, at=[(sx + 0.1, -0.16, 0), (sx + 0.1, 0.76, 0)], z0=0.37) | bevel(all, 0.05) | mat("fabric", color=(0.45, 0.50, 0.46), roughness=0.95)
sofa_legs = cyl(0.025, 0.12, at=[(sx - 0.4, -0.75, 0), (sx + 0.4, -0.75, 0), (sx - 0.4, 1.35, 0), (sx + 0.4, 1.35, 0)], z0=0) | mat("walnut", color=(0.25, 0.15, 0.09), roughness=0.4)
group("sofa", ["sofa_base", "sofa_back", "sofa_arms", "cushions", "sofa_legs"])

# Rug, coffee table.
rug = box(2.0, 2.6, 0.012, at=(-0.3, 0.3, 0), z0=0) | mat("rug", color=(1, 1, 1), roughness=1, tex="textures/rug.jpg", tile="fit")
table_top = box(0.6, 1.1, 0.04, at=(-0.55, 0.3, 0), z0=0.38) | bevel(all, 0.008) | mat("oak_table", color=(1, 1, 1), roughness=0.35, tex="textures/oak_planks.jpg", tile=1.2)
table_legs = cyl(0.015, 0.368, at=[(-0.8, -0.2, 0), (-0.3, -0.2, 0), (-0.8, 0.8, 0), (-0.3, 0.8, 0)], z0=0.012) | mat("black_metal", color=(0.05, 0.05, 0.05), metallic=1, roughness=0.35)
vase = cyl(0.06, 0.18, at=(-0.45, 0.55, 0), z0=0.42) | mat("ceramic", color=(0.85, 0.80, 0.72), roughness=0.2)

# Floor lamp beside the sofa (warm 2700 K bulb inside an open fabric shade).
lx = -W/2 + 0.35
ly = -1.15
lamp_base = cyl(0.16, 0.02, at=(lx, ly, 0), z0=0) | mat("black_metal", color=(0.05, 0.05, 0.05), metallic=1, roughness=0.35)
lamp_pole = cyl(0.012, 1.4, at=(lx, ly, 0), z0=0.02) | mat("black_metal", color=(0.05, 0.05, 0.05), metallic=1, roughness=0.35)
lamp_shade = pipe(0.2, 0.195, 0.3, at=(lx, ly, 0), z0=1.3) | mat("shade", color=(0.96, 0.92, 0.84), roughness=0.9, transmission=0.3, double_sided=true)
light("point", pos=(lx, ly, 1.48), power=35, temp=2700, radius=0.04, name="lamp_bulb")

# Plant in the corner by the window.
pot = cyl(0.2, 0.42, at=(1.75, -2.05, 0), z0=0) | mat("terracotta", color=(0.68, 0.36, 0.24), roughness=0.8)
foliage = sphere(0.42, at=(1.75, -2.05, 0), z0=0.42) | scale(1, 1, 1.4) | mat("leaves", color=(0.18, 0.36, 0.16), roughness=0.6)

# Artwork above the sofa (texture fitted once to the canvas).
art_frame = box(0.04, 1.3, 0.9, at=(-W/2 + 0.02, 0.3, 0), z0=1.05) | mat("walnut", color=(0.25, 0.15, 0.09), roughness=0.4)
art = box(0.01, 1.2, 0.8, at=(-W/2 + 0.045, 0.3, 0), z0=1.1) | mat("canvas", color=(1, 1, 1), roughness=0.8, tex="textures/art.jpg", tile="fit")

# Staging: afternoon sun from the south-west through the window, level camera in the NE corner.
env("sky", sun_elev=28, sun_azimuth=245, strength=1)
camera("main", pos=(1.95, 2.3, 1.3), target=(-1.1, -1.4, 1.3), lens=20, shift=(0, -0.06))
render(samples=128, size=(1280, 720), exposure=0)
```

## Settings and limits

| Item | Notes |
| --- | --- |
| Render time | Cycles on GPU is used automatically (OptiX, CUDA, HIP, Metal or oneAPI). Set `FORMA_RENDER_DEVICE=cpu` to force CPU. The timeout is `FORMA_RENDER_TIMEOUT_SECS` (default 900). |
| Noise | Keep `denoise=true`. Raise `samples` for glossy floors or small light sources. |
| Exposure | Daylight interiors usually work at `exposure=0` with the sky. Night scenes lit only by lamps usually need +1 to +3. |
| Area lights | glTF has no area light type. Area lights are written to `extras.forma_staging`: the photo bridge reads them there, and other glTF viewers ignore them. |
| HDRI | The `.hdr` / `.exr` file is referenced by path, not embedded in the `.glb`. |
| WASM / npm | The npm CLI and MCP preload files named in `load()`, `tex=`, `normal_tex=`, `rough_tex=` and `env(..., path=)` into the sandboxed engine. Sandboxed servers must upload them as assets. |
| Soft goods | Cushions, curtains and plants are hard to build from polyhedral solids. Import finished assets with `load("chair.glb")` where needed. |
