# AgX look fit (generates `crates/forma-lucerna/src/agx_looks.rs`)

Lucerna's AgX view transform is matched to Blender's OCIO AgX by *measurement*, so a
Lucerna render and a Cycles render of the same radiance display identically
(mean error 1.5–2 8-bit levels on a 120-patch chart; greys within ±3 levels).

Run from this directory (outputs are written next to the scripts, git-ignored):

```bash
# patches.py is the shared chart definition: 8 hues x 15 exposure stops = 120 HDR patches
blender -b -P blender_agx.py                            # blender_<look>.png: Blender's display of the chart per look
blender -b -P blender_ramp.py                           # ramp_<look>.png: 16-bit 1025-step grey ramp per look
uv run --with numpy --with pillow python fit.py         # verify the Rec.2020 inset/outset pipeline
uv run --with numpy --with pillow python gen.py         # write agx_looks.rs (curve + fitted saturation per look)
cp agx_looks.rs ../../../../crates/forma-lucerna/src/agx_looks.rs
```

`fitmat.py` is an optional experiment that refits the inset/outset matrices; it did not
beat Blender's published matrices and is kept for reference only.
