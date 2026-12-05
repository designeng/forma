#!/usr/bin/env bash
# Build the labelled comparison sheets in results/sheets/ from the benchmark outputs
# (run tools/run_benchmark.sh first).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/sheets
sheet() { uv run -q tools/sheet.py "$@"; }

# 1. Before / after: the original pipeline vs this work (same camera; the baseline scene predates
#    the final material and furniture edits, see REPORT.md).
sheet results/sheets/before_after.png --cols 3 --width 640 \
  "results/baseline/studio_iso.png=BEFORE native studio preview (only option without Blender)" \
  "results/baseline/lucerna_orig_64spp.png=BEFORE Lucerna 64 spp (no textures/denoiser)" \
  "results/baseline/cycles_orig_256spp.png=BEFORE Cycles bridge 256 spp (glass/clamp bugs)" \
  "results/final/day_sky_lucerna_64.png=AFTER Lucerna 64 spp (pure Rust, CPU)" \
  "results/final/day_sky_lucerna_256.png=AFTER Lucerna 256 spp (pure Rust, CPU)" \
  "results/final/day_sky_cycles_256.png=AFTER Cycles 256 spp (fixed bridge)"

# 2. Engine parity per staging: reference | Lucerna 256 | ΔE00 heatmap.
for st in day_sky day_hdri evening; do
  sheet "results/sheets/${st}_parity.png" --cols 3 --width 640 \
    "results/reference/${st}_cycles_ref.png=${st}: Cycles 2048 spp (reference)" \
    "results/final/${st}_lucerna_256.png=${st}: Lucerna 256 spp" \
    "results/heatmaps/${st}_lucerna_256.dE.png=${st}: dE00 Lucerna vs reference"
done

# 3. Sample-count ladder (crop: sofa, rug, wall) — noise vs time.
sheet results/sheets/spp_ladder.png --cols 4 --width 480 --crop 0.50,0.30,0.95,0.85 \
  "results/final/day_sky_lucerna_16.png=Lucerna 16 spp" \
  "results/final/day_sky_lucerna_64.png=Lucerna 64 spp" \
  "results/final/day_sky_lucerna_256.png=Lucerna 256 spp" \
  "results/final/day_sky_cycles_256.png=Cycles 256 spp"

# 4. The three stagings, best Forma-only render each.
sheet results/sheets/stagings_lucerna.png --cols 3 --width 640 \
  "results/final/day_sky_lucerna_256.png=Daylight, physical sky" \
  "results/final/day_hdri_lucerna_256.png=Daylight, captured HDRI" \
  "results/final/evening_lucerna_256.png=Evening, five lamps at real lumens"
sheet results/sheets/stagings_cycles.png --cols 3 --width 640 \
  "results/reference/day_sky_cycles_ref.png=Daylight, physical sky" \
  "results/reference/day_hdri_cycles_ref.png=Daylight, captured HDRI" \
  "results/reference/evening_cycles_ref.png=Evening, five lamps at real lumens"
