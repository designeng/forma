#!/usr/bin/env bash
# Regenerate every benchmark image: Cycles references, Cycles finals and Lucerna finals for the
# three stagings (same geometry, camera and lights for every engine), then score them.
#   tools/run_benchmark.sh            # everything (~25 min on an M2 Pro: GPU Cycles + 10-core CPU Lucerna)
#   tools/run_benchmark.sh day_sky    # one staging
#   ENGINES=lucerna tools/run_benchmark.sh   # re-render one engine, keep the other's images
# Outputs: results/reference/<staging>_cycles_ref.{png,exr}, results/final/<staging>_<engine>_<spp>.png,
#          results/metrics_<staging>.json, results/heatmaps/.
set -euo pipefail
cd "$(dirname "$0")/.."
export FORMA_LUCERNA_DEBUG=1   # keep noisy/albedo/normal buffers + linear .pfm next to Lucerna renders

stagings=("${@:-day_sky day_hdri evening}")
for st in ${stagings[@]}; do
  exp=0; [ "$st" = evening ] && exp=2.5
  r() { EXPOSURE=$exp tools/render.sh "stagings/$st.forma" "$@" | tail -1; }
  echo "== $st (exposure $exp)"
  if [[ "${ENGINES:-cycles lucerna}" == *cycles* ]]; then
    r cycles 2048 "results/reference/${st}_cycles_ref.png"
    r cycles 1024 "results/reference/${st}_cycles_ref.exr"
    r cycles 256 "results/final/${st}_cycles_256.png"
  fi
  if [[ "${ENGINES:-cycles lucerna}" == *lucerna* ]]; then
    for spp in 16 64 256; do r lucerna $spp "results/final/${st}_lucerna_${spp}.png"; done
  fi
  uv run -q tools/metrics.py --json "results/metrics_${st}.json" --heatmap-dir results/heatmaps \
    --ref "results/reference/${st}_cycles_ref.png" \
    "results/final/${st}_cycles_256.png" results/final/${st}_lucerna_{16,64,256}.png
done
