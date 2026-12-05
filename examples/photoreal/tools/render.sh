#!/usr/bin/env bash
# Render the benchmark with one backend, identical geometry/camera/staging for all backends.
#   tools/render.sh <staging> <engine> <samples> <out.png> [scene] [WxH] [extra forma lines...]
#   engine: lucerna (pure-Rust, forma built with --features lucerna) | cycles | eevee
#   env: EXPOSURE=0 (stops), LOOK=medium_high_contrast, BOUNCES=8, DENOISE=true
# Run from anywhere; paths are relative to examples/photoreal. Prints the engine summary line.
set -euo pipefail
cd "$(dirname "$0")/.."
STAGING="$1"; ENGINE="$2"; SPP="$3"; OUT="$4"; SCENE="${5:-scenes/living_room.forma}"; SIZE="${6:-1280x720}"
shift $(( $# < 6 ? $# : 6 ))
FORMA="${FORMA:-../../target/release/forma}"
W="${SIZE%x*}"; H="${SIZE#*x}"
mkdir -p work "$(dirname "$OUT")"
SCRIPT="work/$(basename "${OUT%.*}").forma"
{
  cat lib/materials.forma lib/lighting.forma "$SCENE" "$STAGING"
  for line in "$@"; do echo "$line"; done
  echo "render(engine=\"$ENGINE\", samples=$SPP, size=($W, $H), denoise=${DENOISE:-true}, exposure=${EXPOSURE:-0}, look=\"${LOOK:-medium_high_contrast}\", camera=\"main\", bounces=${BOUNCES:-8})"
} > "$SCRIPT"
start=$(date +%s.%N 2>/dev/null || date +%s)
"$FORMA" eval --photo "$OUT" "$SCRIPT" 2>&1 | grep -E "^(photo|ERR|FORMA|engine)|photo:" || true
end=$(date +%s.%N 2>/dev/null || date +%s)
printf 'wall=%.1fs out=%s\n' "$(echo "$end - $start" | bc)" "$OUT"
