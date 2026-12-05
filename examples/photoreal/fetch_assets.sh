#!/usr/bin/env bash
# Download the CC0 texture sets and HDRI used by the photoreal benchmark (Poly Haven, CC0).
# Files land in examples/photoreal/assets/ (git-ignored). Re-running skips existing files.
#   RES=2k (default) | 1k | 4k  texture resolution;  HDRI_RES=4k (default) | 2k | 8k
set -euo pipefail
cd "$(dirname "$0")"
RES="${RES:-2k}"
HDRI_RES="${HDRI_RES:-4k}"
mkdir -p assets/tex assets/hdri

# id : maps to fetch (diff = base colour, nor_gl = OpenGL normal, rough = roughness)
TEXTURES=(
  "wood_floor:diff nor_gl rough"
  "painted_plaster_wall:diff nor_gl rough"
  "poly_wool_herringbone:diff nor_gl rough"
  "rough_linen:diff nor_gl rough"
  "brown_leather:diff nor_gl rough"
  "walnut_veneer:diff nor_gl rough"
  "oak_veneer_01:diff nor_gl rough"
  "wool_boucle:diff nor_gl rough"
  "marble_01:diff nor_gl rough"
  "concrete_floor_02:diff nor_gl rough"
)
HDRIS=(garden_nook)

url_of() { # id kind(Diffuse|nor_gl|Rough|hdri) res ext
  curl -fsSL --retry 3 "https://api.polyhaven.com/files/$1" | python3 -c '
import json, sys
d = json.load(sys.stdin); kind, res, ext = sys.argv[1:4]
print(d[kind][res][ext]["url"])' "$2" "$3" "$4"
}

get() { # url dest
  if [[ -s "$2" ]]; then return; fi
  echo "fetch $(basename "$2")"
  curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

for entry in "${TEXTURES[@]}"; do
  id="${entry%%:*}"
  for map in ${entry#*:}; do
    dest="assets/tex/${id}_${map}.jpg"
    [[ -s "$dest" ]] && continue
    kind=$map; [[ $map == diff ]] && kind=Diffuse; [[ $map == rough ]] && kind=Rough
    get "$(url_of "$id" "$kind" "$RES" jpg)" "$dest"
  done
done
for id in "${HDRIS[@]}"; do
  dest="assets/hdri/${id}.hdr"
  [[ -s "$dest" ]] || get "$(url_of "$id" hdri "$HDRI_RES" hdr)" "$dest"
done
echo "assets ready: $(ls assets/tex | wc -l | tr -d ' ') texture maps, $(ls assets/hdri | wc -l | tr -d ' ') HDRI"
