#!/usr/bin/env bash
# The adversarial-map search (docs/adversarial_maps.md). For each self-play policy, evolve the
# map on which it scores worst against the scripted bots, re-score the result with fresh games,
# then play every policy on every found map. Needs Henry's finished self-play runs under runs/.
#
#   bash scripts/adversarial_maps.sh search      # 12 searches, ADVERSARIAL_MAPS_PARALLEL at a time (~1-2 h on one GPU)
#   bash scripts/adversarial_maps.sh transfer    # 12 policies x 12 found maps (~10 min)
#   bash scripts/adversarial_maps.sh report      # data/results/adversarial_maps.json + data/maps/adversarial/*.json
#   bash scripts/adversarial_maps.sh all         # the three above
#   bash scripts/adversarial_maps.sh export-app  # models/registry_adversarial_maps.json: the app with two self-play policies added
#
# Every stage can be re-run: a policy whose search file exists is skipped.

# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
# later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="${UV:-uv}"
STAGE="${1:-all}"
P="${ADVERSARIAL_MAPS_PARALLEL:-3}"
R=data/results
VICTIMS=(runs/E1_*/final.pt)
EVAL=(--eval-games 256)
TGAMES=128
MAPDIR=data/maps/adversarial
ATTACK=data/results/stress_test_attack.json   # the stress test's scores, to compare the two kinds of attack
if [ ! -e "${VICTIMS[0]}" ]; then
  echo "no self-play policies under runs/ (runs/E1_*/final.pt): copy them first" >&2; exit 1
fi
mkdir -p "$R/adversarial_maps"

search() {
  printf '%s\n' "${VICTIMS[@]}" | xargs -P "$P" -I{} \
    "$UV" run carom-adversarial-maps search --victim {} --out-dir "$R/adversarial_maps" "${EVAL[@]}"
}
transfer() {
  "$UV" run carom-adversarial-maps transfer --results "$R/adversarial_maps/*.json" --games "$TGAMES" \
    --out "$R/adversarial_maps_transfer.json"
}
report() {
  "$UV" run carom-adversarial-maps report --results "$R/adversarial_maps/*.json" --transfer "$R/adversarial_maps_transfer.json" \
    --map-dir "$MAPDIR" --attack "$ATTACK" --out "$R/adversarial_maps.json"
}

case "$STAGE" in
  search) search ;;
  transfer) transfer ;;
  report) report ;;
  all) search; transfer; report ;;
  export-app) "$UV" run carom-adversarial-maps export-app --from-report "$R/adversarial_maps.json" ;;
  *) echo "usage: $0 {search|transfer|report|all|export-app}" >&2; exit 2 ;;
esac
echo "adversarial maps: $STAGE done"
