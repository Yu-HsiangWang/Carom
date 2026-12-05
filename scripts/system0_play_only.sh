#!/usr/bin/env bash
# System 0 training, play-only arm: the hunt reward and the league, with System 0 off in
# training (it joins at play time). Two runs from the strongest Arena v2 nets: stage-1 Omni
# (most points head to head) and stage-3 Sparse (as many points as stage-1 Sparse at 2.7x the
# K/D). Exact physics, power-ups, dodge drills every 6 s; half the arenas have 3 opponent tanks
# in 4 groups, and each group draws one of the 12 Arena v2 finals or an own snapshot per match.
# Run from the v2 checkout:
#   tmux new-session -d -s system0_play_only "bash scripts/system0_play_only.sh"

# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/henry/tankleague/.venv/bin/python}"
STEPS="${STEPS:-400000000}"
ENVS="${ENVS:-1024}"
PREFIX="${PREFIX:-E14}"
export PYTHONPATH=src
LEAGUE=(runs/E12_{sparse,dense,binary,omni}_s{1,2,3}/final.pt)
for f in "${LEAGUE[@]}"; do
  test -f "$f" || { echo "missing league net $f"; exit 1; }
done
run() {  # name start-checkpoint
  "$PY" -m carom.cli.brawl_train --name "$1" --reward hunt --items --exact \
    --drill-every 6 --opponent-frac 0.5 --opponent-groups 4 --league-prob 0.5 \
    --league "${LEAGUE[@]}" --warm-start "$2" --steps "$STEPS" --envs "$ENVS" \
    --run-dir "runs/${PREFIX}_$1" > "runs/${PREFIX}_$1.log" 2>&1 &
}
run omni1_play runs/E12_omni_s1/final.pt
run sparse3_play runs/E12_sparse_s3/final.pt
wait
echo "System 0 play-only arm done"
