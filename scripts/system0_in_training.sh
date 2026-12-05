#!/usr/bin/env bash
# System 0 training, in-training arm: like the play-only arm (hunt reward, league of the 12
# Arena v2 finals in half the arenas, exact physics, power-ups, drills every 6 s), but System 0
# is on during training: every tank's keys pass through it right before each step, in "dodge"
# mode (the maneuver shield) or "aim" mode (dodge plus the lead-aiming turret and trigger gate).
# Each argument is NAME:START_CHECKPOINT:MODE, e.g.
#   tmux new-session -d -s system0_in_training "bash scripts/system0_in_training.sh \
#     omni1_dodge:runs/E12_omni_s1/final.pt:dodge omni1_aim:runs/E12_omni_s1/final.pt:aim"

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
test "$#" -gt 0 || { echo "usage: $0 NAME:START:MODE ..."; exit 1; }
for spec in "$@"; do
  IFS=: read -r name start mode <<< "$spec"
  test -f "$start" || { echo "missing start checkpoint $start"; exit 1; }
  "$PY" -m carom.cli.brawl_train --name "$name" --reward hunt --items --exact \
    --drill-every 6 --opponent-frac 0.5 --opponent-groups 4 --league-prob 0.5 \
    --league "${LEAGUE[@]}" --system0 "$mode" --warm-start "$start" --steps "$STEPS" \
    --envs "$ENVS" --run-dir "runs/${PREFIX}_$name" > "runs/${PREFIX}_$name.log" 2>&1 &
done
wait
echo "System 0 in-training arm done: $*"
