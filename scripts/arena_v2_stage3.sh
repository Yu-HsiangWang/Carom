#!/usr/bin/env bash
# Arena v2 training, stage 3: dodge drills. Each RL tank continues from its stage-2 weights on
# the kda reward with power-ups, and about every 6 s of match time a 1-, 3- or 5-shell volley is
# fired at it from 4.5-9 m on a clear line (its hits hurt and can kill; nobody scores them). Run
# from the v2 checkout after stage 2 has finished:
#   tmux new-session -d -s arena_v2_stage3 "bash scripts/arena_v2_stage3.sh"

# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/henry/tankleague/.venv/bin/python}"
STEPS="${STEPS:-400000000}"
DRILL_EVERY="${DRILL_EVERY:-6}"
export PYTHONPATH=src
run() {  # name
  "$PY" -m carom.cli.brawl_train --name "$1" --reward kda --items \
    --drill-every "$DRILL_EVERY" --warm-start "runs/E12_$1_s2/final.pt" --steps "$STEPS" \
    --envs 1024 --run-dir "runs/E12_$1_s3" > "runs/E12_$1_s3.log" 2>&1 &
}
for name in sparse dense binary omni; do
  test -f "runs/E12_${name}_s2/final.pt" || { echo "missing stage-2 weights for $name"; exit 1; }
done
for name in sparse dense binary omni; do
  run "$name"
done
wait
echo "Arena v2 stage 3 done"
