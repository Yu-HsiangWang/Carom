#!/usr/bin/env bash
# Arena v2 training, stage 2: power-ups on the field. Each RL tank continues from its stage-1
# weights (same network inputs; the power-up columns start learning now). Stage 1 compared
# reward presets; stage 2 trains all four on the kda reward (kill +1, death -1, match win +1,
# power-up pickup +0.2 while shaping lasts). Run from the v2 checkout after stage 1 has finished:
#   tmux new-session -d -s arena_v2_stage2 "bash scripts/arena_v2_stage2.sh"

# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/henry/tankleague/.venv/bin/python}"
STEPS="${STEPS:-400000000}"
export PYTHONPATH=src
run() {  # name reward
  "$PY" -m carom.cli.brawl_train --name "$1" --reward "$2" --items \
    --warm-start "runs/E12_$1_s1/final.pt" --steps "$STEPS" --envs 1024 \
    --run-dir "runs/E12_$1_s2" > "runs/E12_$1_s2.log" 2>&1 &
}
for name in sparse dense binary omni; do
  test -f "runs/E12_${name}_s1/final.pt" || { echo "missing stage-1 weights for $name"; exit 1; }
done
run sparse kda
run dense kda
run binary kda
run omni kda
wait
echo "Arena v2 stage 2 done"
