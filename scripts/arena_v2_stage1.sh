#!/usr/bin/env bash
# Arena v2 training, stage 1 (no power-ups): the four RL showcase tanks retrained for seven-tank
# deathmatches where kills are points, each warm-started from its own Arena v1 run. Stage 2 adds
# power-ups and continues from these weights. Run from the v2 checkout, a second copy of the
# repo on the GPU box (PY and the Arena v1 run folder default to paths in the main copy):
#   tmux new-session -d -s arena_v2_stage1 "bash scripts/arena_v2_stage1.sh"

# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/henry/tankleague/.venv/bin/python}"
ARENA_V1_RUNS="${ARENA_V1_RUNS:-$HOME/henry/tankleague/runs}"
STEPS="${STEPS:-400000000}"
export PYTHONPATH=src
mkdir -p runs
run() {  # name reward warm-start
  "$PY" -m carom.cli.brawl_train --name "$1" --reward "$2" --warm-start "$3" \
    --steps "$STEPS" --envs 1024 --run-dir "runs/E12_$1_s1" > "runs/E12_$1_s1.log" 2>&1 &
}
run sparse sparse "$ARENA_V1_RUNS/E10_sparse_20261129_032504/final.pt"
run dense dense "$ARENA_V1_RUNS/E10_dense_20261129_032504/final.pt"
run binary binary "$ARENA_V1_RUNS/E10_binary_20261129_032504/final.pt"
run omni dense "$ARENA_V1_RUNS/E10_omni_fan_20261129_195939/final.pt"
wait
echo "Arena v2 stage 1 done"
