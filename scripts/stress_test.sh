#!/usr/bin/env bash
# The stress test (docs/stress_test.md): attack the self-play policies with stronger exploiters
# than the exploiter test used, then patch what the attacks find. The follow-up stage separates
# the attacker's network from its starting weights. Needs Henry's finished self-play runs
# (runs/E1_*) and, for the comparison with the exploiter test, its exploiters (runs/E7_*).
#
#   bash scripts/stress_test.sh attack           # stage 1: 24 exploiters (~5-8 h on one RTX 4090)
#   bash scripts/stress_test.sh harden           # stage 2: 3 fine-tunes + 3 controls (~1 h)
#   bash scripts/stress_test.sh reattack         # stage 3: 6 fresh exploiters (~2-3 h)
#   bash scripts/stress_test.sh report           # evaluation only (~20 min)
#   bash scripts/stress_test.sh all              # stages 1-3 and the report, back to back
#   bash scripts/stress_test.sh followup         # follow-up: 60 exploiters of 75M steps (~2-3 h on one RTX 5090)
#
# Environment: STRESS_TEST_PARALLEL (jobs at once, default 3), STRESS_TEST_GPUS (e.g. 0,1,2,3 to spread the
# jobs over several GPUs; then set STRESS_TEST_PARALLEL to a multiple of the GPU count).
# STRESS_TEST_EXTRA: Hydra overrides added to every training job (e.g. "num_envs=4096" for a GPU with
# less memory). Every stage is idempotent: re-running it skips finished runs and resumes crashed ones.

# AI-generated with Claude (Claude Opus 5.5, Claude app) for Yu-Hsiang (Vito) Wang;
# later edits with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="${UV:-uv}"
STAGE="${1:-all}"
P="${STRESS_TEST_PARALLEL:-3}"
GPUS=(); [ -n "${STRESS_TEST_GPUS:-}" ] && GPUS=(--gpus "$STRESS_TEST_GPUS")
R=data/results
ROOT=runs
read -r -a EXTRA <<< "${STRESS_TEST_EXTRA:-}"
[ ${#EXTRA[@]} -gt 0 ] && EXTRA=(--extra "${EXTRA[@]}")
GAMES=1024
BOT_GAMES=256
EXPLOITERS=(runs/E7_*)   # the exploiter test's runs
mkdir -p "$R" "$ROOT"
queue() { "$UV" run carom-queue "$1" --max-parallel "$P" "${GPUS[@]}" \
            --runs-root "$ROOT" --log-dir "$ROOT/queue_logs/$(basename "$1" .txt)"; }
JOBS=scripts/jobs

attack() {
  "$UV" run carom-stress-test attack-jobs "${EXTRA[@]}" --runs-root "$ROOT" --out $JOBS/stress_test_attack.txt
  queue $JOBS/stress_test_attack.txt
  "$UV" run carom-stress-test score --runs "${EXPLOITERS[@]}" "$ROOT"/E13A_* --games "$GAMES" \
    --out $R/stress_test_attack.json
}
harden() {
  "$UV" run carom-stress-test harden-jobs "${EXTRA[@]}" --runs-root "$ROOT" --top 3 \
    --attack $R/stress_test_attack.json --plan-out $R/stress_test_plan.json --out $JOBS/stress_test_harden.txt
  queue $JOBS/stress_test_harden.txt
}
reattack() {
  "$UV" run carom-stress-test reattack-jobs "${EXTRA[@]}" --runs-root "$ROOT" \
    --out $JOBS/stress_test_reattack.txt
  queue $JOBS/stress_test_reattack.txt
  "$UV" run carom-stress-test score --runs "$ROOT"/E13R_* --games "$GAMES" --final-only \
    --out $R/stress_test_reattack.json
}
report() {
  "$UV" run carom-stress-test report --runs-root "$ROOT" --plan $R/stress_test_plan.json \
    --attack $R/stress_test_attack.json --reattack $R/stress_test_reattack.json --games "$GAMES" \
    --bot-games "$BOT_GAMES" --out $R/stress_test_hardening.json
}

followup() {
  "$UV" run carom-stress-test followup-jobs "${EXTRA[@]}" --runs-root "$ROOT" \
    --out $JOBS/stress_test_followup.txt
  queue $JOBS/stress_test_followup.txt
  "$UV" run carom-stress-test score --runs "$ROOT"/E13B_* --games "$GAMES" --final-only \
    --out $R/stress_test_followup.json
}

case "$STAGE" in
  attack) attack ;;
  harden) harden ;;
  reattack) reattack ;;
  report) report ;;
  all) attack; harden; reattack; report ;;
  followup) followup ;;
  *) echo "usage: $0 {attack|harden|reattack|report|all|followup}" >&2; exit 2 ;;
esac
echo "stress test: $STAGE done"
