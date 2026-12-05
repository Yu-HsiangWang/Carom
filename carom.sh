#!/usr/bin/env bash
# carom.sh: one command for the everyday tasks in this repository.
#
#   ./carom.sh setup         install Python 3.12 and the pinned packages (uv.lock) into .venv
#   ./carom.sh play [ARGS]   start the web app at http://localhost:8000
#                            (ARGS go to carom-web, e.g. ./carom.sh play --port 8001)
#   ./carom.sh notebooks     re-run the four analysis notebooks; figures go to docs/figures/
#   ./carom.sh check         ruff (style), mypy (types) and the code clarity report
#   ./carom.sh clean         delete caches (__pycache__, .mypy_cache, .ruff_cache, .pytest_cache,
#                            .ipynb_checkpoints); code, data, models and runs/ are never touched
#   ./carom.sh help          this text
#
# Training and the experiments have their own commands (SETUP.md, section 3). Needs uv:
# https://docs.astral.sh/uv/

# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
  # print the comment block above, without the leading "# "
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$(basename "$0")"
}

need_uv() {
  if ! command -v uv > /dev/null 2>&1; then
    echo "carom.sh needs uv: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
  fi
}

cmd_setup() {
  need_uv
  uv sync
  echo
  echo "Installed. Next: ./carom.sh play"
}

cmd_play() {
  need_uv
  echo "Starting the web app (default http://localhost:8000). Ctrl+C stops it."
  uv run carom-web "$@"
}

cmd_notebooks() {
  need_uv
  local notebook log
  for notebook in notebooks/*.ipynb; do
    printf 'running %s ... ' "$notebook"
    # no per-cell timing, so an unchanged result leaves the notebook byte-identical
    if log=$(uv run python -m nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.record_timing=False "$notebook" 2>&1); then
      echo "ok"
    else
      echo "FAILED"
      echo "$log" >&2
      exit 1
    fi
  done
  echo "Done. The figures are in docs/figures/."
}

cmd_check() {
  need_uv
  local failed=0
  echo "== ruff: style and lint"
  uv run python -m ruff check . || failed=1
  echo
  echo "== mypy: types"
  uv run python -m mypy src scripts || failed=1
  echo
  echo "== code clarity (a report, never a failure)"
  uv run python scripts/clarity_report.py
  if [ "$failed" -ne 0 ]; then
    echo
    echo "check: ruff or mypy found problems (see above)." >&2
    exit 1
  fi
}

cmd_clean() {
  local count=0 folder
  while IFS= read -r -d '' folder; do
    rm -rf "$folder"
    count=$((count + 1))
  done < <(find . \( -path ./.git -o -path ./.venv -o -path ./.claude -o -path ./runs \) -prune -o \
      -type d \( -name __pycache__ -o -name .mypy_cache -o -name .ruff_cache \
      -o -name .pytest_cache -o -name .ipynb_checkpoints \) -prune -print0)
  echo "Removed $count cache folders."
}

command="${1:-help}"
if [ $# -gt 0 ]; then
  shift
fi
case "$command" in
  setup) cmd_setup ;;
  play) cmd_play "$@" ;;
  notebooks) cmd_notebooks ;;
  check) cmd_check ;;
  clean) cmd_clean ;;
  help | -h | --help) usage ;;
  *)
    echo "carom.sh: unknown command '$command'" >&2
    echo >&2
    usage >&2
    exit 2
    ;;
esac
