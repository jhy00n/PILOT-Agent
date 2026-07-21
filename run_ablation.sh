#!/usr/bin/env bash
# Ablation demo on a single design: runs the component-ablation table
# (no_llm / no_context / no_surrogate / ours),
# each over N seeds, by delegating to run.sh (which owns env loading, validation,
# exp-id naming, and the main.py invocation). Results land in
#   results/<platform>/<design>/<method>_<platform>_<design>_<objective>_p<P>_r<R>_s<seed>/
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

OBJECTIVE="balance"
BENCHMARK="asap7/aes"
SEEDS="0,1,2,3,4"
RUNS="128"
PARALLEL="4"
METHODS=""
DRY_RUN=0

usage() {
  cat <<EOF
Usage: ./run_ablation.sh [options]
  --objective NAME    Objective preset. Default: ${OBJECTIVE}
  --benchmark P/D     platform/design. Default: ${BENCHMARK}
  --seeds A,B,C       Seed list. Default: ${SEEDS}
  --runs N            Submitted-run budget. Default: ${RUNS}
  --parallel N        ORFS workers per run. Default: ${PARALLEL}
  --methods A,B,C     Method list (overrides the default ORDER). Available:
                      no_llm no_context flat_llm no_mcts vanilla_puct
                      no_surrogate ours
  --dry-run           Print commands without executing.
  -h, --help          Show this help.

Runs len(ORDER) methods x len(seeds) experiments sequentially. Each method maps
to a runtime config; the 'ours' method uses src/config/default.yaml.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --objective) OBJECTIVE="$2"; shift 2 ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --seeds)     SEEDS="$2"; shift 2 ;;
    --runs)      RUNS="$2"; shift 2 ;;
    --parallel)  PARALLEL="$2"; shift 2 ;;
    --methods)   METHODS="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

# method id -> runtime config (ablation toggles live in each config's ablation block)
declare -A METHOD_CONFIG=(
  # LLM axis: no_llm (random proposer) -> no_context (LLM without search-state
  # context) -> ours.
  [no_llm]="src/config/no_llm.yaml"
  [no_context]="src/config/no_context.yaml"
  # Search axis (monotone ladder): flat_llm (no tree) -> no_mcts (tree, greedy
  # descent, no search) -> vanilla_puct (UCT search, success-based value) -> ours
  # (archive-aware value). Adjacent deltas isolate structure / search / value.
  [flat_llm]="src/config/flat_llm.yaml"
  [no_mcts]="src/config/no_mcts.yaml"
  [vanilla_puct]="src/config/vanilla_puct.yaml"
  # Surrogate axis: screening tier off (candidates run in proposal order).
  [no_surrogate]="src/config/no_surrogate.yaml"
  [ours]="src/config/default.yaml"
)
# Default demo = component-ablation table (knock-outs vs full); the search
# ladder is --methods flat_llm,no_mcts,vanilla_puct,ours.
ORDER=(no_llm no_context no_surrogate ours)
if [[ -n "$METHODS" ]]; then
  IFS=',' read -r -a ORDER <<<"$METHODS"
fi
for method in "${ORDER[@]}"; do
  [[ -n "${METHOD_CONFIG[$method]:-}" ]] || {
    echo "Unknown method: $method (available: ${!METHOD_CONFIG[*]})" >&2; exit 1; }
done

LOG_DIR="${ROOT_DIR}/logs/ablation"
mkdir -p "$LOG_DIR"

for method in "${ORDER[@]}"; do
  config="${METHOD_CONFIG[$method]}"
  [[ -f "$config" ]] || { echo "Missing config: $config" >&2; exit 1; }
  echo "[ablation] === ${method} (${config}) on ${BENCHMARK}, seeds=${SEEDS} ==="

  run_args=(
    --objective "$OBJECTIVE"
    --benchmarks "$BENCHMARK"
    --seeds "$SEEDS"
    --runs "$RUNS"
    --parallel "$PARALLEL"
    --runtime-config "$config"
    --method-id "$method"
    --exp-prefix "$method"
  )
  [[ $DRY_RUN -eq 1 ]] && run_args+=(--dry-run)

  if [[ $DRY_RUN -eq 1 ]]; then
    ./run.sh "${run_args[@]}"
  else
    # Capture each method's output; pipefail propagates a run.sh failure.
    # Seed list is part of the log name so parallel per-seed invocations don't clobber.
    ./run.sh "${run_args[@]}" 2>&1 | tee "${LOG_DIR}/${method}_s${SEEDS//,/_}.log"
  fi
done

echo "[ablation] All methods completed. Logs in ${LOG_DIR}/"
