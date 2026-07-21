#!/usr/bin/env bash
# Sweep the ORFS baselines (REMOTune / MOTPE / PTPT) across the 6 PILOT
# benchmark x technology pairs and 3 seeds, under the same-view harness.
#
# Usage:
#   ./run_baselines.sh                       # full 6x3x3 sweep
#   ./run_baselines.sh --methods remotune --benchmarks asap7/aes,asap7/jpeg \
#       --seeds 0 --runs 128 --parallel 4    # run.sh-style flags
#   METHODS="remotune" SEEDS="0" ./run_baselines.sh   # env vars still work
#   DRY_RUN=1 ./run_baselines.sh             # print commands only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-python3}"
PILOT_SRC="${PILOT_SRC:-$HERE/../../src}"
CFG_DIR="${CFG_DIR:-$HERE/../../src/config}"
DEFAULT_CFG="$CFG_DIR/default.yaml"
FLOW_DIR="${FLOW_DIR:-$HERE/../../OpenROAD-flow-scripts/flow}"
# Experiments land in <EXP_ROOT>/<method>/<platform>/<design>/<exp-id>
# (default: /PILOT-Agent/results/remotune/... when run from the container).
EXP_ROOT="${EXP_ROOT:-$HERE/../../results}"
BUDGET="${BUDGET:-128}"
PARALLEL="${PARALLEL:-4}"

BENCHMARKS="${BENCHMARKS:-asap7_aes asap7_jpeg asap7_ibex sky130hd_aes sky130hd_jpeg sky130hd_ibex}"
METHODS="${METHODS:-remotune motpe ptpt}"
SEEDS="${SEEDS:-0 1 2}"
DRY_RUN="${DRY_RUN:-0}"

# run.sh-style flags (override env vars). Benchmarks accept both
# "platform/design" and "platform_design", comma- or space-separated.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --benchmarks) BENCHMARKS="${2//,/ }"; BENCHMARKS="${BENCHMARKS//\//_}"; shift 2 ;;
    --methods)    METHODS="${2//,/ }"; shift 2 ;;
    --seeds)      SEEDS="${2//,/ }"; shift 2 ;;
    --runs)       BUDGET="$2"; shift 2 ;;
    --parallel)   PARALLEL="$2"; shift 2 ;;
    --exp-root)   EXP_ROOT="$2"; shift 2 ;;
    --dry-run)    DRY_RUN=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

for bench in $BENCHMARKS; do
  cfg="$CFG_DIR/${bench}.yaml"
  [[ -f "$cfg" ]] || { echo "SKIP missing config: $cfg"; continue; }
  for method in $METHODS; do
    for seed in $SEEDS; do
      cmd=("$PY" "$HERE/run_baseline.py"
        --method "$method"
        --benchmark-config "$cfg"
        --default-config "$DEFAULT_CFG"
        --flow-dir "$FLOW_DIR"
        --pilot-src "$PILOT_SRC"
        --exp-root "$EXP_ROOT"
        --seed "$seed"
        --budget "$BUDGET"
        --parallel "$PARALLEL")
      echo "== ${method} ${bench} seed${seed} =="
      if [[ "$DRY_RUN" == "1" ]]; then
        printf ' %q' "${cmd[@]}"; echo
      else
        "${cmd[@]}"
      fi
    done
  done
done

echo
echo "Scoring (per method x benchmark):"
for method in $METHODS; do
  for bench in $BENCHMARKS; do
    plat="${bench%%_*}"; design="${bench#*_}"
    root="$EXP_ROOT/$method/$plat/$design"
    echo "PYTHONPATH=$PILOT_SRC $PY $HERE/view_eval.py --exp-root $root --platform $plat --design $design --out-json $root/view_${bench}.json"
  done
done
