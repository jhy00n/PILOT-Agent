#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./run_benchmark_grid_sweep.sh --objective NAME --seed N [options] [-- extra_main_args...]

Runs a submitted-run budget sweep over the default 6-benchmark grid:
  - asap7/aes
  - asap7/jpeg
  - asap7/ibex
  - sky130hd/aes
  - sky130hd/jpeg
  - sky130hd/ibex

Required:
  --objective NAME        Objective preset passed to main.py.
  --seed N                Add one seed. Can be repeated.

Options:
  --seeds A,B,C           Comma-separated seed list.
  --runs A,B,C            Comma-separated submitted-run budgets. Default: 128
  --parallel N            Parallel workers. Default: 4
  --benchmarks LIST       Comma-separated platform/design list.
                         Default: asap7/aes,asap7/jpeg,asap7/ibex,sky130hd/aes,sky130hd/jpeg,sky130hd/ibex
  --method-id NAME        Method id passed to main.py. Default: baseline
  --runtime-config PATH   Runtime knob config. Default: src/config/default.yaml
  --benchmark-config PATH Benchmark config path. Only valid with a single benchmark.
  --python PATH           Python binary. Default: python3.11, fallback python3
  --flow-dir PATH         Flow dir. Default: <repo>/OpenROAD-flow-scripts/flow
  --exp-prefix NAME       Prefix for exp-id / experiment_name. Default: sweep
  --dry-run               Print commands without executing.
  -h, --help              Show this help.

Examples:
  ./run_benchmark_grid_sweep.sh --objective balance --seed 0
  ./run_benchmark_grid_sweep.sh --objective power_only --seeds 0,1 --runs 64,128
  ./run_benchmark_grid_sweep.sh --objective balance --seed 2 --benchmarks asap7/aes,sky130hd/ibex
EOF
}

log() {
  printf '[grid-sweep] %s\n' "$*" >&2
}

die() {
  printf '[grid-sweep] ERROR: %s\n' "$*" >&2
  exit 1
}

load_project_env() {
  local env_file="$1"
  if [[ ! -f "$env_file" ]]; then
    return 0
  fi
  set -a
  # shellcheck disable=SC1090
  source "$env_file"
  set +a
}

join_by() {
  local delimiter="$1"
  shift
  local first=1
  local item
  for item in "$@"; do
    if [[ $first -eq 1 ]]; then
      printf '%s' "$item"
      first=0
    else
      printf '%s%s' "$delimiter" "$item"
    fi
  done
}

parse_csv_into_array() {
  local raw="$1"
  local -n out_ref="$2"
  local old_ifs="$IFS"
  IFS=','
  read -r -a out_ref <<<"$raw"
  IFS="$old_ifs"
}

slugify() {
  local value="$1"
  value="${value//[^A-Za-z0-9_\/-]/_}"
  value="${value//\//_}"
  value="${value//-/_}"
  while [[ "$value" == *"__"* ]]; do
    value="${value//__/_}"
  done
  value="${value##_}"
  value="${value%%_}"
  printf '%s' "${value:-default}"
}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
load_project_env "$ROOT_DIR/.env"

RUNTIME_CONFIG="src/config/default.yaml"
BENCHMARK_CONFIG=""
PARALLEL=4
METHOD_ID="baseline"
EXP_PREFIX="sweep"
DRY_RUN=0
OBJECTIVE=""
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
FLOW_DIR_OVERRIDE="${ROOT_DIR}/OpenROAD-flow-scripts/flow"
EXTRA_ARGS=()

declare -a SEEDS=()
declare -a RUNS=("128")
declare -a BENCHMARKS=(
  "asap7/aes"
  "asap7/jpeg"
  "asap7/ibex"
  "sky130hd/aes"
  "sky130hd/jpeg"
  "sky130hd/ibex"
)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --objective)
      [[ $# -ge 2 ]] || die "--objective requires a value"
      OBJECTIVE="$2"
      shift 2
      ;;
    --seed)
      [[ $# -ge 2 ]] || die "--seed requires a value"
      SEEDS+=("$2")
      shift 2
      ;;
    --seeds)
      [[ $# -ge 2 ]] || die "--seeds requires a value"
      parse_csv_into_array "$2" SEEDS
      shift 2
      ;;
    --runs)
      [[ $# -ge 2 ]] || die "--runs requires a value"
      parse_csv_into_array "$2" RUNS
      shift 2
      ;;
    --parallel)
      [[ $# -ge 2 ]] || die "--parallel requires a value"
      PARALLEL="$2"
      shift 2
      ;;
    --benchmarks)
      [[ $# -ge 2 ]] || die "--benchmarks requires a value"
      parse_csv_into_array "$2" BENCHMARKS
      shift 2
      ;;
    --method-id)
      [[ $# -ge 2 ]] || die "--method-id requires a value"
      METHOD_ID="$2"
      shift 2
      ;;
    --runtime-config|--config)
      [[ $# -ge 2 ]] || die "$1 requires a value"
      RUNTIME_CONFIG="$2"
      shift 2
      ;;
    --benchmark-config)
      [[ $# -ge 2 ]] || die "--benchmark-config requires a value"
      BENCHMARK_CONFIG="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || die "--python requires a value"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --flow-dir)
      [[ $# -ge 2 ]] || die "--flow-dir requires a value"
      FLOW_DIR_OVERRIDE="$2"
      shift 2
      ;;
    --exp-prefix)
      [[ $# -ge 2 ]] || die "--exp-prefix requires a value"
      EXP_PREFIX="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      die "Unknown argument: $1"
      ;;
  esac
done

[[ -n "$OBJECTIVE" ]] || die "--objective is required"
[[ ${#SEEDS[@]} -gt 0 ]] || die "At least one seed is required. Use --seed or --seeds."

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    die "Python interpreter not found: $PYTHON_BIN"
  fi
fi

[[ -f "$RUNTIME_CONFIG" ]] || die "Runtime config not found: $RUNTIME_CONFIG"
if [[ -n "$BENCHMARK_CONFIG" ]]; then
  [[ -f "$BENCHMARK_CONFIG" ]] || die "Benchmark config not found: $BENCHMARK_CONFIG"
fi
[[ -d "$FLOW_DIR_OVERRIDE" ]] || die "Flow dir not found: $FLOW_DIR_OVERRIDE"

if [[ $DRY_RUN -ne 1 && -z "${DEEPSEEK_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  die "Set DEEPSEEK_API_KEY or OPENAI_API_KEY before running the sweep."
fi

for seed in "${SEEDS[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || die "Seed must be an integer: $seed"
done

for run_cap in "${RUNS[@]}"; do
  [[ "$run_cap" =~ ^[0-9]+$ ]] || die "Run budget must be an integer: $run_cap"
done

[[ "$PARALLEL" =~ ^[0-9]+$ ]] || die "Parallel must be an integer: $PARALLEL"

if [[ -n "$BENCHMARK_CONFIG" && ${#BENCHMARKS[@]} -ne 1 ]]; then
  die "--benchmark-config can only be used with a single benchmark"
fi

resolve_benchmark_config_path() {
  local platform="$1"
  local design="$2"
  if [[ -n "$BENCHMARK_CONFIG" ]]; then
    printf '%s' "$BENCHMARK_CONFIG"
    return 0
  fi
  printf 'src/config/%s_%s.yaml' "$platform" "$design"
}

for benchmark in "${BENCHMARKS[@]}"; do
  [[ "$benchmark" =~ ^[^/]+/[^/]+$ ]] || die "Benchmark must be platform/design: $benchmark"
  platform="${benchmark%%/*}"
  design="${benchmark##*/}"
  [[ -f "${FLOW_DIR_OVERRIDE}/designs/${platform}/${design}/config.mk" ]] || die "Missing ORFS config.mk for ${benchmark}"
  benchmark_config_path="$(resolve_benchmark_config_path "$platform" "$design")"
  [[ -f "$benchmark_config_path" ]] || die "Benchmark config not found for ${benchmark}: $benchmark_config_path"
done

log "root_dir=$ROOT_DIR"
log "python=$PYTHON_BIN"
log "runtime_config=$RUNTIME_CONFIG"
if [[ -n "$BENCHMARK_CONFIG" ]]; then
  log "benchmark_config=$BENCHMARK_CONFIG"
fi
log "flow_dir=$FLOW_DIR_OVERRIDE"
log "parallel=$PARALLEL"
log "objective=$OBJECTIVE"
log "method_id=$METHOD_ID"
log "benchmarks=$(join_by , "${BENCHMARKS[@]}")"
log "runs=$(join_by , "${RUNS[@]}")"
log "seeds=$(join_by , "${SEEDS[@]}")"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  log "extra_main_args=${EXTRA_ARGS[*]}"
fi

objective_slug="$(slugify "$OBJECTIVE")"
run_index=0
total_runs=$(( ${#BENCHMARKS[@]} * ${#SEEDS[@]} * ${#RUNS[@]} ))

for seed in "${SEEDS[@]}"; do
  for benchmark in "${BENCHMARKS[@]}"; do
    platform="${benchmark%%/*}"
    design="${benchmark##*/}"

    for run_cap in "${RUNS[@]}"; do
      run_index=$((run_index + 1))
      exp_id="${EXP_PREFIX}_${platform}_${design}_${objective_slug}_p${PARALLEL}_r${run_cap}_s${seed}"
      benchmark_config_path="$(resolve_benchmark_config_path "$platform" "$design")"

      cmd=(
        "$PYTHON_BIN" "src/main.py"
        "--runtime-config" "$RUNTIME_CONFIG"
        "--benchmark-config" "$benchmark_config_path"
        "--objective" "$OBJECTIVE"
        "--method-id" "$METHOD_ID"
        "--seed" "$seed"
        "--submitted-run-cap" "$run_cap"
        "--parallel" "$PARALLEL"
        "--flow-dir" "$FLOW_DIR_OVERRIDE"
        "--exp-id" "$exp_id"
        "--debug-tuning-logs"
      )

      if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
        cmd+=("${EXTRA_ARGS[@]}")
      fi

      log "[$run_index/$total_runs] benchmark=${benchmark} exp_id=$exp_id"
      log "command: ${cmd[*]}"

      if [[ $DRY_RUN -eq 1 ]]; then
        continue
      fi

      "${cmd[@]}"
    done
  done
done

log "Grid sweep completed."
