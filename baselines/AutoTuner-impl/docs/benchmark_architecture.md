# Benchmark Architecture

## Design intent

`AutoTuner-impl` is a fair-comparison adapter for AutoTuner-like search methods.

The fork is intended to:
- preserve the original AutoTuner source untouched
- run the same ORFS flow path as PILOT
- use the same benchmark objective and search space as PILOT
- expose AutoTuner search families as the main experimental variable

## File responsibilities

### Entry

- `main.py`
  - CLI
  - config resolution
  - experiment directory allocation
  - benchmark manifest writing

### Runtime

- `runtime/optimizer.py`
  - Python orchestration for baseline and iterative tuning runs
- `runtime/exporters.py`
  - `run_summary.json`, `archive_summary.json`, `external_summary.json`
- `utils/orfs.py`
  - ORFS target execution and metric parsing
- `utils/runner.py`
  - incremental phase execution and phase cache

### Search layer

- `tuner/algorithms.py`
  - AutoTuner-style algorithm adapter
  - `random`, `hyperopt`, `optuna`, `ax`, `pbt`

### Benchmark semantics

- `search/objectives.py`
  - baseline-relative score
- `search/archive.py`
  - clean-feasible Pareto archive and hypervolume
- `config/*.yaml`
  - benchmark search space and baseline parameters

## Expected usage

Main comparison:
- `PILOT-Agent`
- `ORFS-Agent-benchmark`
- `AutoTuner-impl`

All three should share:
- same ORFS runtime
- same benchmark config
- same objective calculation
- same metric logging schema
