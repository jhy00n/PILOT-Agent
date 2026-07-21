# Vendor Notes

This directory is a comparison-oriented fork, not an upstream development branch.

## Local copies from `prev/ORFS-Agent-benchmark`

- `utils/config.py`
- `utils/logging.py`
- `utils/tracing.py`
- `utils/paths.py`
- `utils/cache.py`
- `utils/events.py`
- `utils/runner.py`
- `utils/orfs.py`
- `search/objectives.py`
- `search/archive.py`
- `runtime/exporters.py`
- `config/default.yaml`
- `config/asap7_aes.yaml`

These files are copied to keep the benchmark baseline independent from both PILOT `src/` and the ORFS benchmark fork at runtime.

## Reference source from upstream AutoTuner

Reference only:
- `OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/distributed.py`
- `OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/utils.py`
- `OpenROAD-flow-scripts/docs/user/InstructionsForAutoTuner.md`

The benchmark fork does not run upstream AutoTuner directly because native AutoTuner couples:
- native autotuner.json search spaces
- native reward functions
- Ray/Tune orchestration

Benchmark mode reuses only the high-level search-family semantics so objective, search space, runtime, metric parsing, and result schema remain aligned with PILOT.
