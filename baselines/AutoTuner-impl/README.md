# AutoTuner Benchmark Fork

`AutoTuner-impl` is an isolated comparison fork for fair experiments against PILOT-Agent.

This fork:
- keeps upstream `OpenROAD-flow-scripts/tools/AutoTuner` untouched
- uses the same ORFS execution path and metric parsing contract as PILOT
- uses the same benchmark objective and search-space contract as PILOT
- replaces AutoTuner's native score/search-space coupling with a benchmark-mode adapter

## Directory intent

- `main.py`
  - benchmark entrypoint
- `runtime/`
  - ORFS execution loop, baseline run, summary export
- `tuner/`
  - AutoTuner-style search policy with algorithm selector
- `utils/`, `search/`, `config/`
  - local vendored runtime/objective/config copies

## Quick start

Dry-run smoke validation:

```bash
python3.11 main.py \
  --config config/asap7_aes.yaml \
  --dry-run \
  --iterations 2 \
  --parallel 2
```

Real run (paper budget of 128 evaluations at batch width 4):

```bash
python3.11 main.py \
  --config config/asap7_aes.yaml \
  --algorithm hyperopt \
  --seed 0 \
  --iterations 128 \
  --parallel 4
```

## Notes

- This fork does not import `src/` from PILOT-Agent at runtime.
- The original AutoTuner search families are exposed through `--algorithm`.
- When optional AutoTuner dependencies are unavailable, the benchmark policy still runs with local search-family approximations so the harness remains executable.
