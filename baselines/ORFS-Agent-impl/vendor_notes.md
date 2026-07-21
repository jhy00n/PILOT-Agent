# Vendor Notes

This benchmark fork intentionally duplicates selected files from `PILOT-Agent/src` instead of importing them at runtime.

Rationale:
- keep the benchmark baseline self-contained
- avoid hidden coupling between the evaluated framework and the comparison target
- make provenance explicit for paper artifacts and reviewer inspection

Vendored files:
- `utils/orfs.py`
  - copied from `src/utils/orfs.py`
  - role: ORFS invocation and metric parsing
- `utils/runner.py`
  - copied from `src/utils/runner.py`
  - role: incremental phase execution and phase-cache reuse
- `utils/events.py`
  - copied from `src/utils/events.py`
  - role: structured experiment event schema
- `utils/cache.py`
  - copied from `src/utils/cache.py`
  - role: phase result cache
- `utils/paths.py`
  - copied from `src/utils/paths.py`
  - role: experiment directory allocation
- `utils/tracing.py`
  - copied from `src/utils/tracing.py`
  - role: no-op tracing helpers and payload summaries
- `utils/logging.py`
  - copied from `src/utils/logging.py`
  - role: local logger setup
- `utils/config.py`
  - copied from `src/utils/config.py`
  - role: config loading and normalization helpers
- `search/objectives.py`
  - copied from `src/search/objectives.py`
  - role: benchmark objective profile and score calculation
- `config/default.yaml`
  - copied from `src/config/default.yaml`
- `config/asap7_aes.yaml`
  - copied from `src/config/asap7_aes.yaml`

Rules for future edits:
- do not import from `src/`
- if a vendored file is modified, document the delta below
- keep changes benchmark-specific and minimal

Local modifications after copy:
- none yet
