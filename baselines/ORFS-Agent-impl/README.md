# ORFS-Agent Benchmark Fork

This directory is an isolated benchmark fork for fair comparison experiments against `PILOT-Agent`.

This is our adaptation of the [ORFS-Agent](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) LLM tuning agent, reworked to run against the **same** search space, ORFS execution path, and objective/scoring contract as PILOT-Agent, so it drops into the same comparison table. Only the proposal engine differs from PILOT-Agent.

Goals:
- avoid runtime imports from PILOT-Agent's `src/` — vendor the minimum shared execution/objective utilities so the baseline is self-contained (see [vendor_notes.md](vendor_notes.md))
- support two benchmark policies under the same execution/objective contract:
  - `native_orfs`: staged ORFS-style `inspect/model/agglomerate` policy (the adapted ORFS-Agent baseline)
  - `pilot_like`: direct prompt ablation against the same contract
- make the valid baseline contract explicit:
  - adapted ORFS-style baseline = `comparison-mode adapted_orfs_baseline` + `prompt-profile native_orfs`
  - `pilot_like` is a prompt ablation, not the default baseline

Non-goals:
- this directory is not a drop-in replacement for the original upstream ORFS-Agent runtime

Current state:
- benchmark runtime/objective utility files have been vendored locally
- a Python entrypoint scaffold is available in [main.py](main.py)
- provenance is documented in [vendor_notes.md](vendor_notes.md)

Planned comparison modes:
1. `PILOT-Agent`
2. `ORFS-Agent-impl --comparison-mode adapted_orfs_baseline --prompt-profile native_orfs`
3. `ORFS-Agent-impl --comparison-mode prompt_ablation --prompt-profile pilot_like`

Directory layout:
- `config/`: local benchmark configs copied from PILOT templates
- `docs/`: benchmark architecture and migration notes
- `llm/`: prompt-profile definitions and future ORFS prompt adapters
- `runtime/`: benchmark-specific runtime/search orchestration
- `search/`: local objective/scoring utilities
- `utils/`: vendored execution, logging, cache, path, and trace helpers

Example dry run:

```bash
python main.py \
  --config config/asap7_aes.yaml \
  --comparison-mode adapted_orfs_baseline \
  --prompt-profile native_orfs
```

Single run (one seed, paper budget of 128 evaluations at batch width 4):

```bash
python main.py \
  --config config/asap7_aes.yaml \
  --comparison-mode adapted_orfs_baseline \
  --prompt-profile native_orfs \
  --seed 0 \
  --iterations 128 \
  --parallel 4
```

Baseline usage notes:
- The default comparison mode is `adapted_orfs_baseline`.
- In that mode, the CLI now enforces `--prompt-profile native_orfs`.
- `native_orfs` now uses a staged `inspect/model/agglomerate` loop with tool-call stage configuration when the backend supports it, plus JSON fallback when it does not.
- `native_orfs` derives surrogate signals from intermediate ORFS JSON reports such as placement, CTS, and global-route metrics before final signoff.
- `pilot_like` still uses the direct single-shot JSON candidate prompt as a prompt-ablation path.
- The benchmark still uses a shared power / effective_clock_period / area contract and shared ORFS execution path.
- This fork remains an adapted ORFS-style benchmark runtime, not the original upstream ORFS-Agent runtime.
