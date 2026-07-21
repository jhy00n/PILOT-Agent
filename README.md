# PILOT-Agent

PILOT-Agent auto-tunes [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) (ORFS) tool parameters using an **LLM agent + MCTS**, screened by a **surrogate model** and rewarded by **Pareto/hypervolume** gains over power / timing / area.

This repository contains the framework (`src/`), reproduction scripts, and the modified baseline implementations used for comparison (`baselines/`).

## Setup

Requirements: Python **3.11**, a built ORFS installation, and an LLM API key.

```bash
pip install -r requirements.txt

# ORFS is downloaded/built separately (not part of this repo).
# Reported results use the ORFS 2026Q1 release — check out that tag for reproduction:
git clone --recursive https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts
cd OpenROAD-flow-scripts && git checkout 2026Q1 && cd ..
# ... build per ORFS instructions, then point --flow-dir (or FLOW_DIR) at its flow/ dir

cp .env.example .env   # fill in OPENAI_API_KEY (or DEEPSEEK_API_KEY)
```

## Running

Entry point is `src/main.py`. The config system layers a **benchmark config over a runtime config** (both merged over `src/config/default.yaml`).

```bash
# Single experiment (run from repo root):
python3.11 src/main.py \
  --runtime-config src/config/default.yaml \
  --benchmark-config src/config/asap7_aes.yaml \
  --objective balance --seed 0 --submitted-run-cap 128 --parallel 4 \
  --flow-dir ./OpenROAD-flow-scripts/flow --exp-id my_run

# Full 6-benchmark grid sweep (asap7|sky130hd × aes|jpeg|ibex):
./run.sh --objective balance --seed 0
./run.sh --objective power_only --seeds 0,1 --runs 64,128 --benchmarks asap7/aes
./run.sh --objective balance --seed 0 --dry-run   # print commands only

# Ablation sweep:
./run_ablation.sh
```

- `--objective` presets: `balance`, `power_only`, `clock_only`, `area_only` (see `src/search/objectives.py`), or pass explicit `--weights` / `--constraints`.
- **Budget** = `--submitted-run-cap` (total ORFS executions); `--parallel` sets concurrent ORFS workers.
- Results land in `results/<platform>/<design>/<exp-id>/`: `phase_results.json`, `archive_summary.json`, `run_summary.json`, plus `phase_cache.json`.
- W&B logging is on by default; set `wandb.enabled: false` in the runtime config (or leave `WANDB_API_KEY` unset) to disable.

The **phase cache** (keyed by cumulative parameter hash per phase) shares ORFS phase outputs across runs and experiments; a shared `baseline` run is computed once and reused.

## How it works

An ORFS flow is 6 ordered phases — `synth → floorplan → place → cts → route → finish` — each exposing a few parameters (11 tunable in total). The MCTS tree has one level per phase; a root-to-leaf path is a full configuration. Each iteration is a three-tier funnel:

1. **Propose** — MCTS descends by PUCT; at the frontier the LLM generator proposes next-phase parameters with search-state context (history, Pareto-frontier runs, failure hotspots, exploration gaps).
2. **Screen** — the surrogate predicts metrics + feasibility + expected ΔHV; a policy labels each candidate `execute` / `audit` / `skip` and fills the parallel batch.
3. **Execute** — selected candidates run through ORFS; clean+feasible results enter the Pareto archive, the ΔHV gain becomes the MCTS reward, and the surrogate retrains.

Module map:

| Area | Files |
|------|-------|
| Orchestration | `src/runtime/optimizer.py` — the whole loop, batching, dedup, serialization |
| Search | `src/search/mcts.py` (PUCT tree), `flat.py` (flat-LLM ablation), `tree.py`, `objectives.py` |
| LLM | `src/llm/generator.py`, `client.py` (OpenAI/DeepSeek), `prompt_builder.py`, `prompt_templates.py` |
| Surrogate | `src/surrogate/model.py`, `policy.py`, `triage.py`, `archive.py`, `anchor_box.py`, `hv_metrics.py` |
| ORFS I/O | `src/utils/orfs.py`, `runner.py` (incremental phase-cache resume), `cache.py` |

## Configs and ablations

Runtime configs in `src/config/` are copies of `default.yaml` with a changed `ablation:` block — diff against `default.yaml` to see what each toggles:

| Config | Tests |
|--------|-------|
| `no_llm` | value of the LLM proposal engine |
| `no_context` | search-state context in generator prompts |
| `no_mcts` / `vanilla_puct` | tree policy variants |
| `flat_llm` | tree-structured vs. flat full-config LLM proposal |
| `crop_retrieval`, `crop_retrieval_nosurr` | CROP-style retrieval baselines |
| `no_surrogate` | surrogate screening tier |
| `deepseek` | LLM provider swap |

Benchmark configs (`asap7_aes.yaml`, `sky130hd_jpeg.yaml`, …) set platform/design, benchmark-specific `baseline_parameters`, and per-phase parameter search ranges.

## Baselines (`baselines/`)

Each baseline is a **modification of its original published source**, not a reimplementation — we changed only the parts needed to share PILOT-Agent's search space, ORFS evaluation, and scoring, and left the original search/proposal algorithm intact. For every baseline, the unmodified upstream attribution is preserved alongside our version (e.g. `REMOTune_ORFS/UPSTREAM_README.md`, and the citation there), and each baseline's `README.md` / `vendor_notes.md` records exactly what was changed and what was vendored verbatim.

Reviewer-facing fairness note: all baselines share the **same search space, ORFS evaluation path, and scoring** as PILOT-Agent — only the proposal engine differs.

- `baselines/REMOTune_ORFS/` — modified REMOTune reference implementation (Zheng et al., TODAES 2023) adapted to ORFS: **REMOTune / MOTPE / PTPT**. The shared harness lives here: `common/space_loader.py` (same 11-param space from the PILOT yaml configs), `common/eval_backend.py` → `pilot_bridge/run_eval.py` (literal PILOT `ORFSInterface`/phase-cache eval path), and `view_eval.py` (same offline HV-Error / ADRS / feasible-rate scoring). Run with `baselines/REMOTune_ORFS/run_baselines.sh`. Extra deps: `optuna` (MOTPE), `platypus-opt` (PTPT).
- `baselines/AutoTuner-impl/` — our adaptation of ORFS **AutoTuner**, keeping AutoTuner's algorithm choices (`hyperopt`, `ax`, `optuna`, `pbt`, `random`) but replacing its native score/search-space coupling with the shared PILOT space, ORFS execution, and objective contract. Vendors the shared utilities locally (`vendor_notes.md`) so it is self-contained. Run with `python3.11 main.py --config config/asap7_aes.yaml --algorithm hyperopt --seed 0 --iterations 128 --parallel 4`.
- `baselines/ORFS-Agent-impl/` — our adaptation of the **ORFS-Agent** LLM tuning agent, reworked to share PILOT-Agent's space, ORFS execution, and objective/scoring contract. Vendors the shared utilities locally (`vendor_notes.md`) so it is self-contained. Two modes: `native_orfs` (the adapted ORFS-Agent baseline) and `pilot_like` (a prompt ablation). Run with `python main.py --config config/asap7_aes.yaml --comparison-mode adapted_orfs_baseline --prompt-profile native_orfs`.

Each baseline README documents the deliberate deviations from its upstream.

### Scoring all methods on one view (fair comparison)

PILOT-Agent and every baseline are judged by the **same offline scorer** — `baselines/REMOTune_ORFS/view_eval.py` — which builds one shared reference front over the union of all methods and reports **HV-Error / ADRS / feasible-rate**. This is the workflow behind the paper's comparison tables:

```bash
# 1. Run PILOT-Agent and the baselines for a benchmark (e.g. asap7/aes), each at the same budget.

# 2. Export the PILOT-Agent run into the shared eval_log.jsonl schema
#    (baselines write theirs directly; failed runs are padded to keep the feasible-rate denominator correct):
cd baselines/REMOTune_ORFS
python3.11 export_pilot_runs.py \
  --pilot-results-dir ../../results/asap7/aes/<exp-id> \
  --method pilot --seed 0 --platform asap7 --design aes \
  --exp-root results --submitted 128

# 3. Score PILOT + all baselines together on one reference front
#    (needs PILOT src/ on PYTHONPATH for surrogate.hv_metrics):
PYTHONPATH=../../src python3.11 view_eval.py \
  --exp-root results --platform asap7 --design aes
```

Because the scorer decouples the optimizer from evaluation and scoring, any difference in the numbers comes purely from the search algorithm — see `baselines/REMOTune_ORFS/README.md` for the three shared invariants (search space, ORFS evaluation, scoring).

> **On using upstream AutoTuner directly:** we deliberately do *not* invoke ORFS's bundled AutoTuner (`OpenROAD-flow-scripts/tools/AutoTuner`) as-is. That would run a *different* search space, ORFS launcher (ray), and scoring than PILOT-Agent — precisely the apples-to-oranges comparison the fairness argument avoids. `AutoTuner-impl` keeps AutoTuner's search policy but routes every evaluation through PILOT's eval path, so the sole difference from PILOT-Agent is the optimizer.

## License

BSD 3-Clause (see `LICENSE`). `baselines/REMOTune_ORFS/` contains modified third-party code; copyright of the original REMOTune implementation remains with its authors.
