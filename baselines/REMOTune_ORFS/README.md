# REMOTune_ORFS — REMOTune / MOTPE / PTPT baselines under the PILOT-Agent "same view"

This directory adapts the REMOTune repo so that its three optimizers —
**REMOTune** (random-embedding multi-objective trust-region BO), **MOTPE**
(the sampler used by OpenROAD AutoTuner), and **PTPT/MESMO** (max-value entropy
multi-objective BO) — compete against PILOT-Agent on **identical** terms.

The comparison is fair along three axes ("same view"):

| Axis | How it is shared |
|------|------------------|
| **Search space** | `common/space_loader.py` reads PILOT's benchmark YAML (layered over `default.yaml`) → the exact same 11 parameters, ranges, types, phase mapping, and baseline. |
| **ORFS evaluation** | Every config is scored by `pilot_bridge/run_eval.py`, which calls PILOT's own `ORFSInterface` + `IncrementalRunner` + `JsonPhaseCache`. Objectives are **power, effective_clock_period (= clk − WNS), area**; `clean = drc ≤ 0`. |
| **Scoring** | `view_eval.py` computes **HV-Error / ADRS / feasible-rate** with PILOT's `surrogate.hv_metrics`, one shared reference front + anchor over the union of all methods. |

The optimizer and the evaluation/scoring layers are **decoupled**: the baselines
only propose configurations; all ORFS execution and all metric computation reuse
PILOT code, so any difference in the results comes purely from the search
algorithm.

## Files

```
common/space_loader.py     # PILOT YAML  -> 11-param space (no PILOT import; pure YAML)
common/eval_backend.py     # dedup + file-locked budget guard + normalization + logging
pilot_bridge/run_eval.py   # subprocess: runs ONE ORFS flow via PILOT's eval path
run_baseline.py            # launcher: wires Morbo/MOTPE/MESMO + EvalBackend + space
view_eval.py               # offline scorer: HV-Error / ADRS / feasible-rate (uses PILOT hv_metrics)
export_pilot_runs.py       # convert a PILOT run into the same eval_log schema (calibration)
run_baselines.sh           # 6 benchmark × 3 method × 3 seed sweep + scoring commands
opt/                       # original REMOTune algorithms (unmodified: remoroad/tperoad/ptpt)
```

## Why a subprocess bridge?

REMOTune's `utils` package (`opt/utils`) and PILOT's `utils` package (`src/utils`)
collide by name. Running the ORFS evaluation in a **separate process**
(`pilot_bridge/run_eval.py`, launched with `PYTHONPATH=<pilot-src>`) keeps the
two import namespaces isolated while guaranteeing the evaluation is literally
PILOT's code path.

## Environment

The launcher process needs the baseline optimizer deps:
`numpy scipy scikit-learn torch botorch gpytorch optuna platypus-opt pyyaml`.
The bridge subprocess needs PILOT's runtime deps (as in the main repo).
Activate the same environment you use to run `src/main.py` before launching.

> This harness was validated on its pure-Python components (space loading,
> budget/dedup, normalization, scoring). The optimizer imports and live ORFS
> runs require the environment above; run the smoke test first.

## Budget accounting (matches `--submitted-run-cap 128`, batch 4)

`common/eval_backend.py` enforces a **file-locked cap of `--budget` unique
submitted configurations** regardless of optimizer overshoot (e.g. REMOTune
trust-region restarts). Sizing per method:

| Method | init | per-step evals | steps | total |
|--------|------|----------------|-------|-------|
| REMOTune | 16 (4 regions × 4) | 16 (4 regions × batch 4) | 7 | 128 |
| MOTPE | 16 startup | 1 | 112 | 128 |
| PTPT/MESMO | 16 | 1 | 112 | 128 |

The baseline config is evaluated **once, off-budget** (shared freebie, like
PILOT) to set per-objective normalization references.

## Usage

Smoke test (1 real ORFS run through the whole path; needs the flow + envs):

```bash
python3.11 run_baseline.py --method remotune \
    --benchmark-config ../../src/config/asap7_aes.yaml \
    --default-config   ../../src/config/default.yaml \
    --flow-dir ../../OpenROAD-flow-scripts/flow \
    --pilot-src ../../src \
    --exp-root results --seed 0 --budget 4 --parallel 2
```

Full sweep + scoring:

```bash
./run_baselines.sh                      # 6 × 3 × 3
PYTHONPATH=../../src python3.11 view_eval.py \
    --exp-root results --platform asap7 --design aes \
    --out-json results/view_asap7_aes.json
```

Include PILOT in the same table (calibration — verify PILOT's number matches
the paper before trusting the baselines):

```bash
python3.11 export_pilot_runs.py \
    --pilot-results-dir ../../results/asap7/aes/<exp-id> \
    --method pilot --seed 0 --platform asap7 --design aes \
    --exp-root results --submitted 128
PYTHONPATH=../../src python3.11 view_eval.py \
    --exp-root results --platform asap7 --design aes    # now lists pilot + baselines
```

## Design decisions (documented for the paper)

1. **Phase cache**: default is a per-method-seed cache (`--shared-cache` opts
   into one cache shared across methods). Either way the *submitted-run count*
   is identical; the cache only affects wall-clock, not sample count.
2. **Neutral anchor / reference front**: ideal, nadir, and R\* are built from the
   **union of all methods' clean-feasible points**, not from PILOT alone.
3. **timing = effective clock period** (`clk − WNS`), never raw `clk_period`.
4. **ADRS** is the ratio-based average distance from R\* to a method's front, on
   raw objectives (scale-invariant). If your paper's ADRS constant differs,
   recalibrate against the exported PILOT number (step above) — the shared
   scorer makes PILOT and baselines directly comparable regardless.
5. **Parallelism**: REMOTune runs `--parallel` ORFS workers (batch 4); MOTPE and
   PTPT are sequential by construction. The comparison is by evaluation count,
   not wall-clock.
6. **PTPT/MESMO acquisition budget** (`--nsga-iters`, `--newton-iters`) is
   reduced from MESMO's heavy 1024/1024 defaults for tractability; this changes
   only the cheap surrogate search, not the 128 real ORFS evaluations.
