# Benchmark Architecture

## Design intent

`ORFS-Agent-impl` is a comparison-oriented fork, not an upstream development branch.

The fork is intended to:
- keep the original ORFS-Agent untouched
- reuse the same ORFS execution path as PILOT
- use the same objective/search-space contract as PILOT
- vary prompt profile independently from execution/runtime code
- distinguish the valid adapted ORFS baseline from prompt-only ablations

## File responsibilities

### Entry

- `main.py`
  - benchmark CLI scaffold
  - comparison-mode guardrails
  - config resolution
  - result directory allocation
  - manifest writing

### Runtime

- `utils/orfs.py`
  - execute ORFS `make` targets
  - parse ORFS JSON report metrics
  - expose intermediate placement / CTS / global-route surrogate signals
- `utils/runner.py`
  - incremental phase execution
  - phase-cache lookup/save
- `utils/events.py`
  - common event schema for structured logging

### Benchmark semantics

- `search/objectives.py`
  - objective weights, constraints, explicit scoring semantics
- `config/*.yaml`
  - benchmark search space and baseline parameters

### Prompt layer

- `llm/prompt_profiles.py`
  - prompt-profile metadata
  - native ORFS vs PILOT-like prompt mode selection
- `llm/orfs_policy.py`
  - `native_orfs`: staged `inspect/model/agglomerate` benchmark policy
  - `pilot_like`: direct JSON candidate proposal path for prompt ablations
  - fallback sampling when no LLM response is available
  - tool-call preferred stage configuration with JSON fallback

## Comparison contract

- `comparison_mode=adapted_orfs_baseline`
  - valid cross-method baseline mode
  - requires `prompt_profile=native_orfs`
  - keeps ORFS-style baseline-relative scalar-loss selection over power / clock / area
  - now routes through a staged ORFS-like inspection/modeling/selection loop
- `comparison_mode=prompt_ablation`
  - enables prompt-profile experiments such as `pilot_like`
  - should not be reported as the primary ORFS baseline without qualification

## Current implementation split

1. benchmark entrypoint
2. staged ORFS-style benchmark adapter for `native_orfs`
3. common execution runtime
4. unified result schema exporter

## Remaining gap

- The fork still runs on the benchmark's shared execution/objective contract.
- It now mirrors upstream ORFS more closely by using staged tool-style configuration and intermediate-report surrogate signals.
- It is still not a byte-for-byte reproduction of the original Claude runtime or log parser, so it should remain described as an adapted ORFS-style benchmark baseline.
