"""Export a PILOT-Agent run into the shared ``eval_log.jsonl`` schema so the
same offline scorer (``view_eval.py``) judges PILOT and the baselines with
identical code -- the calibration step of the plan.

PILOT writes ``phase_results.json`` (``finish_history``: one row per successful
measured full-flow run, each with ``metrics`` + ``clean_feasible``). Failed
runs are omitted there, so we pad the log with failure rows up to the submitted
budget to keep the feasible-rate denominator correct.

Usage:
    python3.11 export_pilot_runs.py \
        --pilot-results-dir ../../results/asap7/aes/<exp-id> \
        --method pilot --seed 0 --platform asap7 --design aes \
        --exp-root results --submitted 128
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

RAW_KEYS = ("power", "effective_clock_period", "area")


def _metric(metrics: Dict[str, Any], key: str) -> Optional[float]:
    val = metrics.get(key)
    if val is None and key == "effective_clock_period":
        val = metrics.get("timing")
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-results-dir", required=True)
    ap.add_argument("--method", default="pilot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--platform", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--exp-root", required=True)
    ap.add_argument("--submitted", type=int, default=128,
                    help="Total submitted full-flow runs (feasible-rate denominator).")
    args = ap.parse_args()

    phase_results = os.path.join(args.pilot_results_dir, "phase_results.json")
    with open(phase_results, "r") as handle:
        data = json.load(handle)
    finish_history: List[Dict[str, Any]] = data.get("finish_history", []) or []

    # Prefer submitted count from run_summary if present.
    submitted = args.submitted
    run_summary_path = os.path.join(args.pilot_results_dir, "run_summary.json")
    if os.path.exists(run_summary_path):
        try:
            with open(run_summary_path, "r") as handle:
                rs = json.load(handle)
            for key in ("submitted_runs_completed", "full_runs_completed", "submitted_run_cap"):
                if isinstance(rs.get(key), (int, float)):
                    submitted = int(rs[key])
                    break
        except (OSError, json.JSONDecodeError):
            pass

    tag = f"{args.method}_{args.platform}_{args.design}_seed{args.seed}"
    out_dir = os.path.join(os.path.abspath(args.exp_root), tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "eval_log.jsonl")

    rows: List[Dict[str, Any]] = []
    for row in finish_history:
        metrics = row.get("metrics", {}) or {}
        rec = {
            "method": args.method, "seed": args.seed, "kind": "run", "counted": True,
            "clean_feasible": bool(row.get("clean_feasible")),
            "success": True,
            "power": _metric(metrics, "power"),
            "effective_clock_period": _metric(metrics, "effective_clock_period"),
            "area": _metric(metrics, "area"),
            "drc": metrics.get("drc"),
            "run_id": row.get("run_id"),
        }
        rows.append(rec)

    # Pad failures so feasible rate = clean_feasible / submitted.
    n_pad = max(0, submitted - len(rows))
    for i in range(n_pad):
        rows.append({
            "method": args.method, "seed": args.seed, "kind": "run", "counted": True,
            "clean_feasible": False, "success": False,
            "power": None, "effective_clock_period": None, "area": None, "drc": None,
            "run_id": f"failure_pad_{i}",
        })

    with open(out_path, "w") as handle:
        for rec in rows:
            handle.write(json.dumps(rec) + "\n")

    cf = sum(1 for r in rows if r["clean_feasible"])
    print(f"Wrote {out_path}: {len(rows)} rows (submitted={submitted}, "
          f"finish_history={len(finish_history)}, clean_feasible={cf})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
