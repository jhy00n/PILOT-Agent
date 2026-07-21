"""Offline scorer -- the single source of truth for the comparison "view".

Consumes ``eval_log.jsonl`` files produced by ``run_baseline.py`` (and,
optionally, PILOT-Agent runs re-exported to the same schema) and computes
HV-Error, ADRS, and feasible-rate under one shared normalization / reference
front, so every method is judged by identical code.

Normalization & reference are built from the UNION of all methods' & seeds'
clean-feasible points (neutral, not centered on any single method):
  * ideal  = per-objective min over the union
  * nadir  = per-objective max over the union
  * R*     = non-dominated set of the union (best-known Pareto front)
  * HV     = PILOT's ``compute_hv_normalized`` on [ideal,nadir]->[0,1] points
             vs the (1,1,1) reference point (identical to PILOT's archive HV)

Run with PILOT ``src`` on PYTHONPATH so ``surrogate.hv_metrics`` is importable:
    PYTHONPATH=../../src python3.11 view_eval.py \
        --exp-root results --platform asap7 --design aes
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from surrogate.hv_metrics import (  # provided by PILOT src on PYTHONPATH
    NORMALIZED_REFERENCE_POINT,
    OBJECTIVE_KEYS,
    compute_hv_normalized,
    prune_dominated,
)

RAW_KEYS = ("power", "effective_clock_period", "area")
DIR_RE = re.compile(r"^(?P<method>.+?)_(?P<platform>[^_]+)_(?P<design>.+)_seed(?P<seed>\d+)$")


def load_runs(log_path: str) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    if not os.path.exists(log_path):
        return runs
    with open(log_path, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") == "run" and rec.get("counted"):
                runs.append(rec)
    return runs


def clean_feasible_points(runs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    pts: List[Dict[str, float]] = []
    for r in runs:
        if not r.get("clean_feasible"):
            continue
        if not all(isinstance(r.get(k), (int, float)) for k in RAW_KEYS):
            continue
        pts.append({k: float(r[k]) for k in RAW_KEYS})
    return pts


def build_anchor(union: List[Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    ideal: Dict[str, float] = {}
    nadir: Dict[str, float] = {}
    for k in RAW_KEYS:
        vals = [p[k] for p in union]
        ideal[k] = min(vals)
        nadir[k] = max(vals)
    return ideal, nadir


def normalize(points: List[Dict[str, float]], ideal: Dict[str, float], nadir: Dict[str, float]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for p in points:
        q: Dict[str, float] = {}
        for raw_k, obj_k in zip(RAW_KEYS, OBJECTIVE_KEYS):
            denom = nadir[raw_k] - ideal[raw_k]
            q[obj_k] = (p[raw_k] - ideal[raw_k]) / denom if abs(denom) > 1e-12 else 0.0
        out.append(q)
    return out


def hv_of(points: List[Dict[str, float]], ideal: Dict[str, float], nadir: Dict[str, float]) -> float:
    if not points:
        return 0.0
    norm = normalize(points, ideal, nadir)
    return compute_hv_normalized(norm, NORMALIZED_REFERENCE_POINT, objective_keys=OBJECTIVE_KEYS)


def adrs(approx: List[Dict[str, float]], ref: List[Dict[str, float]]) -> Optional[float]:
    """Average distance from reference set to approximation (ratio metric,
    minimization), computed on RAW objectives (scale-invariant)."""
    if not approx or not ref:
        return None
    total = 0.0
    for r in ref:
        best = math.inf
        for s in approx:
            d = 0.0
            for k in RAW_KEYS:
                if r[k] == 0:
                    continue
                d = max(d, max(0.0, (s[k] - r[k]) / r[k]))
            best = min(best, d)
        total += best
    return total / len(ref)


def mean_std(vals: List[float]) -> Tuple[float, float]:
    vals = [v for v in vals if v is not None and not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan")
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, math.sqrt(var)


def discover(exp_root: str, platform: str, design: str) -> Dict[str, Dict[int, str]]:
    """method -> {seed: log_path}"""
    found: Dict[str, Dict[int, str]] = defaultdict(dict)
    for path in glob.glob(os.path.join(exp_root, "*", "eval_log.jsonl")):
        tag = os.path.basename(os.path.dirname(path))
        m = DIR_RE.match(tag)
        if not m:
            continue
        if m.group("platform") != platform or m.group("design") != design:
            continue
        found[m.group("method")][int(m.group("seed"))] = path
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", required=True)
    ap.add_argument("--platform", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--extra-log", action="append", default=[],
                    help="method:seed:path to inject PILOT (or other) runs "
                         "already in the eval_log schema.")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    method_seed_logs = discover(args.exp_root, args.platform, args.design)
    for spec in args.extra_log:
        method, seed, path = spec.split(":", 2)
        method_seed_logs.setdefault(method, {})[int(seed)] = path

    if not method_seed_logs:
        print("No logs discovered.")
        return 1

    # Load all runs; build the shared union of clean-feasible points.
    per_ms_runs: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    union: List[Dict[str, float]] = []
    for method, seeds in method_seed_logs.items():
        for seed, path in seeds.items():
            runs = load_runs(path)
            per_ms_runs[(method, seed)] = runs
            union.extend(clean_feasible_points(runs))

    if not union:
        print("No clean-feasible points across any method; cannot score.")
        return 1

    ideal, nadir = build_anchor(union)
    ref_front = prune_dominated(
        [dict(zip(OBJECTIVE_KEYS, (p[k] for k in RAW_KEYS))) for p in union],
        objective_keys=OBJECTIVE_KEYS,
    )
    # ref_front is in RAW space but keyed by OBJECTIVE_KEYS; remap back to raw keys.
    ref_raw = [{rk: pt[ok] for rk, ok in zip(RAW_KEYS, OBJECTIVE_KEYS)} for pt in ref_front]
    hv_ref = hv_of(ref_raw, ideal, nadir)

    # Per method/seed metrics.
    per_method: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"hv_err": [], "adrs": [], "feas": []})
    for (method, seed), runs in sorted(per_ms_runs.items()):
        cf = clean_feasible_points(runs)
        front_raw: List[Dict[str, float]] = []
        if cf:
            pruned = prune_dominated(
                [dict(zip(OBJECTIVE_KEYS, (p[k] for k in RAW_KEYS))) for p in cf],
                objective_keys=OBJECTIVE_KEYS,
            )
            front_raw = [{rk: pt[ok] for rk, ok in zip(RAW_KEYS, OBJECTIVE_KEYS)} for pt in pruned]

        hv_m = hv_of(front_raw, ideal, nadir)
        hv_err = (hv_ref - hv_m) / hv_ref if hv_ref > 1e-12 else float("nan")
        adrs_v = adrs(front_raw, ref_raw)
        n_runs = len(runs)
        feas = (len(cf) / n_runs) if n_runs else 0.0
        per_method[method]["hv_err"].append(hv_err)
        per_method[method]["adrs"].append(adrs_v if adrs_v is not None else float("nan"))
        per_method[method]["feas"].append(feas)
        print(f"  {method:10s} seed{seed}: HV-Err={hv_err:.4f}  "
              f"ADRS={adrs_v if adrs_v is None else round(adrs_v,4)}  "
              f"feasible={feas*100:.1f}%  (runs={n_runs}, cf={len(cf)})")

    print(f"\n=== {args.platform}/{args.design} | HV(R*)={hv_ref:.4f} | "
          f"|R*|={len(ref_raw)} | union_cf={len(union)} ===")
    print(f"{'method':12s} {'HV-Error':>16s} {'ADRS':>16s} {'Feasible%':>16s}")
    summary: Dict[str, Any] = {"platform": args.platform, "design": args.design,
                               "hv_ref": hv_ref, "ref_size": len(ref_raw), "methods": {}}
    for method, d in per_method.items():
        he_m, he_s = mean_std(d["hv_err"])
        ad_m, ad_s = mean_std(d["adrs"])
        fe_m, fe_s = mean_std(d["feas"])
        print(f"{method:12s} {he_m:7.4f} ± {he_s:5.4f} {ad_m:7.4f} ± {ad_s:5.4f} "
              f"{fe_m*100:6.1f} ± {fe_s*100:4.1f}")
        summary["methods"][method] = {
            "hv_error_mean": he_m, "hv_error_std": he_s,
            "adrs_mean": ad_m, "adrs_std": ad_s,
            "feasible_mean": fe_m, "feasible_std": fe_s,
        }

    if args.out_json:
        with open(args.out_json, "w") as handle:
            json.dump(summary, handle, indent=2)
        print(f"\nWrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
