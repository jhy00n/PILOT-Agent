"""PILOT-context single-config evaluator (subprocess entry).

Runs *one* full ORFS flow for a given configuration using the exact same
evaluation path as PILOT-Agent's workers (``ORFSInterface`` +
``IncrementalRunner`` + ``JsonPhaseCache``), then prints a JSON line with the
raw objective metrics and clean/feasible flags.

This script MUST be invoked with PILOT's ``src`` directory on ``sys.path`` (the
launcher sets ``PYTHONPATH``). It is run as an isolated subprocess so that
PILOT's ``utils`` package does not collide with REMOTune's ``opt/utils``.

Usage:
    python3.11 run_eval.py <request.json>

The request JSON contains:
    flow_dir, platform, design, base_sdc_file, cache_db, exp_dir, run_id,
    flow_phases {idx:name}, params_by_phase {idx:{NAME:val}}
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Optional

# PILOT src is expected on sys.path via PYTHONPATH; keep imports lightweight.
from utils.orfs import ORFSInterface
from utils.runner import IncrementalRunner
from utils.cache import JsonPhaseCache

OBJ_KEYS = ("power", "effective_clock_period", "area")


def resolve_base_sdc(flow_dir: str, platform: str, design: str, configured: str) -> str:
    if configured and os.path.exists(configured):
        return configured
    base_sdc_name = "constraint.sdc"
    config_mk = os.path.join(flow_dir, "designs", platform, design, "config.mk")
    if os.path.exists(config_mk):
        try:
            with open(config_mk, "r") as handle:
                for line in handle:
                    if "SDC_FILE" in line and "=" in line:
                        parts = line.split("=")
                        if len(parts) > 1:
                            base_sdc_name = os.path.basename(parts[1].strip())
        except OSError:
            pass
    return os.path.join(flow_dir, "designs", platform, design, base_sdc_name)


def is_clean_measured(metrics: Dict[str, Any]) -> bool:
    drc = metrics.get("drc", metrics.get("drv"))
    if drc is None:
        return True
    try:
        return float(drc) <= 0.0
    except (TypeError, ValueError):
        return False


def main() -> int:
    with open(sys.argv[1], "r") as handle:
        req = json.load(handle)

    flow_dir = req["flow_dir"]
    platform = req["platform"]
    design = req["design"]
    exp_dir = req["exp_dir"]
    run_id = req["run_id"]
    cache_db = req.get("cache_db")

    flow_phases = {int(k): str(v) for k, v in req["flow_phases"].items()}
    params_by_phase = {int(k): dict(v) for k, v in req["params_by_phase"].items()}

    base_sdc_path = resolve_base_sdc(flow_dir, platform, design, req.get("base_sdc_file", "") or "")

    orfs = ORFSInterface(flow_dir, platform, design, base_sdc_path)
    phase_cache = JsonPhaseCache(cache_db) if cache_db else JsonPhaseCache(os.path.join(exp_dir, "phase_cache.json"))
    runner = IncrementalRunner(orfs, phase_cache, flow_phases)

    success, metrics, faulty_phase = runner.run_flow(run_id, params_by_phase, exp_dir)

    metrics = dict(metrics or {})
    clean = is_clean_measured(metrics)
    has_objs = all(metrics.get(k) is not None for k in OBJ_KEYS)
    clean_feasible = bool(success and clean and has_objs)

    out: Dict[str, Any] = {
        "success": bool(success),
        "clean": bool(clean),
        "clean_feasible": clean_feasible,
        "faulty_phase": faulty_phase,
        "power": metrics.get("power"),
        "effective_clock_period": metrics.get("effective_clock_period"),
        "area": metrics.get("area"),
        "drc": metrics.get("drc"),
        "setup_worst_slack": metrics.get("setup_worst_slack"),
        "cache_stats": dict(getattr(runner, "last_run_stats", {}) or {}),
    }
    print("PILOT_EVAL_RESULT " + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
