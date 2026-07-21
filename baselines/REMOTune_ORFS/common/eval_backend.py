"""Shared evaluation backend for the REMOTune / MOTPE / PTPT baselines.

Guarantees the "same view" as PILOT-Agent along three axes:

  * same search space    -> configs come from ``space_loader`` (PILOT config)
  * same ORFS evaluation -> each config is scored by ``pilot_bridge/run_eval.py``
                            which calls PILOT's ORFSInterface/IncrementalRunner
  * same budget          -> a shared, file-locked counter caps *submitted* runs
                            at ``budget`` unique configurations, regardless of
                            optimizer restarts / overshoot.

The optimizer sees normalized objectives (percent-of-baseline, minimization) so
that a single scalar reference point works across power/timing/area. The RAW
objective metrics of every real run are appended to an ``eval_log.jsonl`` which
the offline scorer (``view_eval.py``) consumes to compute HV-Error / ADRS /
feasible-rate exactly as the paper reports them.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from .space_loader import SearchSpace, flat_to_params_by_phase

OBJ_KEYS = ("power", "effective_clock_period", "area")
PENALTY = 300.0  # normalized (~100 nominal); worse than any real run


def _config_hash(flat_config: Dict[str, Any]) -> str:
    items = sorted((str(k), _canon(v)) for k, v in flat_config.items())
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _canon(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 10)
    return value


class EvalBackend:
    def __init__(
        self,
        space: SearchSpace,
        *,
        exp_dir: str,
        pilot_src: str,
        run_eval_script: str,
        cache_db: str,
        budget: int = 128,
        method: str = "method",
        seed: int = 0,
        python_bin: str = sys.executable,
        timeout_minutes: int = 90,
        orfs_variant: Optional[str] = None,
    ) -> None:
        self.space = space
        self.exp_dir = os.path.abspath(exp_dir)
        # FLOW_VARIANT tag under flow/<logs|results|...>/<platform>/<design>/;
        # falls back to the legacy absolute-path variant when not provided.
        self.orfs_variant = orfs_variant or os.path.join(self.exp_dir, "orfs")
        self.pilot_src = os.path.abspath(pilot_src)
        self.run_eval_script = os.path.abspath(run_eval_script)
        self.cache_db = os.path.abspath(cache_db)
        self.budget = int(budget)
        self.method = method
        self.seed = seed
        self.python_bin = python_bin
        self.timeout_minutes = timeout_minutes

        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.cache_db), exist_ok=True)
        self.state_path = os.path.join(self.exp_dir, "_state.json")
        self.log_path = os.path.join(self.exp_dir, "eval_log.jsonl")
        self.req_dir = os.path.join(self.exp_dir, "requests")
        os.makedirs(self.req_dir, exist_ok=True)
        if not os.path.exists(self.state_path):
            self._write_state({"reserved": {}, "done": {}})

        # Baseline normalization reference (populated by init_baseline()).
        self.ref: Dict[str, float] = {}

    # ---- state (file-locked) -------------------------------------------------
    @contextmanager
    def _locked_state(self):
        handle = open(self.state_path, "r+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                state = json.load(handle)
            except json.JSONDecodeError:
                state = {"reserved": {}, "done": {}}
            yield handle, state
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()

    def _write_state(self, state: Dict[str, Any]) -> None:
        with open(self.state_path, "w") as handle:
            json.dump(state, handle)

    def _append_log(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record)
        with open(self.log_path, "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.write(line + "\n")
            handle.flush()
            fcntl.flock(handle, fcntl.LOCK_UN)

    # ---- ORFS invocation -----------------------------------------------------
    def _run_orfs(self, flat_config: Dict[str, Any], run_id: str) -> Dict[str, Any]:
        params_by_phase = flat_to_params_by_phase(self.space, flat_config)
        request = {
            "flow_dir": self.space.flow_dir,
            "platform": self.space.platform,
            "design": self.space.design,
            "base_sdc_file": self.space.base_sdc_file,
            "cache_db": self.cache_db,
            "exp_dir": self.orfs_variant,
            "run_id": run_id,
            "flow_phases": {str(k): v for k, v in self.space.flow_phases.items()},
            "params_by_phase": {str(k): v for k, v in params_by_phase.items()},
        }
        req_path = os.path.join(self.req_dir, f"req_{run_id}.json")
        with open(req_path, "w") as handle:
            json.dump(request, handle)

        env = dict(os.environ)
        env["PYTHONPATH"] = self.pilot_src + os.pathsep + env.get("PYTHONPATH", "")
        try:
            proc = subprocess.run(
                [self.python_bin, self.run_eval_script, req_path],
                capture_output=True, text=True, timeout=self.timeout_minutes * 60,
                env=env,
            )
            payload: Optional[Dict[str, Any]] = None
            for line in proc.stdout.splitlines():
                if line.startswith("PILOT_EVAL_RESULT "):
                    payload = json.loads(line[len("PILOT_EVAL_RESULT "):])
                    break
            if payload is None:
                return {"success": False, "clean": False, "clean_feasible": False,
                        "power": None, "effective_clock_period": None, "area": None,
                        "drc": None, "error": "no_result", "stderr_tail": proc.stderr[-400:]}
            return payload
        except subprocess.TimeoutExpired:
            return {"success": False, "clean": False, "clean_feasible": False,
                    "power": None, "effective_clock_period": None, "area": None,
                    "drc": None, "error": "timeout"}

    # ---- normalization -------------------------------------------------------
    def init_baseline(self) -> Dict[str, Any]:
        """Evaluate the baseline config once (not counted toward budget) to set
        per-objective normalization references. Falls back to 1.0 if a metric is
        missing so normalization never divides by zero."""
        result = self._run_orfs(dict(self.space.baseline_flat), run_id="baseline")
        for key in OBJ_KEYS:
            val = result.get(key)
            self.ref[key] = float(val) if isinstance(val, (int, float)) and val and val > 0 else 1.0
        self._append_log({
            "method": self.method, "seed": self.seed, "kind": "baseline",
            "config": self.space.baseline_flat, **_extract_metrics(result),
            "counted": False, "ts": time.time(),
        })
        return result

    def _normalize(self, result: Dict[str, Any]) -> List[float]:
        if not result.get("success") or not all(
            isinstance(result.get(k), (int, float)) for k in OBJ_KEYS
        ):
            return [PENALTY, PENALTY, PENALTY]
        out: List[float] = []
        for key in OBJ_KEYS:
            ref = self.ref.get(key, 1.0) or 1.0
            out.append(float(result[key]) / ref * 100.0)
        return out

    # ---- public evaluate -----------------------------------------------------
    def evaluate(self, flat_config: Dict[str, Any]) -> List[float]:
        """Return normalized [power, ecp, area] to MINIMIZE. Enforces budget and
        dedup; logs raw metrics of real runs for the offline scorer."""
        h = _config_hash(flat_config)

        # Reserve a slot (or short-circuit) under lock.
        decision = "go"
        with self._locked_state() as (handle, state):
            done = state["done"]
            reserved = state["reserved"]
            if h in done:
                decision = "cached"
                cached_norm = done[h]["norm"]
            elif (len(done) + len(reserved)) >= self.budget:
                decision = "budget"
            else:
                reserved[h] = time.time()
                handle.seek(0)
                handle.truncate()
                json.dump(state, handle)

        if decision == "cached":
            return list(cached_norm)
        if decision == "budget":
            return [PENALTY, PENALTY, PENALTY]

        # Run ORFS (outside lock, allows parallel workers).
        result = self._run_orfs(flat_config, run_id=h)
        norm = self._normalize(result)

        with self._locked_state() as (handle, state):
            state["reserved"].pop(h, None)
            state["done"][h] = {"norm": norm, "clean_feasible": bool(result.get("clean_feasible"))}
            handle.seek(0)
            handle.truncate()
            json.dump(state, handle)

        self._append_log({
            "method": self.method, "seed": self.seed, "kind": "run",
            "hash": h, "config": flat_config, **_extract_metrics(result),
            "norm": norm, "counted": True, "ts": time.time(),
        })
        return norm

    def n_done(self) -> int:
        with self._locked_state() as (_, state):
            return len(state["done"])


def _extract_metrics(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "success": bool(result.get("success")),
        "clean": bool(result.get("clean")),
        "clean_feasible": bool(result.get("clean_feasible")),
        "power": result.get("power"),
        "effective_clock_period": result.get("effective_clock_period"),
        "area": result.get("area"),
        "drc": result.get("drc"),
        "faulty_phase": result.get("faulty_phase"),
        "error": result.get("error"),
    }
