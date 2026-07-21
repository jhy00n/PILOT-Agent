from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from runtime.exporters import export_summaries
from search.archive import CleanFeasibleParetoArchive
from search.objectives import ObjectiveProfile, calculate_score
from tuner.algorithms import AutoTunerSearchPolicy
from utils.cache import JsonPhaseCache, NoOpPhaseCache, get_cumulative_hash
from utils.config import clone_phase_params
from utils.events import (
    ExperimentEventLogger,
    OrfsRunEvent,
    RunCompletedEvent,
    RunStartedEvent,
    ScoreEvent,
    default_meta,
)
from utils.logging import setup_logging
from utils.orfs import ORFSInterface
from utils.paths import BASELINE_VARIANT, ExperimentPaths
from utils.runner import IncrementalRunner

logger = logging.getLogger(__name__)


def _build_flow_phases(config: Mapping[str, Any]) -> Dict[int, str]:
    configured = config.get("flow_phases")
    if configured:
        return dict(sorted({int(key): value for key, value in configured.items()}.items()))
    return {1: "synth", 2: "floorplan", 3: "place", 4: "cts", 5: "route", 6: "finish"}


def _normalize_anchor_triplet(anchor_cfg: Mapping[str, Any]) -> Dict[str, float]:
    return {
        "power": float(anchor_cfg["power"]),
        "effective_clock_period": float(anchor_cfg.get("effective_clock_period", anchor_cfg.get("timing"))),
        "area": float(anchor_cfg["area"]),
    }


def resolve_fixed_anchor_points(
    config: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, str]]:
    normalization_cfg = config.get("normalization", {}) or {}
    ideal_cfg = normalization_cfg.get("ideal_point") or {}
    ref_cfg = normalization_cfg.get("reference_point") or {}
    if ideal_cfg and ref_cfg:
        return (
            _normalize_anchor_triplet(ideal_cfg),
            _normalize_anchor_triplet(ref_cfg),
            {"anchor_mode": "fixed", "anchor_source": "explicit"},
        )

    baseline_power = baseline_metrics.get("power")
    baseline_timing = baseline_metrics.get("effective_clock_period") or baseline_metrics.get("timing")
    baseline_area = baseline_metrics.get("area")
    if baseline_power is None or baseline_timing is None or baseline_area is None:
        raise ValueError("Baseline metrics are incomplete; cannot construct normalization anchors.")

    ideal_scale = float(normalization_cfg.get("ideal_scale", 0.85))
    reference_scale = float(normalization_cfg.get("reference_scale", 1.15))
    ideal = {
        "power": float(baseline_power) * ideal_scale,
        "effective_clock_period": float(baseline_timing) * ideal_scale,
        "area": float(baseline_area) * ideal_scale,
    }
    reference = {
        "power": float(baseline_power) * reference_scale,
        "effective_clock_period": float(baseline_timing) * reference_scale,
        "area": float(baseline_area) * reference_scale,
    }
    return ideal, reference, {"anchor_mode": "fixed", "anchor_source": "baseline_scaled"}


def constraints_satisfied(metrics: Mapping[str, Any], profile: ObjectiveProfile) -> bool:
    for metric, bounds in profile.constraints.items():
        actual = metrics.get(metric)
        if actual is None and metric == "drv":
            actual = metrics.get("drc")
        if actual is None:
            continue
        actual_value = float(actual)
        if "max" in bounds and actual_value > float(bounds["max"]):
            return False
        if "min" in bounds and actual_value < float(bounds["min"]):
            return False
    return True


def is_clean(metrics: Mapping[str, Any]) -> bool:
    drc = metrics.get("drc", metrics.get("drv"))
    if drc is None:
        return True
    return float(drc) <= 0.0


def changed_knobs(
    params_by_phase: Mapping[int, Mapping[str, Any]],
    baseline_params: Mapping[int, Mapping[str, Any]],
) -> list[str]:
    changes: list[str] = []
    for phase_idx, params in sorted(params_by_phase.items()):
        baseline_phase = baseline_params.get(phase_idx, {})
        for name, value in sorted(params.items()):
            if baseline_phase.get(name) != value:
                changes.append(f"{phase_idx}:{name}")
    return changes


def _mock_metrics(
    *,
    params_by_phase: Mapping[int, Mapping[str, Any]],
    baseline_metrics: Mapping[str, Any],
    seed: int,
) -> Tuple[str, Dict[str, Any]]:
    digest = hashlib.sha256(
        json.dumps(params_by_phase, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    rng = random.Random(seed ^ int(digest[:8], 16))
    status_roll = rng.random()
    if status_roll < 0.08:
        return "timeout", {}
    if status_roll < 0.18:
        return "fail", {}

    base_power = float(baseline_metrics.get("power", 1.0))
    base_timing = float(baseline_metrics.get("effective_clock_period", baseline_metrics.get("timing", 1.0)))
    base_area = float(baseline_metrics.get("area", 1.0))
    metrics = {
        "power": round(base_power * (1.0 + rng.uniform(-0.11, 0.11)), 6),
        "effective_clock_period": round(base_timing * (1.0 + rng.uniform(-0.11, 0.11)), 6),
        "timing": None,
        "area": round(base_area * (1.0 + rng.uniform(-0.07, 0.07)), 6),
        "wirelength": round(1000.0 * (1.0 + rng.uniform(-0.17, 0.17)), 3),
        "drc": 0 if rng.random() > 0.30 else rng.randint(1, 10),
    }
    metrics["timing"] = metrics["effective_clock_period"]
    return "success", metrics


def run_flow_task(
    *,
    run_id: str,
    params_by_phase: Dict[int, Dict[str, Any]],
    flow_dir: str,
    platform: str,
    design: str,
    base_sdc_path: str,
    flow_phases: Dict[int, str],
    experiment_dir: str,
    cache_db_path: str,
    cache_enabled: bool,
) -> Tuple[str, Dict[str, Any], Optional[str], Dict[str, Any]]:
    setup_logging()
    orfs = ORFSInterface(flow_dir, platform, design, base_sdc_path)
    phase_cache = JsonPhaseCache(cache_db_path) if cache_enabled else NoOpPhaseCache()
    runner = IncrementalRunner(orfs, phase_cache, flow_phases)
    success, metrics, faulty_phase = runner.run_flow(run_id, params_by_phase, experiment_dir)
    status = "success" if success else ("timeout" if runner.last_run_stats.get("failure_reason") == "timeout" else "fail")
    return status, metrics, faulty_phase, dict(runner.last_run_stats)


def run_baseline(
    *,
    flow_dir: str,
    platform: str,
    design: str,
    base_sdc_path: str,
    flow_phases: Dict[int, str],
    baseline_params: Dict[int, Dict[str, Any]],
    output_root: Path,
    cache_enabled: bool,
    dry_run: bool,
    seed: int,
) -> Dict[str, Any]:
    if dry_run:
        status, metrics = _mock_metrics(
            params_by_phase=baseline_params,
            baseline_metrics={"power": 1.0, "effective_clock_period": 1.0, "area": 1.0},
            seed=seed,
        )
        if status != "success":
            return {"power": 1.0, "effective_clock_period": 1.0, "timing": 1.0, "area": 1.0, "drc": 0}
        return metrics

    cache_dir = output_root.parent / BASELINE_VARIANT
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = JsonPhaseCache(str(cache_dir / "phase_cache.json")) if cache_enabled else NoOpPhaseCache()
    orfs = ORFSInterface(flow_dir, platform, design, base_sdc_path)
    runner = IncrementalRunner(orfs, cache, flow_phases)
    success, metrics, _ = runner.run_flow("baseline", clone_phase_params(baseline_params), BASELINE_VARIANT)
    if not success:
        raise RuntimeError("Baseline ORFS run failed; benchmark experiment cannot continue.")
    return metrics


def run_optimization(
    *,
    args: Any,
    config: Mapping[str, Any],
    config_path: str,
    exp_paths: ExperimentPaths,
    method_id: str,
    benchmark_id: str,
    algorithm: str,
    flow_dir: str,
    base_sdc_path: str,
    baseline_params: Dict[int, Dict[str, Any]],
    objective_profile: ObjectiveProfile,
) -> Dict[str, Any]:
    flow_phases = _build_flow_phases(config)
    output_dir = exp_paths.local_dir
    cache_db_path = str(exp_paths.cache_db_path)
    cache_enabled = bool((config.get("execution", {}) or {}).get("cache_enabled", True))
    dry_run = bool(getattr(args, "dry_run", False) or not os.path.exists(flow_dir))
    if dry_run and not getattr(args, "dry_run", False):
        logger.warning("Flow directory %s not found. Falling back to dry-run execution.", flow_dir)

    benchmark_seed = int(getattr(args, "seed", 0))
    baseline_metrics = run_baseline(
        flow_dir=flow_dir,
        platform=config.get("platform", "unknown"),
        design=config.get("design", "unknown"),
        base_sdc_path=base_sdc_path,
        flow_phases=flow_phases,
        baseline_params=baseline_params,
        output_root=output_dir,
        cache_enabled=cache_enabled,
        dry_run=dry_run,
        seed=benchmark_seed,
    )

    if not objective_profile.references:
        objective_profile.references = {
            "power": float(baseline_metrics.get("power")),
            "timing": float(baseline_metrics.get("effective_clock_period", baseline_metrics.get("timing"))),
            "area": float(baseline_metrics.get("area")),
        }

    ideal_point, reference_point, normalization_meta = resolve_fixed_anchor_points(config, baseline_metrics)
    archive = CleanFeasibleParetoArchive(
        ideal_point=ideal_point,
        reference_point=reference_point,
        anchor_mode=normalization_meta["anchor_mode"],
        anchor_source=normalization_meta["anchor_source"],
    )

    event_logger = ExperimentEventLogger(
        exp_id=exp_paths.experiment_dir,
        method_id=method_id,
        benchmark_id=benchmark_id,
        seed=benchmark_seed,
        output_dir=output_dir,
        debug_diagnostics=bool((config.get("diagnostics", {}) or {}).get("debug_tuning_logs", False)),
    )

    started = time.perf_counter()
    event_logger.log(
        RunStartedEvent(
            event_type="run_started",
            objective_mode=getattr(args, "objective", None),
            objective_input_mode=objective_profile.input_mode,
            objective_raw_goal=objective_profile.raw_goal,
            objective_tradeoff_description=objective_profile.tradeoff_description,
            objective_constraints=objective_profile.constraints,
            normalization_anchor_mode=normalization_meta["anchor_mode"],
            normalization_anchor_source=normalization_meta["anchor_source"],
            normalization_ideal_point=ideal_point,
            normalization_reference_point=reference_point,
            hv_method_tag="3d_exact",
            hv_warmstart_min_clean_points=0,
            submitted_run_cap=int(args.iterations),
            **default_meta(config_path, int(args.iterations), int(args.parallel)),
        )
    )

    policy = AutoTunerSearchPolicy(
        config=config,
        flow_phases=flow_phases,
        baseline_params=baseline_params,
        algorithm=algorithm,
        seed=benchmark_seed,
    )

    run_records: list[Dict[str, Any]] = []
    best_score = float("-inf")
    submitted_run_cap = int(args.iterations)
    parallel = max(1, int(args.parallel))
    pending_iter = 1

    try:
        while len(run_records) < submitted_run_cap:
            batch_size = min(parallel, submitted_run_cap - len(run_records))
            proposals = policy.propose_candidates(
                iter_idx=pending_iter,
                batch_size=batch_size,
                history=run_records,
            )
            actual_batch = proposals[:batch_size]
            tasks = []
            for batch_idx, proposal in enumerate(actual_batch, start=1):
                run_id = f"{pending_iter:03d}_{batch_idx:02d}"
                params_by_phase = clone_phase_params(proposal.params_by_phase)
                config_hash = get_cumulative_hash(params_by_phase, max(flow_phases))
                tasks.append((run_id, proposal, params_by_phase, config_hash))

            results = []
            if dry_run or batch_size == 1:
                for run_id, _, params_by_phase, _ in tasks:
                    wall_start = time.perf_counter()
                    if dry_run:
                        status, metrics = _mock_metrics(
                            params_by_phase=params_by_phase,
                            baseline_metrics=baseline_metrics,
                            seed=benchmark_seed,
                        )
                        faulty_phase = None if status == "success" else "mock_flow"
                        stats = {
                            "cache_hits": 0,
                            "cache_misses": len(flow_phases),
                            "failure_reason": None if status == "success" else status,
                            "wall_time_s": time.perf_counter() - wall_start,
                        }
                    else:
                        status, metrics, faulty_phase, stats = run_flow_task(
                            run_id=run_id,
                            params_by_phase=params_by_phase,
                            flow_dir=flow_dir,
                            platform=config.get("platform", "unknown"),
                            design=config.get("design", "unknown"),
                            base_sdc_path=base_sdc_path,
                            flow_phases=flow_phases,
                            experiment_dir=exp_paths.experiment_dir,
                            cache_db_path=cache_db_path,
                            cache_enabled=cache_enabled,
                        )
                        stats["wall_time_s"] = time.perf_counter() - wall_start
                    results.append((status, metrics, faulty_phase, stats))
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
                    future_map = {
                        executor.submit(
                            run_flow_task,
                            run_id=run_id,
                            params_by_phase=params_by_phase,
                            flow_dir=flow_dir,
                            platform=config.get("platform", "unknown"),
                            design=config.get("design", "unknown"),
                            base_sdc_path=base_sdc_path,
                            flow_phases=flow_phases,
                            experiment_dir=exp_paths.experiment_dir,
                            cache_db_path=cache_db_path,
                            cache_enabled=cache_enabled,
                        ): run_id
                        for run_id, _, params_by_phase, _ in tasks
                    }
                    ordered = {}
                    for future in concurrent.futures.as_completed(future_map):
                        ordered[future_map[future]] = future.result()
                    for run_id, _, _, _ in tasks:
                        results.append(ordered[run_id])

            for (run_id, proposal, params_by_phase, config_hash), (status, metrics, faulty_phase, stats) in zip(tasks, results):
                score = calculate_score(metrics if status == "success" else None, objective_profile)
                satisfied = bool(status == "success" and constraints_satisfied(metrics, objective_profile))
                clean = bool(status == "success" and satisfied and is_clean(metrics))
                archive_update = archive.add_measured(
                    metrics=metrics,
                    success=status == "success",
                    clean=clean,
                    config_hash=config_hash,
                    iter_idx=pending_iter,
                    run_id=run_id,
                    params=params_by_phase,
                    metadata={"source": proposal.source, "rationale": proposal.rationale, "algorithm": algorithm},
                )
                best_score = max(best_score, score)
                elapsed_wall_s = time.perf_counter() - started
                metrics_payload = dict(metrics)
                if "timing" not in metrics_payload and "effective_clock_period" in metrics_payload:
                    metrics_payload["timing"] = metrics_payload["effective_clock_period"]

                record = {
                    "iter_idx": pending_iter,
                    "run_id": run_id,
                    "status": status,
                    "faulty_phase": faulty_phase,
                    "score": score,
                    "metrics": metrics_payload,
                    "constraints_satisfied": satisfied,
                    "clean_feasible": clean,
                    "changed_knobs": changed_knobs(params_by_phase, baseline_params),
                    "source": proposal.source,
                    "rationale": proposal.rationale,
                    "algorithm": algorithm,
                    "params_by_phase": {str(idx): dict(values) for idx, values in params_by_phase.items()},
                    "archive_hv": archive_update.get("archive_hv"),
                    "delta_hv": archive_update.get("delta_hv"),
                    "elapsed_wall_s": elapsed_wall_s,
                    "wall_time_s": stats.get("wall_time_s", stats.get("total_phase_runtime_s")),
                }
                run_records.append(record)

                event_logger.log(
                    OrfsRunEvent(
                        event_type="orfs_run",
                        iter_idx=pending_iter,
                        leaf_hash=config_hash,
                        run_id=run_id,
                        status=status,
                        wall_time_s=float(record["wall_time_s"] or 0.0),
                        phase_cache_hits=stats.get("cache_hits"),
                        phase_cache_misses=stats.get("cache_misses"),
                    )
                )
                event_logger.log(
                    ScoreEvent(
                        event_type="score",
                        iter_idx=pending_iter,
                        leaf_hash=config_hash,
                        run_id=run_id,
                        score=score,
                        metrics=metrics_payload,
                        is_measured=True,
                        best_so_far=best_score,
                        full_runs_completed=len(run_records),
                        elapsed_wall_s=elapsed_wall_s,
                        constraints_satisfied=satisfied,
                        clean_feasible=clean,
                        archive_hv=archive_update.get("archive_hv"),
                        delta_hv=archive_update.get("delta_hv"),
                    )
                )
            pending_iter += 1
    finally:
        elapsed_wall_s = time.perf_counter() - started
        event_logger.log(
            RunCompletedEvent(
                event_type="run_completed",
                total_full_runs=len(run_records),
                total_submitted_runs=len(run_records),
                best_score=best_score if run_records else float("-inf"),
                elapsed_wall_s=elapsed_wall_s,
            )
        )
        event_logger.close()

    summary = export_summaries(
        output_dir=output_dir,
        method_id=method_id,
        benchmark_id=benchmark_id,
        prompt_profile=algorithm,
        algorithm=algorithm,
        seed=benchmark_seed,
        config_path=config_path,
        objective_profile=objective_profile,
        baseline_metrics=baseline_metrics,
        run_records=run_records,
        archive=archive,
        elapsed_wall_s=elapsed_wall_s,
        submitted_run_cap=submitted_run_cap,
    )

    return {
        "baseline_metrics": baseline_metrics,
        "external_summary": summary,
        "run_records": run_records,
    }
