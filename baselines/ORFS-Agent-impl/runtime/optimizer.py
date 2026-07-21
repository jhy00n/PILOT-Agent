from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from llm.orfs_policy import ORFSBenchmarkPolicy, ProposedCandidate
from search.archive import CleanFeasibleParetoArchive
from search.objectives import (
    FAILURE_SCORE_SENTINEL,
    ObjectiveProfile,
    calculate_pilot_report_score,
    calculate_raw_objective,
    calculate_score,
)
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
from utils.wandb_logger import WandbLogger

from runtime.exporters import export_summaries

logger = logging.getLogger(__name__)


def _count_run_statuses(run_records: Sequence[Mapping[str, Any]]) -> Tuple[int, int]:
    success_count = sum(1 for record in run_records if record.get("status") == "success")
    fail_count = sum(1 for record in run_records if record.get("status") == "fail")
    return success_count, fail_count


def _build_wandb_iteration_payload(
    *,
    iter_idx: int,
    run_id: str,
    config_hash: str,
    status: str,
    satisfied: bool,
    clean: bool,
    internal_score: float,
    raw_objective: Optional[float],
    comparison_score: float,
    archive_hv: Optional[float],
    delta_hv: Optional[float],
    archive_size: Optional[int],
    archive_entered: Optional[bool],
    elapsed_wall_s: float,
    wall_time_s: Optional[float],
    source: str,
    best_success_score: Optional[float],
    best_feasible_score: Optional[float],
    best_report_score: Optional[float],
    best_feasible_report_score: Optional[float],
    best_success_raw_objective: Optional[float],
    best_feasible_raw_objective: Optional[float],
    full_runs_completed: int,
    success_count: int,
    fail_count: int,
) -> Dict[str, Any]:
    payload = {
        "iter_idx": iter_idx,
        "run_id": run_id,
        "batch_idx": int(run_id.split("_")[1]),
        "selected_leaf_hash": config_hash,
        "orfs_executed": True,
        "orfs_status": status,
        "constraints_satisfied": satisfied,
        "clean_feasible": clean,
        "internal_score": internal_score,
        "report_score": comparison_score,
        "raw_objective": raw_objective,
        "comparison_score": comparison_score,
        "archive_hv": archive_hv,
        "delta_hv": delta_hv,
        "archive_size": archive_size,
        "archive_entered": archive_entered,
        "elapsed_wall_s": elapsed_wall_s,
        "wall_time_s": wall_time_s,
        "orfs_wall_time_s": wall_time_s,
        "source": source,
        "best_success_score_so_far": best_success_score,
        "best_feasible_score_so_far": best_feasible_score,
        "best_report_score_so_far": best_report_score,
        "best_comparison_score_so_far": best_report_score,
        "best_feasible_comparison_score_so_far": best_feasible_report_score,
        "best_success_raw_objective_so_far": best_success_raw_objective,
        "best_feasible_raw_objective_so_far": best_feasible_raw_objective,
        "score_measured": comparison_score,
        "best_so_far_measured": best_report_score,
        "delta_hv_measured": delta_hv,
        "full_runs_completed": full_runs_completed,
        "success_count": success_count,
        "fail_count": fail_count,
    }
    return payload


def _build_wandb_summary_payload(
    *,
    summary: Mapping[str, Any],
    best_success_score: Optional[float],
    best_feasible_score: Optional[float],
    best_report_score: Optional[float],
    best_feasible_report_score: Optional[float],
    best_success_raw_objective: Optional[float],
    best_feasible_raw_objective: Optional[float],
    archive_size: int,
    measured_clean_points: int,
    success_count: int,
    fail_count: int,
) -> Dict[str, Any]:
    payload = dict(summary)
    payload.update(
        {
            "best_score": best_report_score,
            "best_report_score": best_report_score,
            "best_internal_score": best_success_score,
            "best_success_score": best_success_score,
            "best_feasible_score": best_feasible_score,
            "best_comparison_score": best_report_score,
            "best_feasible_comparison_score": best_feasible_report_score,
            "best_success_raw_objective": best_success_raw_objective,
            "best_feasible_raw_objective": best_feasible_raw_objective,
            "archive_hv": summary.get("final_clean_feasible_hv", summary.get("archive_hv")),
            "archive_size": archive_size,
            "measured_clean_points": measured_clean_points,
            "measured_attempts": summary.get("measured_attempts"),
            "success_count": success_count,
            "fail_count": fail_count,
        }
    )
    return payload


def _export_progress_summaries(
    *,
    output_dir: Path,
    method_id: str,
    benchmark_id: str,
    seed: int,
    config_path: str,
    objective_profile: ObjectiveProfile,
    baseline_metrics: Mapping[str, Any] | None,
    run_records: Sequence[Mapping[str, Any]],
    archive: CleanFeasibleParetoArchive,
    elapsed_wall_s: float,
    submitted_run_cap: int,
) -> Dict[str, Any]:
    return export_summaries(
        output_dir=output_dir,
        method_id=method_id,
        benchmark_id=benchmark_id,
        seed=seed,
        config_path=config_path,
        objective_profile=objective_profile,
        baseline_metrics=baseline_metrics,
        run_records=run_records,
        archive=archive,
        elapsed_wall_s=elapsed_wall_s,
        submitted_run_cap=submitted_run_cap,
    )


def _build_flow_phases(config: Mapping[str, Any]) -> Dict[int, str]:
    configured = config.get("flow_phases")
    if configured:
        return dict(sorted({int(key): value for key, value in configured.items()}.items()))
    return {
        1: "synth",
        2: "floorplan",
        3: "place",
        4: "cts",
        5: "route",
        6: "finish",
    }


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
) -> List[str]:
    changes: List[str] = []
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
        "power": round(base_power * (1.0 + rng.uniform(-0.12, 0.12)), 6),
        "effective_clock_period": round(base_timing * (1.0 + rng.uniform(-0.10, 0.10)), 6),
        "timing": None,
        "area": round(base_area * (1.0 + rng.uniform(-0.06, 0.06)), 6),
        "wirelength": round(1000.0 * (1.0 + rng.uniform(-0.15, 0.15)), 3),
        "drc": 0 if rng.random() > 0.28 else rng.randint(1, 8),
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
        status, metrics = _mock_metrics(params_by_phase=baseline_params, baseline_metrics={"power": 1.0, "effective_clock_period": 1.0, "area": 1.0}, seed=seed)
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
    flow_dir: str,
    base_sdc_path: str,
    baseline_params: Dict[int, Dict[str, Any]],
    objective_profile: ObjectiveProfile,
    wandb_logger: Optional[WandbLogger] = None,
) -> Dict[str, Any]:
    flow_phases = _build_flow_phases(config)
    output_dir = exp_paths.local_dir
    cache_db_path = str(exp_paths.cache_db_path)
    cache_enabled = bool((config.get("execution", {}) or {}).get("cache_enabled", True))
    dry_run = bool(getattr(args, "dry_run", False) or not os.path.exists(flow_dir))
    started = time.perf_counter()
    if dry_run and not getattr(args, "dry_run", False):
        logger.warning("Flow directory %s not found. Falling back to dry-run execution.", flow_dir)

    benchmark_seed = int(getattr(args, "seed", 0))
    submitted_run_cap = int(args.iterations)
    parallel = max(1, int(args.parallel))
    baseline_metrics: Dict[str, Any] = {}
    archive: Optional[CleanFeasibleParetoArchive] = None
    event_logger: Optional[ExperimentEventLogger] = None
    summary: Optional[Dict[str, Any]] = None
    run_error: Optional[BaseException] = None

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
    if wandb_logger:
        wandb_logger.log_iteration(
            {
                "iter_idx": -1,
                "batch_idx": -1,
                "selected_leaf_hash": "baseline",
                "orfs_executed": True,
                "orfs_status": "baseline",
            },
            None,
            metrics=baseline_metrics,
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
        anchors_frozen=True,
    )

    event_logger = ExperimentEventLogger(
        exp_id=exp_paths.experiment_dir,
        method_id=method_id,
        benchmark_id=benchmark_id,
        seed=benchmark_seed,
        output_dir=output_dir,
        debug_diagnostics=bool((config.get("diagnostics", {}) or {}).get("debug_tuning_logs", False)),
    )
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

    llm_cfg = config.get("llm", {}) or {}
    policy = ORFSBenchmarkPolicy(
        config=config,
        flow_phases=flow_phases,
        baseline_params=baseline_params,
        objective_profile=objective_profile,
        model=str(llm_cfg.get("model", "deepseek-chat")),
        temperature=float(llm_cfg.get("temperature_generator", 0.6)),
        seed=benchmark_seed,
        event_logger=event_logger,
    )

    run_records: List[Dict[str, Any]] = []
    best_success_score: Optional[float] = None
    best_feasible_score: Optional[float] = None
    best_success_raw_objective: Optional[float] = None
    best_feasible_raw_objective: Optional[float] = None
    best_report_score: Optional[float] = None
    best_feasible_report_score: Optional[float] = None
    pending_iter = 1

    try:
        while len(run_records) < submitted_run_cap:
            batch_size = min(parallel, submitted_run_cap - len(run_records))
            proposals = policy.propose_candidates(
                iter_idx=pending_iter,
                batch_size=batch_size,
                history=run_records,
            )
            if not proposals:
                proposals = policy._sample_candidates(batch_size=batch_size, history=run_records)

            actual_batch = proposals[:batch_size]
            tasks: List[Tuple[str, ProposedCandidate, Dict[int, Dict[str, Any]], str]] = []
            for batch_idx, proposal in enumerate(actual_batch, start=1):
                run_id = f"{pending_iter:03d}_{batch_idx:02d}"
                params_by_phase = clone_phase_params(proposal.params_by_phase)
                config_hash = get_cumulative_hash(params_by_phase, max(flow_phases))
                tasks.append((run_id, proposal, params_by_phase, config_hash))

            results: List[Tuple[str, Dict[str, Any], Optional[str], Dict[str, Any]]] = []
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
                    ordered: Dict[str, Tuple[str, Dict[str, Any], Optional[str], Dict[str, Any]]] = {}
                    for future in concurrent.futures.as_completed(future_map):
                        run_id = future_map[future]
                        ordered[run_id] = future.result()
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
                    metadata={
                        "source": proposal.source,
                        "rationale": proposal.rationale,
                        "prompt_hash": proposal.prompt_hash,
                    },
                )
                elapsed_wall_s = time.perf_counter() - started
                metrics_payload = dict(metrics)
                if "timing" not in metrics_payload and "effective_clock_period" in metrics_payload:
                    metrics_payload["timing"] = metrics_payload["effective_clock_period"]
                raw_objective = calculate_raw_objective(metrics_payload if status == "success" else None, objective_profile)
                report_score = calculate_pilot_report_score(metrics_payload if status == "success" else None, objective_profile)

                if status == "success":
                    if best_success_score is None or score > best_success_score:
                        best_success_score = score
                        best_success_raw_objective = raw_objective
                    if best_report_score is None or report_score > best_report_score:
                        best_report_score = report_score
                    if clean and (best_feasible_score is None or score > best_feasible_score):
                        best_feasible_score = score
                        best_feasible_raw_objective = raw_objective
                    if clean and (best_feasible_report_score is None or report_score > best_feasible_report_score):
                        best_feasible_report_score = report_score

                record = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "iter_idx": pending_iter,
                    "run_id": run_id,
                    "status": status,
                    "orfs_status": status,
                    "orfs_executed": True,
                    "orfs_fail_stage": faulty_phase,
                    "faulty_phase": faulty_phase,
                    "score": score,
                    "report_score": report_score,
                    "score_measured": report_score,
                    "raw_objective": raw_objective,
                    "comparison_score": report_score,
                    "metrics": metrics_payload,
                    "constraints_satisfied": satisfied,
                    "clean_feasible": clean,
                    "changed_knobs": changed_knobs(params_by_phase, baseline_params),
                    "source": proposal.source,
                    "rationale": proposal.rationale,
                    "prompt_hash": proposal.prompt_hash,
                    "params_by_phase": {str(idx): dict(values) for idx, values in params_by_phase.items()},
                    "archive_hv": archive_update.get("archive_hv"),
                    "delta_hv": archive_update.get("delta_hv"),
                    "archive_size": archive_update.get("archive_size"),
                    "archive_entered": archive_update.get("inserted", False),
                    "normalized_objectives": archive_update.get("normalized_point"),
                    "elapsed_wall_s": elapsed_wall_s,
                    "wall_time_s": stats.get("wall_time_s", stats.get("total_phase_runtime_s")),
                    "orfs_wall_time_s": stats.get("wall_time_s", stats.get("total_phase_runtime_s")),
                }
                run_records.append(record)
                if wandb_logger:
                    success_count_so_far, fail_count_so_far = _count_run_statuses(run_records)
                    wandb_logger.log_iteration(
                        _build_wandb_iteration_payload(
                            iter_idx=pending_iter,
                            run_id=run_id,
                            config_hash=config_hash,
                            status=status,
                            satisfied=satisfied,
                            clean=clean,
                            internal_score=score,
                            raw_objective=raw_objective,
                            comparison_score=report_score,
                            archive_hv=archive_update.get("archive_hv"),
                            delta_hv=archive_update.get("delta_hv"),
                            archive_size=archive_update.get("archive_size"),
                            archive_entered=archive_update.get("inserted", False),
                            elapsed_wall_s=elapsed_wall_s,
                            wall_time_s=record["wall_time_s"],
                            source=proposal.source,
                            best_success_score=best_success_score,
                            best_feasible_score=best_feasible_score,
                            best_report_score=best_report_score,
                            best_feasible_report_score=best_feasible_report_score,
                            best_success_raw_objective=best_success_raw_objective,
                            best_feasible_raw_objective=best_feasible_raw_objective,
                            full_runs_completed=len(run_records),
                            success_count=success_count_so_far,
                            fail_count=fail_count_so_far,
                        ),
                        best_report_score,
                        score=report_score,
                        metrics=metrics_payload,
                    )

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
                        best_so_far=best_success_score if best_success_score is not None else FAILURE_SCORE_SENTINEL,
                        full_runs_completed=len(run_records),
                        elapsed_wall_s=elapsed_wall_s,
                        constraints_satisfied=satisfied,
                        clean_feasible=clean,
                        archive_hv=archive_update.get("archive_hv"),
                        delta_hv=archive_update.get("delta_hv"),
                    )
                )
            if wandb_logger:
                success_count_batch = sum(1 for status, _, _, _ in results if status == "success")
                timeout_count_batch = sum(1 for status, _, _, _ in results if status == "timeout")
                fail_count_batch = sum(1 for status, _, _, _ in results if status == "fail")
                batch_success_records = [
                    record for record in run_records[-len(results):]
                    if record.get("status") == "success"
                ]
                batch_metrics = {
                    "success_rate": (success_count_batch / len(results)) if results else None,
                    "duplicates": 0,
                    "unique_leaf_ratio": 1.0,
                    "best_score_batch": max((float(record.get("comparison_score", float("-inf"))) for record in batch_success_records), default=None),
                    "best_score_global": best_report_score,
                    "best_report_score_global": best_report_score,
                    "best_internal_score_global": best_success_score,
                    "best_feasible_score_global": best_feasible_score,
                    "best_feasible_comparison_score_global": best_feasible_report_score,
                    "considered": len(results),
                    "execute_candidates": len(results),
                    "audit_candidates": 0,
                    "skip_candidates": 0,
                    "execute_fallback_triggered": False,
                    "audit_fallback_triggered": False,
                    "submitted": len(results),
                    "executed": len(results),
                    "skipped": 0,
                    "timeouts": timeout_count_batch,
                    "archive_hv": archive.hypervolume(),
                    "archive_size": len(archive.records),
                    "measured_clean_points": archive.measured_clean_points,
                }
                wandb_logger.log_batch(
                    batch_idx=pending_iter,
                    batch_metrics=batch_metrics,
                    failure_hist={
                        "fail": fail_count_batch,
                        "timeout": timeout_count_batch,
                    },
                )
            summary = _export_progress_summaries(
                output_dir=output_dir,
                method_id=method_id,
                benchmark_id=benchmark_id,
                seed=benchmark_seed,
                config_path=config_path,
                objective_profile=objective_profile,
                baseline_metrics=baseline_metrics,
                run_records=run_records,
                archive=archive,
                elapsed_wall_s=time.perf_counter() - started,
                submitted_run_cap=submitted_run_cap,
            )
            pending_iter += 1
    except BaseException as exc:
        run_error = exc
        raise
    finally:
        elapsed_wall_s = time.perf_counter() - started
        if event_logger is not None:
            event_logger.log(
                RunCompletedEvent(
                    event_type="run_completed",
                    total_full_runs=len(run_records),
                    total_submitted_runs=len(run_records),
                    best_score=best_success_score if best_success_score is not None else FAILURE_SCORE_SENTINEL,
                    elapsed_wall_s=elapsed_wall_s,
                )
            )
            event_logger.close()
        if archive is not None:
            try:
                summary = _export_progress_summaries(
                    output_dir=output_dir,
                    method_id=method_id,
                    benchmark_id=benchmark_id,
                    seed=benchmark_seed,
                    config_path=config_path,
                    objective_profile=objective_profile,
                    baseline_metrics=baseline_metrics,
                    run_records=run_records,
                    archive=archive,
                    elapsed_wall_s=elapsed_wall_s,
                    submitted_run_cap=submitted_run_cap,
                )
            except Exception:
                if run_error is None:
                    raise
                logger.exception("Failed to export ORFS benchmark summaries during teardown.")
        if wandb_logger and summary is not None:
            try:
                success_count_total, fail_count_total = _count_run_statuses(run_records)
                wandb_logger.log_summary(
                    _build_wandb_summary_payload(
                        summary=summary,
                        best_success_score=best_success_score,
                        best_feasible_score=best_feasible_score,
                        best_report_score=best_report_score,
                        best_feasible_report_score=best_feasible_report_score,
                        best_success_raw_objective=best_success_raw_objective,
                        best_feasible_raw_objective=best_feasible_raw_objective,
                        archive_size=len(archive.records) if archive is not None else 0,
                        measured_clean_points=len(archive.records) if archive is not None else 0,
                        success_count=success_count_total,
                        fail_count=fail_count_total,
                    )
                )
            except Exception:
                if run_error is None:
                    raise
                logger.exception("Failed to push ORFS benchmark summary to W&B during teardown.")

    return {
        "baseline_metrics": baseline_metrics,
        "external_summary": summary,
        "run_records": run_records,
    }
