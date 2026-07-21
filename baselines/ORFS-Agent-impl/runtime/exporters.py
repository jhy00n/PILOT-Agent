from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from search.archive import CleanFeasibleParetoArchive
from search.objectives import ObjectiveProfile


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _phase_results_rows(
    *,
    output_dir: Path,
    run_records: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    for record in run_records:
        metrics = dict(record.get("metrics") or {})
        if "timing" not in metrics and "effective_clock_period" in metrics:
            metrics["timing"] = metrics["effective_clock_period"]
        report_score = record.get("report_score", record.get("comparison_score", record.get("score")))
        rows.append(
            {
                "timestamp": record.get("timestamp"),
                "score": report_score,
                "internal_score": record.get("score"),
                "report_score": report_score,
                "comparison_score": record.get("comparison_score", report_score),
                "raw_objective": record.get("raw_objective"),
                "metrics": metrics,
                "params": record.get("params_by_phase"),
                "run_id": record.get("run_id"),
                "variant": output_dir.name,
                "clean_feasible": record.get("clean_feasible"),
                "constraints_satisfied": record.get("constraints_satisfied"),
                "delta_hv": record.get("delta_hv"),
                "archive_size": record.get("archive_size"),
                "archive_hv": record.get("archive_hv"),
                "archive_entered": record.get("archive_entered"),
                "iter_idx": record.get("iter_idx"),
                "orfs_status": record.get("status"),
            }
        )
    return rows


def _auc_over_index(points: Sequence[float]) -> float:
    if not points:
        return 0.0
    total = 0.0
    prev_x = 0.0
    prev_y = 0.0
    for idx, value in enumerate(points, start=1):
        x = float(idx)
        y = float(value)
        total += (x - prev_x) * (prev_y + y) * 0.5
        prev_x = x
        prev_y = y
    return total


def _auc_over_time(points: Sequence[tuple[float, float]]) -> float:
    if not points:
        return 0.0
    total = 0.0
    prev_t = 0.0
    prev_y = 0.0
    for timestamp, value in points:
        t = float(timestamp)
        y = float(value)
        total += (t - prev_t) * (prev_y + y) * 0.5
        prev_t = t
        prev_y = y
    return total


def export_summaries(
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
    output_dir.mkdir(parents=True, exist_ok=True)

    successful = [record for record in run_records if record.get("status") == "success"]
    clean = [record for record in run_records if record.get("clean_feasible")]
    objective_keys = list(getattr(archive, "objective_keys", ("power", "effective_clock_period", "area")))
    best_score_record = max(successful, key=lambda item: float(item.get("score", -1e9)), default=None)
    best_feasible_record = max(clean, key=lambda item: float(item.get("score", -1e9)), default=None)
    best_report_record = max(
        successful,
        key=lambda item: float(item.get("report_score", item.get("comparison_score", float("-inf")))),
        default=None,
    )
    best_feasible_report_record = max(
        clean,
        key=lambda item: float(item.get("report_score", item.get("comparison_score", float("-inf")))),
        default=None,
    )
    phase_results = _phase_results_rows(output_dir=output_dir, run_records=run_records)

    hv_series = [float(record.get("archive_hv") or 0.0) for record in run_records]
    hv_time_series = []
    for record in run_records:
        if record.get("elapsed_wall_s") is None:
            continue
        hv_time_series.append((float(record["elapsed_wall_s"]), float(record.get("archive_hv") or 0.0)))

    run_summary = {
        "exp_id": output_dir.name,
        "method_id": method_id,
        "benchmark_id": benchmark_id,
        "seed": seed,
        "objective_mode": "scalar_utility",
        "objective_input_mode": objective_profile.input_mode,
        "objective_raw_goal": objective_profile.raw_goal,
        "objective_constraints": objective_profile.constraints,
        "archive_objective_keys": objective_keys,
        "submitted_run_cap": submitted_run_cap,
        "total_full_runs": len(run_records),
        "total_submitted_runs": len(run_records),
        "total_skipped_runs": 0,
        "success_count": len(successful),
        "fail_count": sum(1 for record in run_records if record.get("status") == "fail"),
        "timeout_count": sum(1 for record in run_records if record.get("status") == "timeout"),
        "stop_reason": "submitted_run_cap" if len(run_records) >= submitted_run_cap else "terminated_early",
        "best_score": None
        if best_report_record is None
        else best_report_record.get("report_score", best_report_record.get("comparison_score")),
        "best_report_score": None
        if best_report_record is None
        else best_report_record.get("report_score", best_report_record.get("comparison_score")),
        "best_internal_score": None if best_score_record is None else best_score_record.get("score"),
        "best_feasible_score": None
        if best_feasible_report_record is None
        else best_feasible_report_record.get("report_score", best_feasible_report_record.get("comparison_score")),
        "best_feasible_report_score": None
        if best_feasible_report_record is None
        else best_feasible_report_record.get("report_score", best_feasible_report_record.get("comparison_score")),
        "best_feasible_internal_score": None if best_feasible_record is None else best_feasible_record.get("score"),
        "archive_hv": archive.hypervolume(),
        "archive_size": len(archive.records),
        "measured_attempts": archive.measured_attempts,
        "measured_clean_points": archive.measured_clean_points,
        "hv_scoring_anchor_mode": archive.anchor_mode,
        "hv_scoring_anchor_source": archive.anchor_source,
        "hv_scoring_anchors_frozen": getattr(archive, "anchors_frozen", True),
        "hv_scoring_ideal_point": dict(archive.ideal_point),
        "hv_scoring_reference_point": dict(archive.reference_point),
        "normalization_anchor_mode": archive.anchor_mode,
        "normalization_anchor_source": archive.anchor_source,
        "normalization_anchors_frozen": getattr(archive, "anchors_frozen", True),
        "normalization_ideal_point": dict(archive.ideal_point),
        "normalization_reference_point": dict(archive.reference_point),
        "hv_method_tag": "3d_exact",
        "elapsed_wall_s": elapsed_wall_s,
        "config_path": config_path,
        "objective": {
            "input_mode": objective_profile.input_mode,
            "weights": objective_profile.raw_weights or objective_profile.priorities,
            "constraints": objective_profile.constraints,
            "tradeoff_description": objective_profile.tradeoff_description,
            "references": objective_profile.references,
        },
        "baseline_metrics": dict(baseline_metrics or {}),
        "totals": {
            "submitted_run_cap": submitted_run_cap,
            "total_submitted_runs": len(run_records),
            "total_full_runs": len(run_records),
            "success_count": len(successful),
            "clean_feasible_count": len(clean),
            "best_score": None if best_score_record is None else best_score_record.get("score"),
            "best_report_score": None
            if best_report_record is None
            else best_report_record.get("report_score", best_report_record.get("comparison_score")),
            "best_comparison_score": None if best_score_record is None else best_score_record.get("comparison_score"),
            "best_success_raw_objective": None if best_score_record is None else best_score_record.get("raw_objective"),
            "best_feasible_score": None if best_feasible_record is None else best_feasible_record.get("score"),
            "best_feasible_comparison_score": None if best_feasible_record is None else best_feasible_record.get("comparison_score"),
            "best_feasible_raw_objective": None if best_feasible_record is None else best_feasible_record.get("raw_objective"),
            "elapsed_wall_s": elapsed_wall_s,
        },
        "best_run": None if best_score_record is None else dict(best_score_record),
        "best_feasible_run": None if best_feasible_record is None else dict(best_feasible_record),
        "runs": [dict(record) for record in run_records],
    }

    archive_summary = {
        "anchor_mode": archive.anchor_mode,
        "anchor_source": archive.anchor_source,
        "anchors_frozen": getattr(archive, "anchors_frozen", True),
        "objective_keys": objective_keys,
        "measured_attempts": archive.measured_attempts,
        "measured_clean_points": archive.measured_clean_points,
        "hv_method_tag": "3d_exact",
        "archive_size": len(archive.records),
        "archive_hv": archive.hypervolume(),
        "ideal_point": dict(archive.ideal_point),
        "reference_point": dict(archive.reference_point),
        "normalized_reference_point": dict(archive.normalized_reference_point),
        "hv_trajectory": [
            {
                "run_id": row.get("run_id"),
                "iter_idx": row.get("iter_idx"),
                "archive_hv": row.get("archive_hv"),
                "delta_hv": row.get("delta_hv"),
                "clean_feasible": row.get("clean_feasible"),
                "score": row.get("score"),
                "timestamp": row.get("timestamp"),
            }
            for row in phase_results
        ],
        "records": [
            {
                "run_id": record.run_id,
                "iter_idx": record.iter_idx,
                "config_hash": record.config_hash,
                "objectives": dict(record.objectives),
                "metrics": dict(record.metrics),
                "params": record.params,
                "metadata": dict(record.metadata),
            }
            for record in archive.records
        ],
    }

    external_summary = {
        "exp_id": output_dir.name,
        "method_id": method_id,
        "benchmark_id": benchmark_id,
        "seed": seed,
        "submitted_run_cap": submitted_run_cap,
        "total_full_runs": len(run_records),
        "total_submitted_runs": len(run_records),
        "best_score": None
        if best_report_record is None
        else best_report_record.get("report_score", best_report_record.get("comparison_score")),
        "best_report_score": None
        if best_report_record is None
        else best_report_record.get("report_score", best_report_record.get("comparison_score")),
        "best_internal_score": None if best_score_record is None else best_score_record.get("score"),
        "best_success_score": None if best_score_record is None else best_score_record.get("score"),
        "best_comparison_score": None if best_score_record is None else best_score_record.get("comparison_score"),
        "best_success_raw_objective": None if best_score_record is None else best_score_record.get("raw_objective"),
        "best_feasible_score": None if best_feasible_record is None else best_feasible_record.get("score"),
        "best_feasible_comparison_score": None if best_feasible_record is None else best_feasible_record.get("comparison_score"),
        "best_feasible_raw_objective": None if best_feasible_record is None else best_feasible_record.get("raw_objective"),
        "best_feasible_power": None if best_feasible_record is None else (best_feasible_record.get("metrics") or {}).get("power"),
        "best_feasible_clock": None if best_feasible_record is None else (best_feasible_record.get("metrics") or {}).get("effective_clock_period"),
        "best_feasible_area": None if best_feasible_record is None else (best_feasible_record.get("metrics") or {}).get("area"),
        "feasible_rate": (len(clean) / len(run_records)) if run_records else 0.0,
        "fail_rate": (sum(1 for record in run_records if record.get("status") == "fail") / len(run_records)) if run_records else 0.0,
        "timeout_rate": (sum(1 for record in run_records if record.get("status") == "timeout") / len(run_records)) if run_records else 0.0,
        "final_clean_feasible_hv": archive.hypervolume(),
        "archive_hv": archive.hypervolume(),
        "archive_size": len(archive.records),
        "measured_attempts": archive.measured_attempts,
        "measured_clean_points": archive.measured_clean_points,
        "auc_hv_executed": _auc_over_index(hv_series),
        "auc_hv_wallclock": _auc_over_time(hv_time_series),
        "clean_feasible_nd_count": len(archive.records),
        "goal_satisfaction_rate": (sum(1 for record in run_records if record.get("constraints_satisfied")) / len(run_records)) if run_records else 0.0,
        "elapsed_wall_s": elapsed_wall_s,
    }

    phase_payload = {
        "finish_history": phase_results,
        "node_tree": {
            "tree_type": "orfs_benchmark_stub",
            "method_id": method_id,
            "benchmark_contract": "pilot_aligned_orfs_llm_only",
        },
    }

    _write_json(output_dir / "phase_results.json", phase_payload)
    _write_json(output_dir / "mcts_tree.json", phase_payload["node_tree"])
    _write_json(output_dir / "run_summary.json", run_summary)
    _write_json(output_dir / "archive_summary.json", archive_summary)
    _write_json(output_dir / "external_summary.json", external_summary)

    return external_summary
