from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from search.archive import CleanFeasibleParetoArchive
from search.objectives import ObjectiveProfile


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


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
    prompt_profile: str,
    algorithm: str | None = None,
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
    best_score_record = max(run_records, key=lambda item: float(item.get("score", -1e9)), default=None)
    best_feasible_record = max(clean, key=lambda item: float(item.get("score", -1e9)), default=None)

    hv_series = [float(record.get("archive_hv") or 0.0) for record in run_records]
    hv_time_series = []
    for record in run_records:
        if record.get("elapsed_wall_s") is None:
            continue
        hv_time_series.append((float(record["elapsed_wall_s"]), float(record.get("archive_hv") or 0.0)))

    run_summary = {
        "method_id": method_id,
        "benchmark_id": benchmark_id,
        "prompt_profile": prompt_profile,
        "algorithm": algorithm,
        "seed": seed,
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
            "elapsed_wall_s": elapsed_wall_s,
        },
        "best_run": None if best_score_record is None else dict(best_score_record),
        "best_feasible_run": None if best_feasible_record is None else dict(best_feasible_record),
        "runs": [dict(record) for record in run_records],
    }

    archive_summary = {
        "archive_size": len(archive.records),
        "archive_hv": archive.hypervolume(),
        "ideal_point": dict(archive.ideal_point),
        "reference_point": dict(archive.reference_point),
        "normalized_reference_point": dict(archive.normalized_reference_point),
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
        "prompt_profile": prompt_profile,
        "algorithm": algorithm,
        "seed": seed,
        "submitted_run_cap": submitted_run_cap,
        "total_full_runs": len(run_records),
        "total_submitted_runs": len(run_records),
        "best_feasible_score": None if best_feasible_record is None else best_feasible_record.get("score"),
        "best_feasible_power": None if best_feasible_record is None else (best_feasible_record.get("metrics") or {}).get("power"),
        "best_feasible_clock": None if best_feasible_record is None else (best_feasible_record.get("metrics") or {}).get("effective_clock_period"),
        "best_feasible_area": None if best_feasible_record is None else (best_feasible_record.get("metrics") or {}).get("area"),
        "feasible_rate": (len(clean) / len(run_records)) if run_records else 0.0,
        "fail_rate": (sum(1 for record in run_records if record.get("status") == "fail") / len(run_records)) if run_records else 0.0,
        "timeout_rate": (sum(1 for record in run_records if record.get("status") == "timeout") / len(run_records)) if run_records else 0.0,
        "final_clean_feasible_hv": archive.hypervolume(),
        "auc_hv_executed": _auc_over_index(hv_series),
        "auc_hv_wallclock": _auc_over_time(hv_time_series),
        "clean_feasible_nd_count": len(archive.records),
        "goal_satisfaction_rate": (sum(1 for record in run_records if record.get("constraints_satisfied")) / len(run_records)) if run_records else 0.0,
        "elapsed_wall_s": elapsed_wall_s,
    }

    _write_json(output_dir / "run_summary.json", run_summary)
    _write_json(output_dir / "archive_summary.json", archive_summary)
    _write_json(output_dir / "external_summary.json", external_summary)

    return external_summary
