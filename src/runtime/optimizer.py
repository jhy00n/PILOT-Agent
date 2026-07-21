from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from utils.config import (
    clone_phase_params,
    resolve_ablation_feasibility_gate_enabled,
    resolve_ablation_feasibility_gate_min_p_feas,
    resolve_ablation_feasibility_gate_warmup_runs,
    resolve_ablation_logging_context,
    resolve_ablation_search_mode,
    resolve_ablation_surrogate_screening_enabled,
    resolve_ablation_tree_policy_mode,
)
from utils.cache import JsonPhaseCache, NoOpPhaseCache, get_config_hash
from utils.orfs import ORFSInterface
from utils.runner import IncrementalRunner
from llm.generator import GeneratorAgent
from search.flat import FlatLLMSearch
from search.greedy_tree import NoSearchMCTS
from search.mcts import MCTS
from search.normalization import robust_normalize_scalar
from search.objectives import (
    ObjectiveProfile,
    calculate_score,
    calculate_weighted_improvement_score,
)
from search.tree import TreeNode
from surrogate.anchor_box import EmpiricalHvAnchorBox
from surrogate.archive import CleanFeasibleParetoArchive
from surrogate.hv_metrics import normalize_expected_delta_hv_score
from surrogate.model import SurrogateModel
from surrogate.policy import SurrogateDecision, SurrogatePolicy, resolve_selection_eval_config
from surrogate.triage import (
    compute_delta_hv_samples,
    compute_delta_hv_mean,
    coverage_score_from_archive,
    expected_delta_hv_from_samples,
    uncertainty_score_from_hv_gain,
)
from surrogate.utils import prediction_satisfies_constraints
from utils.events import (
    BatchMetricsEvent,
    ExperimentEventLogger,
    IterMetricsEvent,
    LeafSelectedEvent,
    OrfsRunEvent,
    RunCompletedEvent,
    RunStartedEvent,
    ScoreEvent,
    SurrogatePredEvent,
    TimingEvent,
    default_meta,
)
from utils.logging import setup_logging
from utils.tracing import drop_self, summarize_candidate_choice, summarize_orfs_result, weave
from utils.wandb_logger import WandbLogger

logger = logging.getLogger(__name__)


@weave.op(name="scoring.compute_reward", postprocess_inputs=drop_self)
def _compute_reward(metrics: Dict[str, Any], objective_profile: ObjectiveProfile) -> float:
    return calculate_score(metrics, objective_profile)


def _compute_success_score(metrics: Dict[str, Any], objective_profile: ObjectiveProfile) -> float:
    return calculate_weighted_improvement_score(metrics, objective_profile)


def _safe_float(value: Any) -> Optional[float]:
    try:
        cast = float(value)
    except (TypeError, ValueError):
        return None
    return cast


def _score_quantiles(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"p25": None, "p50": None, "p75": None}
    ordered = sorted(float(value) for value in values)

    def _pick(q: float) -> float:
        idx = int(round((len(ordered) - 1) * q))
        return ordered[idx]

    return {"p25": _pick(0.25), "p50": _pick(0.50), "p75": _pick(0.75)}


def _bucket_label(value: Optional[float], edges: Sequence[float]) -> str:
    if value is None:
        return "unknown"
    for start, end in zip(edges[:-1], edges[1:]):
        if value < end or end == edges[-1]:
            start_label = f"{start:.2f}" if start != float("-inf") else "-inf"
            end_label = f"{end:.2f}" if end != float("inf") else "inf"
            return f"[{start_label},{end_label})"
    return "unknown"


def _mean_or_none(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def _reward_decomposition(
    metrics: Optional[Mapping[str, Any]],
    objective_profile: ObjectiveProfile,
    *,
    execution_status: str,
    faulty_phase: Optional[str],
) -> Dict[str, Any]:
    drv_raw = None if not metrics else metrics.get("drc", metrics.get("drv"))
    drv_count = _safe_float(drv_raw)
    drv_count = float(drv_count or 0.0)
    drv_divisor = 1.0 + 0.5 * drv_count
    per_metric: Dict[str, Dict[str, Any]] = {}
    raw_score = 0.0
    constraint_flags: Dict[str, Dict[str, bool]] = {}

    for metric in ("power", "timing", "area"):
        priority = float(objective_profile.priorities.get(metric, 0.0))
        reference = _safe_float(objective_profile.references.get(metric))
        actual = _safe_float(None if not metrics else metrics.get(metric))
        improvement = None
        weighted_base = None
        max_penalty = 0.0
        min_penalty = 0.0
        if priority and reference is not None and actual is not None:
            if abs(reference) < 1e-9:
                improvement = 0.0 if abs(actual) < 1e-9 else -1.0
            else:
                improvement = (reference - actual) / reference
            weighted_base = priority * improvement
            raw_score += weighted_base
        constraint = objective_profile.constraints.get(metric, {})
        violates_max = False
        violates_min = False
        if actual is not None and "max" in constraint:
            constraint_max = float(constraint["max"])
            violates_max = actual > constraint_max
            if violates_max:
                max_penalty = 10.0 * ((actual - constraint_max) / constraint_max)
                raw_score -= max_penalty
        if actual is not None and "min" in constraint:
            constraint_min = float(constraint["min"])
            violates_min = actual < constraint_min
            if violates_min:
                min_penalty = 10.0 * ((constraint_min - actual) / constraint_min)
                raw_score -= min_penalty
        constraint_flags[metric] = {
            "violates_max": violates_max,
            "violates_min": violates_min,
        }
        per_metric[metric] = {
            "priority": priority,
            "reference": reference,
            "actual": actual,
            "improvement": improvement,
            "weighted_contribution": weighted_base,
            "max_penalty": max_penalty,
            "min_penalty": min_penalty,
            "post_penalty_contribution": (
                None
                if weighted_base is None
                else weighted_base - max_penalty - min_penalty
            ),
        }

    drv_penalty = 0.0
    violates_drv = False
    drv_constraint = objective_profile.constraints.get("drv", {})
    if "max" in drv_constraint and drv_count > float(drv_constraint["max"]):
        violates_drv = True
        drv_penalty = 10.0 * (drv_count - float(drv_constraint["max"]))
        raw_score -= drv_penalty

    final_score = raw_score / drv_divisor if metrics else None
    return {
        "execution_status": execution_status,
        "faulty_phase": faulty_phase,
        "raw_score": raw_score if metrics else None,
        "final_score": final_score,
        "drv_count": drv_count,
        "drv_divisor": drv_divisor,
        "drv_penalty": drv_penalty,
        "constraint_violations": {
            **constraint_flags,
            "drv": {"violates_max": violates_drv, "violates_min": False},
        },
        "per_metric": per_metric,
    }


def _surrogate_logging_context(
    policy: SurrogatePolicy,
    normalization_context: Mapping[str, Any] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    selection_eval_cfg = dict((config or {}).get("selection_eval", {}) or {})
    mcts_cfg = dict((config or {}).get("mcts", {}) or {})
    optimizer_cfg = dict((config or {}).get("optimizer", {}) or {})
    epsilon_cfg = dict(optimizer_cfg.get("epsilon_exploration", {}) or {})
    payload: Dict[str, Any] = {
        "triage_posterior_samples": int(policy.config.posterior_samples),
        "triage_lambda_cov_audit": float(policy.config.lambda_cov_audit),
        "triage_delta_hv_normalizer": str(policy.config.delta_hv_normalizer),
        "triage_coverage_mode": str(policy.config.coverage_mode),
        "triage_uncertainty_mode": str(policy.config.uncertainty_mode),
        "surrogate_posterior_samples": int(policy.config.posterior_samples),
        "surrogate_lambda_cov_audit": float(policy.config.lambda_cov_audit),
        "surrogate_selection_score_lambda_cov": float(selection_eval_cfg.get("selection_score_lambda_cov", 0.10)),
        "surrogate_acquisition_lambda_cov": float(
            selection_eval_cfg.get(
                "acquisition_lambda_cov",
                selection_eval_cfg.get("selection_score_lambda_cov", 1.0),
            )
        ),
        "surrogate_duplicate_penalty_weight": float(selection_eval_cfg.get("duplicate_penalty_weight", 0.15)),
        "surrogate_duplicate_penalty_radius": float(selection_eval_cfg.get("duplicate_penalty_radius", 0.10)),
        "surrogate_use_direct_archive_head": bool(selection_eval_cfg.get("use_direct_archive_head", True)),
        "mcts_use_hv_core_frontier_memory": bool(mcts_cfg.get("use_hv_core_frontier_memory", False)),
        "mcts_use_archive_return_for_q": bool(mcts_cfg.get("use_archive_return_for_q", True)),
        "mcts_archive_reward_mode": str(mcts_cfg.get("archive_reward_mode", "log1p_delta_hv")),
        "mcts_frontier_rave_equivalence_k": float(mcts_cfg.get("frontier_rave_equivalence_k", 4.0)),
        "mcts_frontier_blend_mode": str(mcts_cfg.get("frontier_blend_mode", "rave")),
        "mcts_occupancy_regularizer_weight": float(mcts_cfg.get("occupancy_regularizer_weight", 0.0)),
        "mcts_occupancy_smoothing_tau": float(mcts_cfg.get("occupancy_smoothing_tau", 1.0)),
        "optimizer_batch_dispersion_weight": float(optimizer_cfg.get("batch_dispersion_weight", 0.0)),
        "optimizer_epsilon_exploration_enabled": bool(epsilon_cfg.get("enabled", False)),
        "optimizer_epsilon_exploration_mode": _resolve_epsilon_exploration_mode(epsilon_cfg),
        "optimizer_epsilon_exploration_initial_fraction": float(epsilon_cfg.get("initial_fraction", 0.0) or 0.0),
        "optimizer_epsilon_exploration_min_fraction": float(epsilon_cfg.get("min_fraction", 0.0) or 0.0),
        "optimizer_epsilon_exploration_clock_band_width": float(epsilon_cfg.get("clock_band_width", 0.0) or 0.0),
        "optimizer_epsilon_exploration_objective_cell_width": float(
            epsilon_cfg.get("objective_cell_width", 0.0) or 0.0
        ),
        "optimizer_epsilon_exploration_max_explore_slots_per_batch": int(
            epsilon_cfg.get("max_explore_slots_per_batch", 0) or 0
        ),
    }
    return payload


def _normalization_logging_context(anchor_box: EmpiricalHvAnchorBox) -> Dict[str, Any]:
    snapshot = anchor_box.snapshot()
    return {
        "normalization_anchor_mode": str(snapshot["hv_anchor_mode"]),
        "normalization_anchor_source": str(snapshot["anchor_source"]),
        "normalization_anchors_frozen": bool(snapshot["frozen"]),
        "normalization_anchor_quantile_lo": float(anchor_box.anchor_quantile_lo),
        "normalization_anchor_quantile_hi": float(anchor_box.anchor_quantile_hi),
        "normalization_alpha_better": float(anchor_box.alpha_better),
        "normalization_alpha_worse": float(anchor_box.alpha_worse),
        "normalization_min_rel_span": float(anchor_box.min_rel_span),
        "normalization_min_abs_span": float(anchor_box.min_abs_span),
        "normalization_freeze_after_real_runs": int(anchor_box.freeze_after_real_runs),
        "normalization_anchor_freeze_strict": bool(anchor_box.anchor_freeze_strict),
        "normalization_anchor_drift_tol": float(anchor_box.anchor_drift_tol),
        "normalization_clip_normalized_to_box": bool(anchor_box.clip_normalized_to_box),
        "normalization_normalized_ideal_value": float(anchor_box.normalized_ideal_value),
        "normalization_normalized_reference_value": float(anchor_box.normalized_reference_value),
        "normalization_ideal_point": dict(snapshot["ideal_point"]),
        "normalization_reference_point": dict(snapshot["reference_point"]),
    }


def _ablation_logging_context(config: Mapping[str, Any]) -> Dict[str, Any]:
    return resolve_ablation_logging_context(config)


def _summarize_calibration(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    feasibility_edges = [0.0, 0.2, 0.4, 0.6, 0.8, float("inf")]
    score_edges = [float("-inf"), -0.10, 0.0, 0.05, 0.10, 0.20, float("inf")]
    triage_score_edges = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, float("inf")]
    feasibility_summary: Dict[str, Dict[str, Any]] = {}
    score_summary: Dict[str, Dict[str, Any]] = {}
    audit_reason_summary: Dict[str, Dict[str, Any]] = {}
    decision_summary: Dict[str, Dict[str, Any]] = {}
    audit_score_summary: Dict[str, Dict[str, Any]] = {}

    for record in records:
        feasibility_bucket = _bucket_label(_safe_float(record.get("feasibility_prob")), feasibility_edges)
        score_bucket = _bucket_label(_safe_float(record.get("pred_score")), score_edges)

        for bucket_name, summary in (
            (feasibility_bucket, feasibility_summary),
            (score_bucket, score_summary),
        ):
            bucket = summary.setdefault(
                bucket_name,
                {
                    "count": 0,
                    "successes": 0,
                    "clean": 0,
                    "scores": [],
                },
            )
            bucket["count"] += 1
            bucket["successes"] += 1 if record.get("actual_success") else 0
            bucket["clean"] += 1 if record.get("actual_clean") else 0
            if record.get("actual_final_score") is not None:
                bucket["scores"].append(float(record["actual_final_score"]))

        decision = str(record.get("decision_label") or "unknown")
        decision_bucket = decision_summary.setdefault(
            decision,
            {
                "count": 0,
                "successes": 0,
                "clean": 0,
                "archive_entered": 0,
                "scores": [],
                "delta_hv": [],
            },
        )
        decision_bucket["count"] += 1
        decision_bucket["successes"] += 1 if record.get("actual_success") else 0
        decision_bucket["clean"] += 1 if record.get("actual_clean") else 0
        decision_bucket["archive_entered"] += 1 if record.get("actual_archive_entered") else 0
        if record.get("actual_final_score") is not None:
            decision_bucket["scores"].append(float(record["actual_final_score"]))
        if record.get("actual_delta_hv") is not None:
            decision_bucket["delta_hv"].append(float(record["actual_delta_hv"]))

        audit_score_bucket = _bucket_label(_safe_float(record.get("audit_score")), triage_score_edges)
        audit_bucket = audit_score_summary.setdefault(
            audit_score_bucket,
            {
                "count": 0,
                "successes": 0,
                "clean": 0,
                "archive_entered": 0,
                "scores": [],
                "delta_hv": [],
            },
        )
        audit_bucket["count"] += 1
        audit_bucket["successes"] += 1 if record.get("actual_success") else 0
        audit_bucket["clean"] += 1 if record.get("actual_clean") else 0
        audit_bucket["archive_entered"] += 1 if record.get("actual_archive_entered") else 0
        if record.get("actual_final_score") is not None:
            audit_bucket["scores"].append(float(record["actual_final_score"]))
        if record.get("actual_delta_hv") is not None:
            audit_bucket["delta_hv"].append(float(record["actual_delta_hv"]))

        if record.get("decision_label") == "audit":
            reason = str(record.get("decision_reason") or "unknown")
            bucket = audit_reason_summary.setdefault(
                reason,
                {
                    "count": 0,
                    "successes": 0,
                    "clean": 0,
                    "scores": [],
                },
            )
            bucket["count"] += 1
            bucket["successes"] += 1 if record.get("actual_success") else 0
            bucket["clean"] += 1 if record.get("actual_clean") else 0
            if record.get("actual_final_score") is not None:
                bucket["scores"].append(float(record["actual_final_score"]))

    def _finalize(summary: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        finalized: Dict[str, Dict[str, Any]] = {}
        for bucket, payload in summary.items():
            count = int(payload["count"])
            finalized[bucket] = {
                "count": count,
                "success_rate": (payload["successes"] / count) if count else None,
                "clean_rate": (payload["clean"] / count) if count else None,
                "mean_final_score": _mean_or_none(payload["scores"]),
                "archive_enter_rate": (payload.get("archive_entered", 0) / count) if count else None,
                "mean_delta_hv": _mean_or_none(payload.get("delta_hv", [])),
            }
        return finalized

    return {
        "feasibility_buckets": _finalize(feasibility_summary),
        "pred_score_buckets": _finalize(score_summary),
        "decision_yield": _finalize(decision_summary),
        "audit_score_buckets": _finalize(audit_score_summary),
        "audit_reason_yield": _finalize(audit_reason_summary),
    }


def _tree_phase_summary(root: TreeNode) -> Dict[str, Dict[str, float | int | None]]:
    phase_nodes: Dict[int, List[TreeNode]] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        phase_nodes.setdefault(node.phase_idx, []).append(node)
        stack.extend(node.children)

    summary: Dict[str, Dict[str, float | int | None]] = {}
    for phase_idx, nodes in sorted(phase_nodes.items()):
        q_values = [float(node.Q_real) for node in nodes]
        summary[str(phase_idx)] = {
            "visits": int(sum(node.visits for node in nodes)),
            "n_real": int(sum(node.n_trials for node in nodes)),
            "mean_Q_real": _mean_or_none(q_values),
            "node_count": len(nodes),
        }
    return summary


def _build_empirical_anchor_box(
    config: Dict[str, Any],
    baseline_metrics: Optional[Dict[str, Optional[float]]],
    objective_keys: Sequence[str],
) -> EmpiricalHvAnchorBox:
    if not baseline_metrics:
        raise ValueError("Empirical normalization anchors require baseline metrics.")
    return EmpiricalHvAnchorBox.from_config(
        baseline_metrics=baseline_metrics,
        normalization_config=config.get("normalization", {}) or {},
        objective_keys=objective_keys,
    )


def _build_hv_scoring_anchor_box(
    config: Dict[str, Any],
    baseline_metrics: Optional[Dict[str, Optional[float]]],
    objective_keys: Sequence[str],
) -> EmpiricalHvAnchorBox:
    if not baseline_metrics:
        raise ValueError("Fixed HV scoring anchors require baseline metrics.")

    normalization_cfg = dict(config.get("normalization", {}) or {})
    scoring_mode = str(normalization_cfg.get("hv_scoring_anchor_mode", "baseline_scaled")).lower()
    scoring_cfg = dict(normalization_cfg)
    scoring_cfg["hv_anchor_mode"] = scoring_mode
    return EmpiricalHvAnchorBox.from_config(
        baseline_metrics=baseline_metrics,
        normalization_config=scoring_cfg,
        objective_keys=objective_keys,
    )


def _recompute_finish_history_with_frozen_anchors(
    finish_history: Sequence[Mapping[str, Any]],
    *,
    anchor_box: EmpiricalHvAnchorBox,
    objective_keys: Sequence[str],
) -> Tuple[List[Dict[str, Any]], CleanFeasibleParetoArchive]:
    replay_archive = CleanFeasibleParetoArchive(objective_keys=tuple(objective_keys))
    snapshot = anchor_box.snapshot()
    replay_archive.set_anchor_metadata(
        ideal_point=snapshot["ideal_point"],
        reference_point=snapshot["reference_point"],
        anchor_mode=str(snapshot["hv_anchor_mode"]),
        anchor_source=str(snapshot["anchor_source"]),
        anchors_frozen=bool(snapshot["frozen"]),
    )

    replayed_history: List[Dict[str, Any]] = []
    for row in sorted((dict(entry) for entry in finish_history), key=lambda entry: entry.get("timestamp", "")):
        metrics = row.get("metrics")
        clean_feasible = bool(row.get("clean_feasible"))
        if isinstance(metrics, Mapping) and clean_feasible:
            projection = anchor_box.normalize_point(metrics)
            insert = replay_archive.add_measured(
                metrics=metrics,
                normalized_objectives=None if projection is None else projection["normalized_point"],
                success=True,
                clean=True,
                config_hash=str(row.get("run_id", "replay")),
                iter_idx=int(row.get("iter_idx", -1)),
                run_id=str(row.get("run_id", "replay")),
                params=row.get("params"),
                metadata={
                    "reference_box_violation_rate": (
                        None if projection is None else projection["reference_box_violation_rate"]
                    ),
                },
            )
            row["delta_hv"] = float(insert.get("delta_hv", 0.0) or 0.0)
            row["archive_hv"] = float(insert.get("archive_hv", replay_archive.hypervolume()) or 0.0)
            row["archive_size"] = int(insert.get("archive_size", len(replay_archive.records)) or 0)
            row["archive_inserted"] = bool(insert.get("inserted", False))
        else:
            row["delta_hv"] = 0.0
            row["archive_hv"] = replay_archive.hypervolume()
            row["archive_size"] = len(replay_archive.records)
        replayed_history.append(row)
    return replayed_history, replay_archive


def _normalize_relative_uncertainty(
    sigma_obj: Sequence[float] | None,
    ideal_point: Mapping[str, float] | None,
    reference_point: Mapping[str, float] | None,
) -> Tuple[float, str]:
    if not sigma_obj:
        return 0.0, "raw_sigma_mean"

    metric_keys = ("power", "effective_clock_period", "area")
    normalized_terms: List[float] = []
    for index, metric_key in enumerate(metric_keys):
        sigma_value = _safe_float(sigma_obj[index] if index < len(sigma_obj) else None)
        ideal_value = _safe_float(None if ideal_point is None else ideal_point.get(metric_key))
        reference_value = _safe_float(None if reference_point is None else reference_point.get(metric_key))
        if sigma_value is None or ideal_value is None or reference_value is None:
            continue
        span = abs(reference_value - ideal_value)
        if span <= 1e-9:
            continue
        normalized_terms.append(abs(sigma_value) / span)

    if normalized_terms:
        return float(sum(normalized_terms) / len(normalized_terms)), "normalized_anchor_span"

    raw_uncertainty = sum(abs(float(value)) for value in sigma_obj) / max(1, len(sigma_obj))
    return float(raw_uncertainty), "raw_sigma_mean"


def _normalize_policy_score(
    pred_score: float,
    successful_scores: Sequence[float],
    *,
    epsilon: float,
    window: int,
) -> Tuple[float, str]:
    references = [float(score) for score in successful_scores[-max(1, window) :]]
    if not references:
        return robust_normalize_scalar(pred_score, [], epsilon=epsilon, fallback_scale=1.0), "normalized_success_fallback"

    fallback_scale = max(1.0, max(abs(score) for score in references))
    return (
        robust_normalize_scalar(
            pred_score,
            references,
            epsilon=epsilon,
            fallback_scale=fallback_scale,
        ),
        "normalized_success_iqr",
    )


def _config_novelty(
    candidate: Dict[int, Dict[str, Any]],
    references: Sequence[Dict[int, Dict[str, Any]]],
) -> float:
    if not references:
        return 1.0
    keys: set[Tuple[int, str]] = set()
    for phase, phase_params in candidate.items():
        for key in phase_params.keys():
            keys.add((phase, key))
    for ref in references:
        for phase, phase_params in ref.items():
            for key in phase_params.keys():
                keys.add((phase, key))
    if not keys:
        return 0.0
    scores: List[float] = []
    for ref in references:
        changed = 0.0
        for phase, key in keys:
            if ref.get(phase, {}).get(key) != candidate.get(phase, {}).get(key):
                changed += 1.0
        scores.append(changed / len(keys))
    return float(sum(scores) / len(scores))


def _predict_full_to_metrics(pred_full: Dict[str, Any]) -> Dict[str, float]:
    mu_obj = pred_full.get("mu_obj") or [0.0, 0.0, 0.0]
    return {
        "power": float(mu_obj[0]),
        "effective_clock_period": float(mu_obj[1]),
        "timing": float(mu_obj[1]),
        "area": float(mu_obj[2]),
    }


def _objective_keys_for_archive(objective_profile: ObjectiveProfile) -> Tuple[str, ...]:
    del objective_profile
    return ("power", "effective_clock_period", "area")


def _objective_priority_key(objective_key: str) -> str:
    return "timing" if objective_key == "effective_clock_period" else objective_key


def _objective_metric_weights(
    objective_profile: ObjectiveProfile | None,
    *,
    objective_keys: Sequence[str],
) -> Dict[str, float]:
    raw_weights: Dict[str, float] = {}
    for objective_key in objective_keys:
        priority_key = _objective_priority_key(objective_key)
        if objective_profile is None:
            raw_weights[objective_key] = 0.0
            continue
        raw_weights[objective_key] = max(0.0, float(objective_profile.priorities.get(priority_key, 0.0) or 0.0))
    total = sum(raw_weights.values())
    if total <= 0.0:
        uniform_weight = 1.0 / float(max(1, len(objective_keys)))
        return {objective_key: uniform_weight for objective_key in objective_keys}
    return {
        objective_key: (raw_weights[objective_key] / total)
        for objective_key in objective_keys
    }


def _weighted_objective_point(
    point: Mapping[str, Any] | None,
    *,
    objective_weights: Mapping[str, float],
    objective_keys: Sequence[str],
) -> Optional[Dict[str, float]]:
    if not isinstance(point, Mapping):
        return None
    weighted: Dict[str, float] = {}
    for objective_key in objective_keys:
        value = _safe_float(point.get(objective_key))
        if value is None or not math.isfinite(value):
            return None
        weight = max(0.0, float(objective_weights.get(objective_key, 0.0) or 0.0))
        weighted[objective_key] = math.sqrt(weight) * value
    return weighted


def _weighted_objective_points(
    points: Sequence[Mapping[str, Any]],
    *,
    objective_weights: Mapping[str, float],
    objective_keys: Sequence[str],
) -> List[Dict[str, float]]:
    weighted_points: List[Dict[str, float]] = []
    for point in points:
        weighted_point = _weighted_objective_point(
            point,
            objective_weights=objective_weights,
            objective_keys=objective_keys,
        )
        if weighted_point is not None:
            weighted_points.append(weighted_point)
    return weighted_points


def _weighted_objective_distance(
    lhs: Mapping[str, Any] | None,
    rhs: Mapping[str, Any] | None,
    *,
    objective_keys: Sequence[str],
) -> Optional[float]:
    if not isinstance(lhs, Mapping) or not isinstance(rhs, Mapping):
        return None
    total = 0.0
    for objective_key in objective_keys:
        lhs_value = _safe_float(lhs.get(objective_key))
        rhs_value = _safe_float(rhs.get(objective_key))
        if lhs_value is None or rhs_value is None:
            return None
        total += (lhs_value - rhs_value) ** 2
    return math.sqrt(total)


def _duplicate_penalty_from_reserved(
    weighted_point: Mapping[str, Any] | None,
    reserved_weighted_points: Sequence[Mapping[str, Any]],
    *,
    radius: float,
    objective_keys: Sequence[str],
) -> float:
    if not reserved_weighted_points:
        return 0.0
    safe_radius = max(float(radius), 1.0e-12)
    nearest_distance: Optional[float] = None
    for reserved_point in reserved_weighted_points:
        distance = _weighted_objective_distance(
            weighted_point,
            reserved_point,
            objective_keys=objective_keys,
        )
        if distance is None:
            continue
        if nearest_distance is None or distance < nearest_distance:
            nearest_distance = distance
    if nearest_distance is None:
        return 0.0
    return float(math.exp(-((nearest_distance / safe_radius) ** 2)))


def _surrogate_posterior_samples(
    pred_full: Mapping[str, Any],
    *,
    limit: int,
) -> List[Dict[str, float]]:
    raw_samples = pred_full.get("samples")
    if isinstance(raw_samples, list) and raw_samples:
        observed: List[Dict[str, float]] = []
        for sample in raw_samples[: max(1, int(limit))]:
            if not isinstance(sample, (list, tuple)) or len(sample) < 3:
                continue
            observed.append(
                {
                    "power": float(sample[0]),
                    "effective_clock_period": float(sample[1]),
                    "area": float(sample[2]),
                }
            )
        if observed:
            return observed

    mu_obj = pred_full.get("mu_obj") or [0.0, 0.0, 0.0]
    return [
        {
            "power": float(mu_obj[0]),
            "effective_clock_period": float(mu_obj[1]),
            "area": float(mu_obj[2]),
        }
    ]


def _surrogate_feasible_mask(
    pred_full: Mapping[str, Any],
    posterior_samples: Sequence[Mapping[str, float]],
    *,
    objective_profile: ObjectiveProfile | None = None,
) -> List[bool] | None:
    raw_mask = pred_full.get("feasible_samples")
    has_raw_mask = isinstance(raw_mask, list) and bool(raw_mask)
    constraints = (objective_profile.constraints or {}) if objective_profile is not None else {}
    if not has_raw_mask and not constraints:
        return None

    feasible_mask: List[bool] = []
    for index, sample in enumerate(posterior_samples):
        sample_feasible = True
        if has_raw_mask and index < len(raw_mask):
            sample_feasible = bool(raw_mask[index])
        if constraints:
            sample_metrics = {
                "power": float(sample["power"]),
                "effective_clock_period": float(sample["effective_clock_period"]),
                "timing": float(sample["effective_clock_period"]),
                "area": float(sample["area"]),
            }
            sample_feasible = sample_feasible and prediction_satisfies_constraints(
                sample_metrics,
                objective_profile,  # type: ignore[arg-type]
                margin=0.0,
            )
        feasible_mask.append(bool(sample_feasible))
    return feasible_mask


def _compute_hv_shadow_terms(
    pred_full: Mapping[str, Any],
    *,
    anchor_box: Any,
    archive_points: Sequence[Mapping[str, float]],
    pending_archive_points: Optional[Sequence[Mapping[str, float]]] = None,
    reference_point: Mapping[str, float],
    triage_cfg: Mapping[str, Any],
    objective_keys: Sequence[str],
    objective_profile: ObjectiveProfile | None = None,
    expected_delta_hv_history: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    posterior_samples = _surrogate_posterior_samples(
        pred_full,
        limit=int(triage_cfg.get("posterior_samples", 32)),
    )
    feasible_mask = _surrogate_feasible_mask(
        pred_full,
        posterior_samples,
        objective_profile=objective_profile,
    )
    normalized_samples: List[Dict[str, float]] = []
    aligned_feasible_mask: List[bool] = []
    sample_violation_rates: List[float] = []
    for index, sample in enumerate(posterior_samples):
        projection = anchor_box.normalize_point(sample, clip_to_box=False)
        if projection is None:
            continue
        normalized_samples.append(dict(projection["normalized_point"]))
        if feasible_mask is not None and index < len(feasible_mask):
            aligned_feasible_mask.append(bool(feasible_mask[index]))
        sample_violation_rates.append(float(projection.get("reference_box_violation_rate", 0.0) or 0.0))

    if not normalized_samples:
        return {
            "expected_delta_hv_raw": 0.0,
            "expected_delta_hv_score": 0.0,
            "hv_gain_sigma": 0.0,
            "audit_uncertainty_score": 0.0,
            "audit_uncertainty_method": "hv_gain_sigma",
            "posterior_sample_count": 0,
            "feasible_sample_fraction": 0.0,
            "positive_hv_sample_fraction": 0.0,
            "mean_sample_reference_box_violation_rate": 0.0,
        }

    shadow_archive_points = list(archive_points) + [dict(point) for point in (pending_archive_points or [])]
    expected_terms = expected_delta_hv_from_samples(
        normalized_samples,
        shadow_archive_points,
        reference_point,
        triage_cfg,
        history=list(expected_delta_hv_history or []),
        feasible_mask=aligned_feasible_mask if feasible_mask is not None else None,
        objective_keys=objective_keys,
    )
    uncertainty_terms = uncertainty_score_from_hv_gain(
        normalized_samples,
        shadow_archive_points,
        reference_point,
        triage_cfg,
        feasible_mask=aligned_feasible_mask if feasible_mask is not None else None,
        objective_keys=objective_keys,
    )
    delta_hv_samples = compute_delta_hv_samples(
        archive_points=shadow_archive_points,
        posterior_samples=normalized_samples,
        reference_point=reference_point,
        feasible_mask=aligned_feasible_mask if feasible_mask is not None else None,
        objective_keys=objective_keys,
        infeasible_sample_delta_hv_zero=bool(triage_cfg.get("infeasible_sample_delta_hv_zero", True)),
    )
    feasible_sample_fraction = (
        float(sum(1 for value in aligned_feasible_mask if value) / len(aligned_feasible_mask))
        if feasible_mask is not None and aligned_feasible_mask
        else 1.0
    )
    positive_hv_sample_fraction = (
        float(sum(1 for value in delta_hv_samples if float(value) > 1.0e-12) / len(delta_hv_samples))
        if delta_hv_samples
        else 0.0
    )
    mean_sample_reference_box_violation_rate = (
        float(sum(sample_violation_rates) / len(sample_violation_rates))
        if sample_violation_rates
        else 0.0
    )
    return {
        "expected_delta_hv_raw": float(expected_terms["expected_delta_hv_raw"]),
        "expected_delta_hv_score": float(expected_terms["expected_delta_hv_score"]),
        "hv_gain_sigma": float(uncertainty_terms["delta_hv_sigma"]),
        "audit_uncertainty_score": float(uncertainty_terms["uncertainty_score"]),
        "audit_uncertainty_method": "hv_gain_sigma",
        "posterior_sample_count": len(normalized_samples),
        "feasible_sample_fraction": feasible_sample_fraction,
        "positive_hv_sample_fraction": positive_hv_sample_fraction,
        "mean_sample_reference_box_violation_rate": mean_sample_reference_box_violation_rate,
    }


def _compute_hv_selection_terms(
    pred_full: Mapping[str, Any],
    *,
    anchor_box: Any,
    hv_archive_points: Sequence[Mapping[str, float]],
    reference_point: Mapping[str, float],
    triage_cfg: Mapping[str, Any],
    objective_keys: Sequence[str],
    objective_profile: ObjectiveProfile | None = None,
    expected_delta_hv_history: Optional[Sequence[float]] = None,
    reserved_objective_points: Optional[Sequence[Mapping[str, float]]] = None,
) -> Dict[str, Any]:
    pred_metrics = _predict_full_to_metrics(dict(pred_full))
    normalized_mu_payload = anchor_box.normalize_point(pred_metrics, clip_to_box=False)
    normalized_mu = (
        dict(normalized_mu_payload["normalized_point"])
        if normalized_mu_payload is not None
        else dict(reference_point)
    )
    objective_weights = _objective_metric_weights(
        objective_profile,
        objective_keys=objective_keys,
    )
    weighted_normalized_mu = _weighted_objective_point(
        normalized_mu,
        objective_weights=objective_weights,
        objective_keys=objective_keys,
    ) or dict(normalized_mu)
    weighted_archive_points = _weighted_objective_points(
        hv_archive_points,
        objective_weights=objective_weights,
        objective_keys=objective_keys,
    )
    weighted_reserved_points = _weighted_objective_points(
        list(reserved_objective_points or []),
        objective_weights=objective_weights,
        objective_keys=objective_keys,
    )
    hv_shadow_terms = _compute_hv_shadow_terms(
        pred_full,
        anchor_box=anchor_box,
        archive_points=hv_archive_points,
        pending_archive_points=list(reserved_objective_points or []),
        reference_point=reference_point,
        triage_cfg=triage_cfg,
        objective_keys=objective_keys,
        objective_profile=objective_profile,
        expected_delta_hv_history=expected_delta_hv_history,
    )
    coverage_score = coverage_score_from_archive(
        weighted_normalized_mu,
        weighted_archive_points + weighted_reserved_points,
        triage_cfg,
        objective_keys=objective_keys,
    )
    archive_utility_model_ready = bool(
        pred_full.get(
            "archive_utility_model_ready",
            pred_full.get("archive_event_model_ready", False),
        )
    )
    archive_event_model_ready = bool(pred_full.get("archive_event_model_ready", archive_utility_model_ready))
    p_archive_enter_raw_value = pred_full.get("p_archive_enter_raw", 0.0)
    p_archive_enter_raw = float(0.0 if p_archive_enter_raw_value is None else p_archive_enter_raw_value)
    p_archive_enter_value = pred_full.get("p_archive_enter", p_archive_enter_raw)
    p_archive_enter = float(p_archive_enter_raw if p_archive_enter_value is None else p_archive_enter_value)
    p_positive_delta_hv_raw_value = pred_full.get("p_positive_delta_hv_raw", p_archive_enter_raw)
    p_positive_delta_hv_raw = float(
        p_archive_enter_raw if p_positive_delta_hv_raw_value is None else p_positive_delta_hv_raw_value
    )
    p_positive_delta_hv_value = pred_full.get("p_positive_delta_hv", p_positive_delta_hv_raw)
    p_positive_delta_hv = float(
        p_positive_delta_hv_raw if p_positive_delta_hv_value is None else p_positive_delta_hv_value
    )
    archive_delta_hv_positive_log_value = pred_full.get(
        "archive_delta_hv_positive_log",
        math.log1p(max(0.0, pred_full.get("archive_delta_hv_positive_raw", 0.0) or 0.0)),
    )
    archive_delta_hv_positive_log = float(
        0.0 if archive_delta_hv_positive_log_value is None else archive_delta_hv_positive_log_value
    )
    archive_delta_hv_positive_raw = float(pred_full.get("archive_delta_hv_positive_raw", 0.0) or 0.0)
    archive_event_score_raw = float(
        pred_full.get("archive_event_score_raw", p_archive_enter * archive_delta_hv_positive_raw) or 0.0
    )
    expected_archive_utility_raw = float(
        pred_full.get(
            "expected_archive_utility_raw",
            max(0.0, float(pred_full.get("p_clean", 0.0) or 0.0) * p_positive_delta_hv * max(0.0, archive_delta_hv_positive_log)),
        )
        or 0.0
    )
    archive_event_score = (
        normalize_expected_delta_hv_score(
            archive_event_score_raw,
            expected_delta_hv_history or [],
            mode=str(triage_cfg.get("delta_hv_normalizer", "running_max")),
        )
        if bool(triage_cfg.get("normalize_expected_delta_hv", True))
        else archive_event_score_raw
    )
    expected_archive_utility_score = (
        normalize_expected_delta_hv_score(
            expected_archive_utility_raw,
            expected_delta_hv_history or [],
            mode=str(triage_cfg.get("delta_hv_normalizer", "running_max")),
        )
        if bool(triage_cfg.get("normalize_expected_delta_hv", True))
        else expected_archive_utility_raw
    )
    selection_score_lambda_cov = float(triage_cfg.get("selection_score_lambda_cov", 0.10))
    acquisition_lambda_cov = float(
        triage_cfg.get(
            "acquisition_lambda_cov",
            triage_cfg.get("selection_score_lambda_cov", 1.0),
        )
        or 0.0
    )
    duplicate_penalty_weight = float(triage_cfg.get("duplicate_penalty_weight", 0.15) or 0.0)
    duplicate_penalty_radius = float(triage_cfg.get("duplicate_penalty_radius", 0.10) or 0.0)
    expected_delta_hv_score = float(hv_shadow_terms["expected_delta_hv_score"])
    selection_core_score = expected_delta_hv_score
    selection_core_raw = float(hv_shadow_terms["expected_delta_hv_raw"])
    selection_core_source = (
        "pending_expected_delta_hv"
        if reserved_objective_points
        else "expected_delta_hv"
    )
    p_success_raw = pred_full.get("p_success")
    p_clean_raw = pred_full.get("p_clean")
    p_success = max(0.0, min(1.0, float(1.0 if p_success_raw is None else p_success_raw)))
    p_clean = max(0.0, min(1.0, float(1.0 if p_clean_raw is None else p_clean_raw)))
    p_feas = p_success * p_clean
    duplicate_penalty = duplicate_penalty_weight * _duplicate_penalty_from_reserved(
        weighted_normalized_mu,
        weighted_reserved_points,
        radius=duplicate_penalty_radius,
        objective_keys=objective_keys,
    )
    acquisition_score = (p_feas * (selection_core_score + (acquisition_lambda_cov * coverage_score))) - duplicate_penalty
    selection_score = ((1.0 - selection_score_lambda_cov) * selection_core_score) + (selection_score_lambda_cov * coverage_score)
    return {
        "pred_metrics": pred_metrics,
        "normalized_mu_payload": normalized_mu_payload,
        "normalized_mu": normalized_mu,
        "weighted_normalized_mu": dict(weighted_normalized_mu),
        "objective_weights": dict(objective_weights),
        "coverage_score": float(coverage_score),
        "selection_score": float(selection_score),
        "selection_core_score": float(selection_core_score),
        "selection_core_raw": float(selection_core_raw),
        "selection_core_source": str(selection_core_source),
        "utility_score": float(selection_core_score),
        "acquisition_lambda_cov": float(acquisition_lambda_cov),
        "duplicate_penalty": float(duplicate_penalty),
        "acquisition_score": float(acquisition_score),
        "p_success": float(p_success),
        "p_clean": float(p_clean),
        "p_feas": float(p_feas),
        "p_archive_enter_raw": float(p_archive_enter_raw),
        "p_archive_enter": float(p_archive_enter),
        "p_positive_delta_hv_raw": float(p_positive_delta_hv_raw),
        "p_positive_delta_hv": float(p_positive_delta_hv),
        "archive_delta_hv_positive_log": float(archive_delta_hv_positive_log),
        "archive_delta_hv_positive_raw": float(archive_delta_hv_positive_raw),
        "expected_archive_utility_raw": float(expected_archive_utility_raw),
        "expected_archive_utility_score": float(expected_archive_utility_score),
        "archive_utility_model_ready": bool(archive_utility_model_ready),
        "archive_event_score_raw": float(archive_event_score_raw),
        "archive_event_score": float(archive_event_score),
        "archive_event_model_ready": bool(archive_event_model_ready),
        **hv_shadow_terms,
    }


def _compute_runtime_audit_score(
    *,
    coverage_score: float,
    uncertainty_score: float,
    lambda_cov_audit: float,
) -> float:
    coverage_weight = max(0.0, min(1.0, float(lambda_cov_audit)))
    return float(((1.0 - coverage_weight) * uncertainty_score) + (coverage_weight * coverage_score))


def _is_clean_measured(metrics: Dict[str, Any]) -> bool:
    drc = metrics.get("drc", metrics.get("drv"))
    if drc is None:
        return True
    try:
        return float(drc) <= 0.0
    except (TypeError, ValueError):
        return False


def _assemble_full_params(
    baseline_params: Dict[int, Dict[str, Any]],
    leaf: TreeNode,
) -> Dict[int, Dict[str, Any]]:
    full_params = clone_phase_params(baseline_params)
    cursor: Optional[TreeNode] = leaf
    while cursor is not None and cursor.parent is not None:
        full_params[cursor.phase_idx] = dict(cursor.params)
        cursor = cursor.parent
    return full_params


def _assemble_full_params_from_overrides(
    baseline_params: Dict[int, Dict[str, Any]],
    overrides: Mapping[int, Mapping[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    full_params = clone_phase_params(baseline_params)
    for phase_idx, phase_params in sorted(overrides.items()):
        full_params[int(phase_idx)] = dict(phase_params)
    return full_params


def _format_batch_run_id(batch_idx: int, candidate_idx: int) -> str:
    return f"b{int(batch_idx)}_w{int(candidate_idx)}"


def _resolve_controller_budgets(
    *,
    submitted_run_cap: int,
    parallel_runs: int,
    duplicate_retry_limit: int,
    optimizer_cfg: Mapping[str, Any],
) -> Dict[str, int]:
    safe_parallel = max(1, int(parallel_runs))
    safe_duplicate_retry = max(1, int(duplicate_retry_limit))
    proposal_default = submitted_run_cap * max(32, safe_parallel * safe_duplicate_retry * 8)
    screening_default = submitted_run_cap * max(24, safe_parallel * 6)
    return {
        "proposal_attempt_budget": max(
            submitted_run_cap,
            int(optimizer_cfg.get("proposal_attempt_budget", proposal_default)),
        ),
        "screened_candidate_budget": max(
            submitted_run_cap,
            int(optimizer_cfg.get("screened_candidate_budget", screening_default)),
        ),
        "stall_retry_multiplier_max": max(
            1,
            int(optimizer_cfg.get("stall_retry_multiplier_max", 4)),
        ),
    }


def _compute_generation_attempt_cap(
    *,
    batch_run_target: int,
    duplicate_retry_limit: int,
    proposal_stall_batches: int,
    proposal_attempts_remaining: int,
    stall_retry_multiplier_max: int,
) -> int:
    base_attempt_cap = max(batch_run_target * max(1, duplicate_retry_limit) * 2, batch_run_target)
    stall_multiplier = min(max(1, proposal_stall_batches + 1), max(1, stall_retry_multiplier_max))
    scaled_attempt_cap = max(batch_run_target, base_attempt_cap * stall_multiplier)
    if proposal_attempts_remaining <= 0:
        return 0
    return max(batch_run_target, min(scaled_attempt_cap, proposal_attempts_remaining))


def _compute_plateau_state(
    finish_history: Sequence[Mapping[str, Any]],
    *,
    submitted_runs_completed: int,
    plateau_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    enabled = bool(plateau_cfg.get("enabled", False))
    state: Dict[str, Any] = {
        "enabled": enabled,
        "active": False,
        "reason": "disabled" if not enabled else "config_enabled",
        "submitted_runs_completed": int(submitted_runs_completed),
        "window": None,
        "min_submitted_runs": None,
        "min_clean_runs": None,
        "recent_clean_runs": None,
        "positive_delta_hv_ratio": None,
        "total_delta_hv": None,
        "score_gain": None,
    }
    if not enabled:
        return state
    state["active"] = True
    return state


def _resolve_batch_dispersion_weight(
    base_weight: float,
    *,
    plateau_state: Mapping[str, Any],
    plateau_cfg: Mapping[str, Any],
) -> float:
    base = max(0.0, float(base_weight))
    if not bool(plateau_state.get("active")):
        return base
    boosted = max(base, float(plateau_cfg.get("boosted_batch_dispersion_weight", base)))
    return boosted


def _extract_clock_period(params: Mapping[Any, Any] | None) -> Optional[float]:
    if not isinstance(params, Mapping):
        return None
    synth_params = params.get(1)
    if synth_params is None:
        synth_params = params.get("1")
    if not isinstance(synth_params, Mapping):
        return None
    return _safe_float(synth_params.get("CLOCK_PERIOD"))


def _clock_band_key(clock_period: Optional[float], band_width: float) -> Optional[int]:
    if clock_period is None or not math.isfinite(clock_period):
        return None
    if not math.isfinite(band_width) or band_width <= 0.0:
        return None
    return int(math.floor(clock_period / band_width))


def _resolve_epsilon_exploration_mode(epsilon_cfg: Mapping[str, Any] | None) -> str:
    mode = str((epsilon_cfg or {}).get("mode", "clock_band")).strip().lower()
    if mode in {"objective_space", "objective_space_coverage", "coverage"}:
        return "objective_space_coverage"
    return "clock_band"


def _objective_cell_key(
    normalized_point: Mapping[str, Any] | None,
    *,
    cell_width: float,
    objective_keys: Sequence[str] = ("power", "effective_clock_period", "area"),
) -> Optional[Tuple[int, ...]]:
    if not isinstance(normalized_point, Mapping):
        return None
    if not math.isfinite(cell_width) or cell_width <= 0.0:
        return None
    key: List[int] = []
    for objective_key in objective_keys:
        value = _safe_float(normalized_point.get(objective_key))
        if value is None or not math.isfinite(value):
            return None
        key.append(int(math.floor(value / cell_width)))
    return tuple(key)


def _fill_batch_candidate_rows_direct(
    *,
    target_runs: int,
    attempt_cap: int,
    candidate_builder,
    decision_reason: str = "batch_aware_puct_mcts",
    feasibility_gate=None,
) -> Tuple[List[Dict[str, Any]], Dict[int, SurrogateDecision], int, int]:
    if target_runs <= 0 or attempt_cap <= 0:
        return [], {}, 0, 0

    candidate_rows: List[Dict[str, Any]] = []
    attempts = 0
    while attempts < attempt_cap and len(candidate_rows) < target_runs:
        row = candidate_builder(len(candidate_rows), attempts, tuple(candidate_rows))
        attempts += 1
        if row is None:
            continue
        # Feasibility gate: skip a likely-infeasible candidate before it spends an
        # ORFS run, release its reservation, and let the loop refill the slot.
        if feasibility_gate is not None and feasibility_gate(row):
            on_reject = row.get("_on_reject")
            if callable(on_reject):
                on_reject()
            continue
        candidate_rows.append(row)

    unique_leaf_ratio = (
        len(
            {
                row.get("_batch_selection_leaf_id")
                for row in candidate_rows
                if row.get("_batch_selection_leaf_id") is not None
            }
        )
        / float(max(1, len(candidate_rows)))
        if candidate_rows
        else None
    )
    for row in candidate_rows:
        row["candidate_pool_size"] = len(candidate_rows)
        row["candidate_pool_unused"] = 0
        row["unique_leaf_ratio_in_batch"] = unique_leaf_ratio

    scheduled = {
        int(row["iter_idx"]): SurrogateDecision(
            should_run=True,
            label="execute",
            reason=decision_reason,
            feasible=True,
        )
        for row in candidate_rows
    }
    return candidate_rows, scheduled, attempts, len(candidate_rows)


def _backpropagate_runtime_result(
    mcts: MCTS,
    leaf: TreeNode,
    *,
    executed: bool,
    measured_score: Optional[float],
    success_score: Optional[float],
    faulty_phase_idx: Optional[int],
    success: bool,
    clean: bool,
    normalized_point: Optional[Dict[str, float]],
    delta_hv: float = 0.0,
) -> bool:
    if not executed:
        return False

    if success and measured_score is not None:
        mcts.backpropagate(
            leaf,
            measured_score,
            success_score=success_score,
            faulty_phase=None,
            measured=True,
            success=True,
            clean=clean,
            normalized_point=normalized_point,
            delta_hv=delta_hv,
        )
        return True

    mcts.backpropagate(
        leaf,
        mcts.failure_penalty,
        success_score=None,
        faulty_phase=faulty_phase_idx,
        measured=True,
        success=False,
        clean=False,
        normalized_point=None,
        delta_hv=0.0,
    )
    return True


def _run_task_input_sanitizer(*raw: Any) -> Any:
    cleaned = drop_self(*raw)
    if isinstance(cleaned, dict):
        safe = dict(cleaned)
        params = safe.get("params")
        if isinstance(params, dict):
            safe["params"] = summarize_candidate_choice(params)
        return safe

    args, kwargs = cleaned
    safe_kwargs = dict(kwargs)
    params = safe_kwargs.get("params")
    if isinstance(params, dict):
        safe_kwargs["params"] = summarize_candidate_choice(params)
    return args, safe_kwargs


def _run_task_output_sanitizer(result: Tuple[Any, Any, Any, Any]) -> Dict[str, Any]:
    try:
        success, metrics, faulty, run_stats = result
    except Exception:
        return {"result": "unparsed"}
    payload = summarize_orfs_result(success=bool(success), metrics=metrics, faulty_phase=faulty, wall_time=None)
    if isinstance(run_stats, dict):
        payload["cache_hits"] = run_stats.get("cache_hits")
        payload["cache_misses"] = run_stats.get("cache_misses")
        payload["failure_reason"] = run_stats.get("failure_reason")
    return payload


@weave.op(
    name="runner.run_flow_task",
    postprocess_inputs=_run_task_input_sanitizer,
    postprocess_output=_run_task_output_sanitizer,
)
def run_flow_task(
    run_id: str,
    params: Dict[int, Dict[str, Any]],
    flow_dir: str,
    platform: str,
    design: str,
    base_sdc_path: str,
    flow_phases: Dict[int, str],
    variant_root: Optional[str] = None,
    cache_db_path: Optional[str] = None,
    cache_enabled: bool = True,
) -> Tuple[bool, Dict[str, Optional[float]], Optional[str], Dict[str, Any]]:
    setup_logging()
    local_logger = logging.getLogger(f"worker_{run_id}")
    try:
        orfs_interface = ORFSInterface(flow_dir, platform, design, base_sdc_path)
        phase_cache = JsonPhaseCache(cache_db_path) if cache_enabled and cache_db_path else NoOpPhaseCache()
        runner = IncrementalRunner(orfs_interface, phase_cache, flow_phases)
        variant = variant_root or f"{platform}_{design}_default"
        success, metrics, faulty_phase = runner.run_flow(run_id, params, variant)
        return success, metrics, faulty_phase, dict(runner.last_run_stats)
    except Exception as exc:
        local_logger.error("Worker task failed: %s", exc)
        return False, {}, str(exc), {"failure_reason": "worker_exception"}


def run_optimization(
    variant_root: str,
    args,
    config: Dict[str, Any],
    objective_profile: ObjectiveProfile,
    flow_dir: str,
    base_sdc_path: str,
    flow_phases: Dict[int, str],
    baseline_params: Dict[int, Dict[str, Any]],
    baseline_metrics: Optional[Dict[str, Optional[float]]],
    event_logger: ExperimentEventLogger,
    *,
    results_dir: Path | str,
    cache_db_path: str,
    cache_enabled: bool = True,
    wandb_logger: Optional[WandbLogger] = None,
) -> None:
    with nullcontext():
        _run_optimization_impl(
            variant_root,
            args,
            config,
            objective_profile,
            flow_dir,
            base_sdc_path,
            flow_phases,
            baseline_params,
            baseline_metrics,
            event_logger,
            results_dir=results_dir,
            cache_db_path=cache_db_path,
            cache_enabled=cache_enabled,
            wandb_logger=wandb_logger,
        )


def _run_optimization_impl(
    variant_root: str,
    args,
    config: Dict[str, Any],
    objective_profile: ObjectiveProfile,
    flow_dir: str,
    base_sdc_path: str,
    flow_phases: Dict[int, str],
    baseline_params: Dict[int, Dict[str, Any]],
    baseline_metrics: Optional[Dict[str, Optional[float]]],
    event_logger: ExperimentEventLogger,
    *,
    results_dir: Path | str,
    cache_db_path: str,
    cache_enabled: bool = True,
    wandb_logger: Optional[WandbLogger] = None,
) -> None:
    llm_cfg = config.get("llm", {}) or {}
    triage_cfg = resolve_selection_eval_config(config)
    logging_cfg = dict(config.get("logging", {}) or {})
    normalization_cfg = dict(config.get("normalization", {}) or {})
    model = llm_cfg.get("model", "deepseek-coder")

    generator_agent = GeneratorAgent(
        config=config,
        model=model,
        temperature=float(llm_cfg.get("temperature_generator", 0.5)),
        event_logger=event_logger,
    )

    root = TreeNode(phase_idx=0)
    search_mode = resolve_ablation_search_mode(config)
    tree_policy_mode = resolve_ablation_tree_policy_mode(config)
    surrogate_screening_enabled = resolve_ablation_surrogate_screening_enabled(config)
    feasibility_gate_enabled = resolve_ablation_feasibility_gate_enabled(config) and surrogate_screening_enabled
    feasibility_gate_min_p_feas = resolve_ablation_feasibility_gate_min_p_feas(config)
    feasibility_gate_warmup_runs = resolve_ablation_feasibility_gate_warmup_runs(config)
    if search_mode == "flat":
        search_cls, decision_reason_label = FlatLLMSearch, "batch_aware_flat_llm"
    elif tree_policy_mode != "puct":
        # no_tree_search ablation: phase-prefix tree retained, MCTS policy removed.
        search_cls, decision_reason_label = NoSearchMCTS, f"tree_{tree_policy_mode}_no_search"
    else:
        search_cls, decision_reason_label = MCTS, "batch_aware_puct_mcts"
    mcts = search_cls(root, generator_agent, config, event_logger=event_logger)
    surrogate = SurrogateModel(config)
    policy = SurrogatePolicy.from_dict(
        triage_cfg,
        parallel_runs=int(config.get("parallel_runs", getattr(args, "parallel", 1))),
    )

    phase_name_to_idx = {name: idx for idx, name in flow_phases.items()}
    max_phase = min(mcts.max_depth, max(flow_phases))
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    archive_objective_keys = _objective_keys_for_archive(objective_profile)
    anchor_box = _build_empirical_anchor_box(config, baseline_metrics, archive_objective_keys)
    scoring_anchor_box = _build_hv_scoring_anchor_box(config, baseline_metrics, archive_objective_keys)
    global_archive = CleanFeasibleParetoArchive(objective_keys=archive_objective_keys)
    scoring_anchor_snapshot = scoring_anchor_box.snapshot()
    global_archive.set_anchor_metadata(
        ideal_point=scoring_anchor_snapshot["ideal_point"],
        reference_point=scoring_anchor_snapshot["reference_point"],
        anchor_mode=str(scoring_anchor_snapshot["hv_anchor_mode"]),
        anchor_source=str(scoring_anchor_snapshot["anchor_source"]),
        anchors_frozen=bool(scoring_anchor_snapshot["frozen"]),
    )
    anchor_snapshot = anchor_box.snapshot()

    executed_config_hashes: Set[str] = set()
    reserved_config_hashes: Set[str] = set()
    finish_history: List[Dict[str, Any]] = []

    submitted_run_cap = int(getattr(args, "submitted_run_cap", args.iterations))
    optimizer_cfg = dict(config.get("optimizer", {}) or {})
    plateau_cfg = dict(optimizer_cfg.get("plateau", {}) or {})
    run_start_time = time.perf_counter()
    best_score_so_far = float("-inf")
    full_runs_completed = 0
    submitted_runs_completed = 0
    skipped_runs_completed = 0
    total_candidates_considered = 0
    success_count = 0
    fail_count = 0
    audit_count = 0
    audit_success_count = 0
    audit_clean_count = 0
    global_iter = 0
    zero_candidate_batches = 0
    zero_submit_batches = 0
    proposal_stall_batches = 0
    duplicate_retry_limit = int((config.get("mcts", {}) or {}).get("duplicate_retry_limit", 5))
    controller_budgets = _resolve_controller_budgets(
        submitted_run_cap=submitted_run_cap,
        parallel_runs=int(getattr(args, "parallel", 1)),
        duplicate_retry_limit=duplicate_retry_limit,
        optimizer_cfg=optimizer_cfg,
    )
    proposal_attempt_budget = controller_budgets["proposal_attempt_budget"]
    screened_candidate_budget = controller_budgets["screened_candidate_budget"]
    stall_retry_multiplier_max = controller_budgets["stall_retry_multiplier_max"]
    batch_dispersion_weight = float(optimizer_cfg.get("batch_dispersion_weight", 0.0))
    epsilon_exploration_cfg = dict(optimizer_cfg.get("epsilon_exploration", {}) or {})
    calibration_records: List[Dict[str, Any]] = []
    successful_scores: List[float] = []
    failure_count_by_faulty_phase: Dict[str, int] = {}
    cumulative_generation_attempts = 0
    cumulative_duplicate_candidates = 0
    candidate_positive_hv_count = 0
    candidate_expected_positive_hv_count = 0
    candidate_hv_observed_count = 0
    candidate_expected_delta_hv_history: List[float] = []
    observed_clock_band_counts: Dict[int, int] = {}
    observed_objective_cell_counts: Dict[Tuple[int, ...], int] = {}
    measured_positive_hv_count = 0
    decision_run_counts: Dict[str, int] = {"execute": 0, "audit": 0, "skip": 0}
    decision_archive_hits: Dict[str, int] = {"execute": 0, "audit": 0, "skip": 0}
    decision_classification_counts: Dict[str, int] = {"execute": 0, "audit": 0, "skip": 0}
    checkpoint_targets = sorted(
        {
            max(1, int(round(submitted_run_cap * fraction)))
            for fraction in (0.25, 0.50, 0.75, 1.0)
        }
    )
    next_checkpoint_idx = 0
    stop_reason = "submitted_run_cap_reached"

    baseline_chain_leaf = root
    baseline_full_params = clone_phase_params(baseline_params)
    for phase_idx in range(1, max_phase + 1):
        baseline_child = TreeNode(
            parent=baseline_chain_leaf,
            phase_idx=phase_idx,
            params=baseline_full_params.get(phase_idx, {}),
            prior=1.0,
        )
        baseline_chain_leaf.add_child(baseline_child)
        baseline_chain_leaf = baseline_child

    if baseline_metrics and baseline_metrics.get("effective_clock_period") is not None:
        baseline_score = _compute_reward(baseline_metrics, objective_profile)
        baseline_success_score = _compute_success_score(baseline_metrics, objective_profile)
        baseline_clean = _is_clean_measured(baseline_metrics)
        successful_scores.append(float(baseline_score))
        surrogate.add_observation(baseline_full_params, baseline_metrics, success=True, clean=baseline_clean)

        baseline_delta_hv = 0.0
        if baseline_clean:
            baseline_normalized = scoring_anchor_box.normalize_point(baseline_metrics, clip_to_box=False)
            baseline_insert = global_archive.add_measured(
                metrics=baseline_metrics,
                normalized_objectives=(
                    None if baseline_normalized is None else baseline_normalized["normalized_point"]
                ),
                success=True,
                clean=True,
                config_hash=get_config_hash(baseline_full_params),
                iter_idx=-1,
                run_id="baseline",
                params=baseline_full_params,
                metadata={
                    "source": "baseline",
                    "reference_box_violation_rate": (
                        None if baseline_normalized is None else baseline_normalized["reference_box_violation_rate"]
                    ),
                },
            )
            baseline_delta_hv = float(baseline_insert.get("delta_hv", 0.0) or 0.0)
            if baseline_delta_hv > 0.0:
                measured_positive_hv_count += 1

        mcts.backpropagate(
            baseline_chain_leaf,
            baseline_score,
            success_score=baseline_success_score,
            measured=True,
            success=True,
            clean=baseline_clean,
            delta_hv=baseline_delta_hv,
        )
        best_score_so_far = max(best_score_so_far, baseline_score)
        full_runs_completed = 1
        success_count = 1
        finish_history.append(
            {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "score": baseline_score,
                "metrics": baseline_metrics,
                "params": baseline_full_params,
                "run_id": "baseline",
                "variant": variant_root,
                "clean_feasible": baseline_clean,
                "delta_hv": baseline_delta_hv,
                "archive_size": len(global_archive.records),
                "archive_hv": global_archive.hypervolume(),
                "iter_idx": -1,
            }
        )
        if logging_cfg.get("log_candidate_hv_terms", True):
            event_logger.log_named(
                "reward_decomposition",
                {
                    "iter_idx": -1,
                    "run_id": "baseline",
                    "leaf_hash": get_config_hash(baseline_full_params),
                    "decision_label": "baseline",
                    **_reward_decomposition(
                        baseline_metrics,
                        objective_profile,
                        execution_status="success",
                        faulty_phase=None,
                    ),
                },
            )

    baseline_hash = get_config_hash(baseline_full_params)
    executed_config_hashes.add(baseline_hash)
    baseline_chain_leaf.exhausted = True

    def _make_selection_evaluator(
        reserved_batch_rows: Sequence[Mapping[str, Any]] | None = None,
    ):
        hv_core_archive_points_snapshot = list(global_archive.objective_points(hv_core_only=True))
        reference_point_snapshot = dict(global_archive.normalized_reference_point)
        expected_delta_hv_history_snapshot = list(candidate_expected_delta_hv_history)
        reserved_objective_points_snapshot = [
            dict(row["normalized_mu"])
            for row in (reserved_batch_rows or [])
            if isinstance(row.get("normalized_mu"), Mapping)
        ]

        def _evaluate_rollout(rollout_overrides: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
            full_params = _assemble_full_params_from_overrides(baseline_params, rollout_overrides)
            pred_full = surrogate.predict_full(full_params)
            hv_selection_terms = _compute_hv_selection_terms(
                pred_full,
                anchor_box=scoring_anchor_box,
                hv_archive_points=hv_core_archive_points_snapshot,
                reference_point=reference_point_snapshot,
                triage_cfg=triage_cfg,
                objective_keys=global_archive.objective_keys,
                objective_profile=objective_profile,
                expected_delta_hv_history=expected_delta_hv_history_snapshot,
                reserved_objective_points=reserved_objective_points_snapshot,
            )
            pred_metrics = dict(hv_selection_terms["pred_metrics"])
            objective_score_raw = _compute_reward(pred_metrics, objective_profile)
            objective_score_normalized, objective_score_normalization_method = _normalize_policy_score(
                objective_score_raw,
                successful_scores,
                epsilon=mcts.value_normalization_epsilon,
                window=mcts.value_normalization_window,
            )
            return {
                "expected_delta_hv_raw": float(hv_selection_terms["expected_delta_hv_raw"]),
                "expected_delta_hv_score": float(hv_selection_terms["expected_delta_hv_score"]),
                "hv_gain_sigma": float(hv_selection_terms["hv_gain_sigma"]),
                "coverage_score": float(hv_selection_terms["coverage_score"]),
                "selection_score": float(hv_selection_terms["selection_score"]),
                "utility_score": float(hv_selection_terms["utility_score"]),
                "acquisition_lambda_cov": float(hv_selection_terms["acquisition_lambda_cov"]),
                "duplicate_penalty": float(hv_selection_terms["duplicate_penalty"]),
                "acquisition_score": float(hv_selection_terms["acquisition_score"]),
                "selection_core_score": float(hv_selection_terms["selection_core_score"]),
                "selection_core_raw": float(hv_selection_terms["selection_core_raw"]),
                "selection_core_source": str(hv_selection_terms["selection_core_source"]),
                "weighted_normalized_mu": dict(hv_selection_terms["weighted_normalized_mu"]),
                "objective_weights": dict(hv_selection_terms["objective_weights"]),
                "objective_score_raw": float(objective_score_raw),
                "objective_score_normalized": float(objective_score_normalized),
                "objective_score_normalization_method": str(objective_score_normalization_method),
                "p_success": float(hv_selection_terms["p_success"]),
                "p_clean": float(hv_selection_terms["p_clean"]),
                "p_feas": float(hv_selection_terms["p_feas"]),
                "p_archive_enter": float(hv_selection_terms["p_archive_enter"]),
                "p_archive_enter_raw": float(hv_selection_terms["p_archive_enter_raw"]),
                "p_positive_delta_hv": float(hv_selection_terms["p_positive_delta_hv"]),
                "p_positive_delta_hv_raw": float(hv_selection_terms["p_positive_delta_hv_raw"]),
                "archive_delta_hv_positive_log": float(hv_selection_terms["archive_delta_hv_positive_log"]),
                "archive_delta_hv_positive_raw": float(hv_selection_terms["archive_delta_hv_positive_raw"]),
                "expected_archive_utility_raw": float(hv_selection_terms["expected_archive_utility_raw"]),
                "expected_archive_utility_score": float(hv_selection_terms["expected_archive_utility_score"]),
                "archive_event_score_raw": float(hv_selection_terms["archive_event_score_raw"]),
                "archive_event_score": float(hv_selection_terms["archive_event_score"]),
                "archive_utility_model_ready": bool(hv_selection_terms["archive_utility_model_ready"]),
                "pred_metrics": pred_metrics,
            }

        return _evaluate_rollout

    meta = default_meta(args.config, args.iterations, args.parallel)
    event_logger.log(
        RunStartedEvent(
            event_type="run_started",
            exp_id=event_logger.exp_id,
            method_id=event_logger.method_id,
            benchmark_id=event_logger.benchmark_id,
            seed=event_logger.seed,
            timestamp=time.time(),
            config_path=str(meta["config_path"]),
            git_commit=str(meta["git_commit"]),
            hostname=str(meta["hostname"]),
            max_iterations=int(meta["max_iterations"]),
            submitted_run_cap=submitted_run_cap,
            parallel_runs=int(meta["parallel_runs"]),
            objective_mode="utility_plus_objective_coverage",
            objective_input_mode=objective_profile.input_mode,
            objective_raw_goal=objective_profile.raw_goal,
            objective_tradeoff_description=objective_profile.tradeoff_description,
            objective_constraints=objective_profile.constraints,
            **_normalization_logging_context(anchor_box),
            hv_method_tag="mean_delta_hv",
            hv_warmstart_min_clean_points=0,
            **_ablation_logging_context(config),
            **_surrogate_logging_context(policy, anchor_snapshot, config=config),
        )
    )
    if logging_cfg.get("log_anchor_stats", True):
        event_logger.log_named(
            "anchor_diagnostics",
            {
                "iter_idx": -1,
                "run_id": "initial",
                "anchor_drift": anchor_box.last_anchor_drift,
                **anchor_snapshot,
            },
        )

    def candidate_builder_factory(
        batch_idx: int,
        batch_run_target: int,
        recent_reference_params: Sequence[Dict[int, Dict[str, Any]]],
        *,
        plateau_active: bool,
    ):
        def _build_candidate_row(
            candidate_idx: int,
            _attempt_idx: int,
            reserved_batch_rows: Sequence[Mapping[str, Any]],
        ) -> Optional[Dict[str, Any]]:
            nonlocal global_iter
            mcts.set_selection_evaluator(
                _make_selection_evaluator(reserved_batch_rows) if surrogate_screening_enabled else None
            )
            selection_start = time.perf_counter()
            leaf_node = mcts.select_and_expand(
                objective_profile,
                diversity_boost=plateau_active,
            )
            selection_dur = time.perf_counter() - selection_start
            selection_trace = mcts.consume_selection_trace_summary()
            full_params = (
                _assemble_full_params_from_overrides(baseline_params, leaf_node.rollout_full_config)
                if leaf_node.rollout_full_config is not None
                else _assemble_full_params(baseline_params, leaf_node)
            )
            leaf_hash = get_config_hash(full_params)

            if leaf_hash in executed_config_hashes or leaf_hash in reserved_config_hashes:
                if leaf_node.phase_idx >= mcts.max_depth:
                    leaf_node.exhausted = True
                return None

            reserved_config_hashes.add(leaf_hash)
            mcts.apply_virtual_loss(leaf_node)
            iter_idx = global_iter
            global_iter += 1

            def _release_rejected_candidate() -> None:
                reserved_config_hashes.discard(leaf_hash)
                mcts.remove_virtual_loss(leaf_node)

            event_logger.log(
                LeafSelectedEvent(
                    event_type="leaf_selected",
                    exp_id=event_logger.exp_id,
                    method_id=event_logger.method_id,
                    benchmark_id=event_logger.benchmark_id,
                    seed=event_logger.seed,
                    timestamp=time.time(),
                    iter_idx=iter_idx,
                    leaf_hash=leaf_hash,
                    phase_idx=leaf_node.phase_idx,
                    depth=leaf_node.phase_idx,
                    selection_time_s=selection_dur,
                )
            )

            generator_stats = mcts.consume_generation_stats()
            pred_start = time.perf_counter()
            pred_full = surrogate.predict_full(full_params)
            pred_time = time.perf_counter() - pred_start
            hv_core_archive_points = global_archive.objective_points(hv_core_only=True)
            hv_selection_terms = _compute_hv_selection_terms(
                pred_full,
                anchor_box=scoring_anchor_box,
                hv_archive_points=hv_core_archive_points,
                reference_point=global_archive.normalized_reference_point,
                triage_cfg=triage_cfg,
                objective_keys=global_archive.objective_keys,
                objective_profile=objective_profile,
                expected_delta_hv_history=candidate_expected_delta_hv_history,
                reserved_objective_points=[
                    dict(row["normalized_mu"])
                    for row in reserved_batch_rows
                    if isinstance(row.get("normalized_mu"), Mapping)
                ],
            )
            pred_metrics = dict(hv_selection_terms["pred_metrics"])
            pred_score_raw = _compute_reward(pred_metrics, objective_profile)
            pred_score_normalized, score_normalization_method = _normalize_policy_score(
                pred_score_raw,
                successful_scores,
                epsilon=mcts.value_normalization_epsilon,
                window=mcts.value_normalization_window,
            )
            p_success = float(hv_selection_terms["p_success"])
            p_clean = float(hv_selection_terms["p_clean"])
            p_feas = float(hv_selection_terms["p_feas"])
            novelty = _config_novelty(full_params, recent_reference_params)
            normalized_mu_payload = hv_selection_terms["normalized_mu_payload"]
            normalized_mu = dict(hv_selection_terms["normalized_mu"])
            weighted_normalized_mu = dict(hv_selection_terms["weighted_normalized_mu"])
            delta_hv_mean = compute_delta_hv_mean(
                normalized_mu,
                archive_points=global_archive.objective_points(),
                reference_point=global_archive.normalized_reference_point,
                objective_keys=global_archive.objective_keys,
            )
            coverage_score = float(hv_selection_terms["coverage_score"])
            raw_uncertainty, raw_uncertainty_method = _normalize_relative_uncertainty(
                pred_full.get("sigma_obj"),
                scoring_anchor_box.ideal_point,
                scoring_anchor_box.reference_point,
            )
            reference_box_violation_rate = max(
                0.0,
                float(
                    max(
                        0.0 if normalized_mu_payload is None else normalized_mu_payload["reference_box_violation_rate"],
                        0.0,
                    )
                ),
            )
            audit_score = _compute_runtime_audit_score(
                coverage_score=coverage_score,
                uncertainty_score=hv_selection_terms["audit_uncertainty_score"],
                lambda_cov_audit=policy.config.lambda_cov_audit,
            )

            return {
                "leaf": leaf_node,
                "params": full_params,
                "leaf_hash": leaf_hash,
                "iter_idx": iter_idx,
                "run_id": _format_batch_run_id(batch_idx, candidate_idx),
                "selection_time_s": selection_dur,
                "selection_trace": selection_trace,
                "generator_stats": generator_stats,
                "pred_metrics": pred_metrics,
                "normalized_mu": normalized_mu,
                "weighted_normalized_mu": weighted_normalized_mu,
                "pred_score_raw": pred_score_raw,
                "pred_score_normalized": pred_score_normalized,
                "score_normalization_method": score_normalization_method,
                "pred_time": pred_time,
                "model_uncertainty": raw_uncertainty,
                "model_uncertainty_method": raw_uncertainty_method,
                "uncertainty": hv_selection_terms["hv_gain_sigma"],
                "uncertainty_method": hv_selection_terms["audit_uncertainty_method"],
                "uncertainty_score": hv_selection_terms["audit_uncertainty_score"],
                "p_success": p_success,
                "p_clean": p_clean,
                "p_feas": p_feas,
                "novelty": novelty,
                "delta_hv_mean": delta_hv_mean,
                "expected_delta_hv_raw": hv_selection_terms["expected_delta_hv_raw"],
                "expected_delta_hv_score": hv_selection_terms["expected_delta_hv_score"],
                "selection_score": hv_selection_terms["selection_score"],
                "utility_score": hv_selection_terms["utility_score"],
                "acquisition_lambda_cov": hv_selection_terms["acquisition_lambda_cov"],
                "duplicate_penalty": hv_selection_terms["duplicate_penalty"],
                "acquisition_score": hv_selection_terms["acquisition_score"],
                "selection_core_score": hv_selection_terms["selection_core_score"],
                "selection_core_raw": hv_selection_terms["selection_core_raw"],
                "selection_core_source": hv_selection_terms["selection_core_source"],
                "hv_gain_sigma": hv_selection_terms["hv_gain_sigma"],
                "posterior_sample_count": hv_selection_terms["posterior_sample_count"],
                "feasible_sample_fraction": hv_selection_terms["feasible_sample_fraction"],
                "positive_hv_sample_fraction": hv_selection_terms["positive_hv_sample_fraction"],
                "mean_sample_reference_box_violation_rate": hv_selection_terms["mean_sample_reference_box_violation_rate"],
                "p_archive_enter_raw": hv_selection_terms["p_archive_enter_raw"],
                "p_archive_enter": hv_selection_terms["p_archive_enter"],
                "p_positive_delta_hv_raw": hv_selection_terms["p_positive_delta_hv_raw"],
                "p_positive_delta_hv": hv_selection_terms["p_positive_delta_hv"],
                "archive_delta_hv_positive_log": hv_selection_terms["archive_delta_hv_positive_log"],
                "archive_delta_hv_positive_raw": hv_selection_terms["archive_delta_hv_positive_raw"],
                "expected_archive_utility_raw": hv_selection_terms["expected_archive_utility_raw"],
                "expected_archive_utility_score": hv_selection_terms["expected_archive_utility_score"],
                "archive_utility_model_ready": hv_selection_terms["archive_utility_model_ready"],
                "archive_event_score_raw": hv_selection_terms["archive_event_score_raw"],
                "archive_event_score": hv_selection_terms["archive_event_score"],
                "archive_event_model_ready": hv_selection_terms["archive_event_model_ready"],
                "coverage_bonus": coverage_score,
                "coverage_score": coverage_score,
                "reference_box_violation_rate": reference_box_violation_rate,
                "anchors_frozen": anchor_box.frozen,
                "audit_score": audit_score,
                "candidate_pool_size": None,
                "candidate_pool_unused": None,
                "unique_leaf_ratio_in_batch": None,
                "_batch_selection_leaf_id": leaf_node.id,
                "_on_reject": _release_rejected_candidate,
            }

        return _build_candidate_row

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.parallel) as executor:
        batch_idx = 1
        while submitted_runs_completed < submitted_run_cap:
            if cumulative_generation_attempts >= proposal_attempt_budget:
                stop_reason = "proposal_attempt_budget_exhausted"
                logger.warning(
                    "Stopping after proposal attempt budget exhausted before reaching submitted_run_cap "
                    "(attempts=%s, submitted_runs=%s, cap=%s).",
                    cumulative_generation_attempts,
                    submitted_runs_completed,
                    submitted_run_cap,
                )
                break
            if total_candidates_considered >= screened_candidate_budget:
                stop_reason = "screened_candidate_budget_exhausted"
                logger.warning(
                    "Stopping after screened candidate budget exhausted before reaching submitted_run_cap "
                    "(screened=%s, submitted_runs=%s, cap=%s).",
                    total_candidates_considered,
                    submitted_runs_completed,
                    submitted_run_cap,
                )
                break

            remaining_budget = submitted_run_cap - submitted_runs_completed
            batch_run_target = max(0, min(args.parallel, remaining_budget))
            if batch_run_target <= 0:
                break

            mcts.set_prompt_context(
                history=finish_history[-64:],
                fail_counts=failure_count_by_faulty_phase,
            )

            recent_reference_params = [
                record["params"]
                for record in finish_history[-32:]
                if isinstance(record, dict) and isinstance(record.get("params"), dict)
            ]
            plateau_state = _compute_plateau_state(
                finish_history,
                submitted_runs_completed=submitted_runs_completed,
                plateau_cfg=plateau_cfg,
            )
            effective_batch_dispersion_weight = _resolve_batch_dispersion_weight(
                batch_dispersion_weight,
                plateau_state=plateau_state,
                plateau_cfg=plateau_cfg,
            )
            if logging_cfg.get("log_candidate_hv_terms", True):
                event_logger.log_named(
                    "plateau_diagnostics",
                    {
                        "batch_idx": batch_idx,
                        "effective_batch_dispersion_weight": effective_batch_dispersion_weight,
                        "diversity_boost_active": bool(plateau_state.get("active")),
                        **plateau_state,
                    },
                )

            proposal_attempts_remaining = proposal_attempt_budget - cumulative_generation_attempts
            attempt_cap = _compute_generation_attempt_cap(
                batch_run_target=batch_run_target,
                duplicate_retry_limit=duplicate_retry_limit,
                proposal_stall_batches=proposal_stall_batches,
                proposal_attempts_remaining=proposal_attempts_remaining,
                stall_retry_multiplier_max=stall_retry_multiplier_max,
            )
            if attempt_cap <= 0:
                stop_reason = "proposal_attempt_budget_exhausted"
                logger.warning(
                    "Stopping after proposal attempt budget exhausted before generation "
                    "(submitted_runs=%s, cap=%s).",
                    submitted_runs_completed,
                    submitted_run_cap,
                )
                break
            gate_active = feasibility_gate_enabled and submitted_runs_completed >= feasibility_gate_warmup_runs

            def _feasibility_gate(row: Dict[str, Any]) -> bool:
                return float(row.get("p_feas", 1.0)) < feasibility_gate_min_p_feas

            candidate_rows, scheduled, generation_attempts, candidate_pool_size = _fill_batch_candidate_rows_direct(
                target_runs=batch_run_target,
                attempt_cap=attempt_cap,
                candidate_builder=candidate_builder_factory(
                    batch_idx,
                    batch_run_target,
                    recent_reference_params,
                    plateau_active=bool(plateau_state.get("active")),
                ),
                decision_reason=decision_reason_label,
                feasibility_gate=_feasibility_gate if gate_active else None,
            )
            routing_summary: Dict[str, Any] = {
                "mode": decision_reason_label,
                "classified_execute": len(candidate_rows),
                "classified_audit": 0,
                "classified_skip": 0,
                "scheduled_execute": len(candidate_rows),
                "scheduled_audit": 0,
                "scheduled_skip": 0,
                "execute_fallback_triggered": False,
                "audit_fallback_triggered": False,
                "plateau_active": bool(plateau_state.get("active")),
                "plateau_reason": str(plateau_state.get("reason")),
                "effective_batch_dispersion_weight": float(effective_batch_dispersion_weight),
                "diversity_boost_active": bool(plateau_state.get("active")),
            }
            total_candidates_considered += candidate_pool_size
            duplicates_in_batch = max(0, generation_attempts - candidate_pool_size)
            cumulative_generation_attempts += generation_attempts
            cumulative_duplicate_candidates += duplicates_in_batch
            event_logger.log_named(
                "duplicate_generation_diagnostics",
                {
                    "batch_idx": batch_idx,
                    "num_generation_attempts": generation_attempts,
                    "num_unique_candidates": len(candidate_rows),
                    "num_duplicates": duplicates_in_batch,
                    "duplicate_rate": (
                        duplicates_in_batch / float(generation_attempts)
                        if generation_attempts
                        else None
                    ),
                    "attempt_cap": attempt_cap,
                    "attempt_cap_hit": generation_attempts >= attempt_cap,
                    "topk_candidates": int((config.get("mcts", {}) or {}).get("topk_candidates", 0)),
                    "selection_new_candidates": int(
                        (config.get("mcts", {}) or {}).get("selection_new_candidates", 0)
                    ),
                    "temperature_generator": float(llm_cfg.get("temperature_generator", 0.5)),
                    "duplicate_retry_limit": duplicate_retry_limit,
                },
            )
            if routing_summary and logging_cfg.get("log_candidate_hv_terms", True):
                event_logger.log_named(
                    "selection_execution_summary",
                    {
                        **routing_summary,
                        **_surrogate_logging_context(policy, anchor_snapshot, config=config),
                    },
                )
            if routing_summary:
                decision_classification_counts["execute"] += int(routing_summary.get("classified_execute", 0) or 0)
                decision_classification_counts["audit"] += int(routing_summary.get("classified_audit", 0) or 0)
                decision_classification_counts["skip"] += int(routing_summary.get("classified_skip", 0) or 0)

            if not candidate_rows:
                zero_candidate_batches += 1
                proposal_stall_batches += 1
                logger.warning(
                    "Zero-candidate batch encountered; continuing refill attempts "
                    "(batch_idx=%s, zero_candidate_streak=%s, proposal_stall_streak=%s, attempts_used=%s/%s).",
                    batch_idx,
                    zero_candidate_batches,
                    proposal_stall_batches,
                    cumulative_generation_attempts,
                    proposal_attempt_budget,
                )
                batch_idx += 1
                continue
            zero_candidate_batches = 0

            candidate_hv_observed_count += len(candidate_rows)
            candidate_positive_hv_count += sum(
                1 for row in candidate_rows if float(row.get("delta_hv_mean") or 0.0) > 0.0
            )
            candidate_expected_positive_hv_count += sum(
                1 for row in candidate_rows if float(row.get("expected_delta_hv_raw") or 0.0) > 0.0
            )
            candidate_expected_delta_hv_history.extend(
                float(row.get("selection_core_raw", row.get("expected_delta_hv_raw", 0.0)) or 0.0)
                for row in candidate_rows
            )

            completed_iter_stats: List[Dict[str, Any]] = []
            futures: List[Tuple[Dict[str, Any], Any, float]] = []

            for row in candidate_rows:
                iter_idx = row["iter_idx"]
                decision = scheduled.get(
                    iter_idx,
                    SurrogateDecision(should_run=False, label="skip", reason="policy_default", feasible=True),
                )
                row["decision"] = decision

                event_logger.log(
                    SurrogatePredEvent(
                        event_type="surrogate_pred",
                        exp_id=event_logger.exp_id,
                        method_id=event_logger.method_id,
                        benchmark_id=event_logger.benchmark_id,
                        seed=event_logger.seed,
                        timestamp=time.time(),
                        iter_idx=iter_idx,
                        leaf_hash=row["leaf_hash"],
                        mu=row["pred_score_raw"],
                        pred_metrics=dict(row["pred_metrics"]),
                        score_normalized=row["pred_score_normalized"],
                        score_normalization_method=row["score_normalization_method"],
                        sigma=row["uncertainty"],
                        audit_score=row["audit_score"],
                        decision=decision.label,  # type: ignore[arg-type]
                        reason=decision.reason,
                        feasible=decision.feasible,
                        pred_time_s=row["pred_time"],
                        hv_mode="leaf_triage",
                        hv_method_tag="mean_delta_hv",
                        delta_hv_mean=row["delta_hv_mean"],
                        expected_delta_hv=row["expected_delta_hv_raw"],
                        expected_delta_hv_score=row["expected_delta_hv_score"],
                        selection_core_score=row["selection_core_score"],
                        selection_core_source=row["selection_core_source"],
                        p_success=row["p_success"],
                        p_clean=row["p_clean"],
                        p_feas=row["p_feas"],
                        p_archive_enter_raw=row["p_archive_enter_raw"],
                        p_archive_enter=row["p_archive_enter"],
                        p_positive_delta_hv_raw=row["p_positive_delta_hv_raw"],
                        p_positive_delta_hv=row["p_positive_delta_hv"],
                        archive_delta_hv_pred_log=row["archive_delta_hv_positive_log"],
                        archive_delta_hv_pred=row["archive_delta_hv_positive_raw"],
                        expected_archive_utility_raw=row["expected_archive_utility_raw"],
                        expected_archive_utility_score=row["expected_archive_utility_score"],
                        archive_utility_model_ready=row["archive_utility_model_ready"],
                        archive_event_score_raw=row["archive_event_score_raw"],
                        archive_event_score=row["archive_event_score"],
                        posterior_sample_count=row["posterior_sample_count"],
                        feasible_sample_fraction=row["feasible_sample_fraction"],
                        positive_hv_sample_fraction=row["positive_hv_sample_fraction"],
                        warmstart_value=None,
                        uncertainty_value=row["uncertainty"],
                        uncertainty_score=row["uncertainty_score"],
                        novelty=row["novelty"],
                        coverage_bonus=row["coverage_bonus"],
                        coverage_score=row["coverage_score"],
                        hv_gain_sigma=row["hv_gain_sigma"],
                        reference_box_violation_rate=row["reference_box_violation_rate"],
                        mean_sample_reference_box_violation_rate=row["mean_sample_reference_box_violation_rate"],
                        anchors_frozen=row["anchors_frozen"],
                        uncertainty_method=row["uncertainty_method"],
                        archive_clean_count=len(global_archive.records),
                        selection_trace=dict(row.get("selection_trace") or {}),
                    )
                )

                future = executor.submit(
                    run_flow_task,
                    row["run_id"],
                    row["params"],
                    flow_dir,
                    args.platform,
                    args.design,
                    base_sdc_path,
                    flow_phases,
                    variant_root,
                    cache_db_path,
                    cache_enabled,
                )
                futures.append((row, future, time.perf_counter()))

            executed_in_batch = 0
            skipped_in_batch = 0

            for row, future, submit_time in futures:
                iter_idx = row["iter_idx"]
                leaf = row["leaf"]
                config_hash = row["leaf_hash"]
                decision = row["decision"]

                mcts.remove_virtual_loss(leaf)
                reserved_config_hashes.discard(config_hash)
                executed_config_hashes.add(config_hash)
                leaf.exhausted = True

                try:
                    success, metrics, faulty_phase_name, run_stats = future.result()
                except Exception as exc:
                    success = False
                    metrics = {}
                    faulty_phase_name = None
                    run_stats = {"failure_reason": f"future_exception:{exc}"}

                executed = True
                executed_in_batch += 1
                full_runs_completed += 1
                submitted_runs_completed += 1
                wall = time.perf_counter() - submit_time
                clock_period = _extract_clock_period(row.get("params"))
                clock_band = _clock_band_key(
                    clock_period,
                    float(epsilon_exploration_cfg.get("clock_band_width", 0.0) or 0.0),
                )
                epsilon_mode = _resolve_epsilon_exploration_mode(epsilon_exploration_cfg)
                if (
                    bool(epsilon_exploration_cfg.get("enabled", False))
                    and epsilon_mode == "clock_band"
                    and clock_band is not None
                ):
                    observed_clock_band_counts[clock_band] = observed_clock_band_counts.get(clock_band, 0) + 1

                run_success = bool(success and isinstance(metrics, dict) and metrics.get("effective_clock_period") is not None)
                run_clean = bool(run_success and isinstance(metrics, dict) and _is_clean_measured(metrics))
                if run_success:
                    measured_score = _compute_reward(metrics, objective_profile)
                    success_score = _compute_success_score(metrics, objective_profile)
                    best_score_so_far = max(best_score_so_far, measured_score)
                    success_count += 1
                    successful_scores.append(float(measured_score))
                else:
                    measured_score = None
                    success_score = None
                    fail_count += 1

                if decision.label == "audit":
                    audit_count += 1
                    if run_success:
                        audit_success_count += 1
                    if run_clean:
                        audit_clean_count += 1
                decision_run_counts[decision.label] = decision_run_counts.get(decision.label, 0) + 1

                anchor_update = None
                if run_success and isinstance(metrics, dict):
                    was_frozen = anchor_box.frozen
                    anchor_update = anchor_box.observe_success(
                        metrics,
                        iter_idx=iter_idx,
                        run_id=row["run_id"],
                    )
                    if anchor_update.get("accepted") and (not was_frozen or anchor_update.get("just_froze")):
                        anchor_snapshot = anchor_box.snapshot()
                        if logging_cfg.get("log_anchor_stats", True):
                            event_logger.log_named(
                                "anchor_diagnostics",
                                {
                                    "iter_idx": iter_idx,
                                    "run_id": row["run_id"],
                                    "anchor_drift": anchor_update.get("anchor_drift"),
                                    **anchor_snapshot,
                                },
                            )

                archive_delta_hv = 0.0
                archive_inserted = False
                normalized_point = None
                measured_point_payload = None
                if run_clean and isinstance(metrics, dict):
                    measured_point_payload = scoring_anchor_box.normalize_point(metrics, clip_to_box=False)
                    archive_update = global_archive.add_measured(
                        metrics=metrics,
                        normalized_objectives=(
                            None
                            if measured_point_payload is None
                            else measured_point_payload["normalized_point"]
                        ),
                        success=True,
                        clean=True,
                        config_hash=config_hash,
                        iter_idx=iter_idx,
                        run_id=row["run_id"],
                        params=row["params"],
                        metadata={
                            "batch_idx": batch_idx,
                            "reference_box_violation_rate": (
                                None
                                if measured_point_payload is None
                                else measured_point_payload["reference_box_violation_rate"]
                            ),
                        },
                    )
                    archive_delta_hv = float(archive_update.get("delta_hv", 0.0) or 0.0)
                    archive_inserted = bool(archive_update.get("inserted", False))
                    if isinstance(archive_update.get("normalized_point"), dict):
                        normalized_point = dict(archive_update["normalized_point"])
                    if archive_delta_hv > 0.0:
                        measured_positive_hv_count += 1
                    if bool(epsilon_exploration_cfg.get("enabled", False)) and epsilon_mode == "objective_space_coverage":
                        weighted_measured_point = _weighted_objective_point(
                            None if measured_point_payload is None else measured_point_payload["normalized_point"],
                            objective_weights=_objective_metric_weights(
                                objective_profile,
                                objective_keys=global_archive.objective_keys,
                            ),
                            objective_keys=global_archive.objective_keys,
                        )
                        objective_cell_key = _objective_cell_key(
                            weighted_measured_point,
                            cell_width=float(epsilon_exploration_cfg.get("objective_cell_width", 0.0) or 0.0),
                        )
                        if objective_cell_key is not None:
                            observed_objective_cell_counts[objective_cell_key] = (
                                observed_objective_cell_counts.get(objective_cell_key, 0) + 1
                            )
                if archive_inserted:
                    decision_archive_hits[decision.label] = decision_archive_hits.get(decision.label, 0) + 1

                surrogate.add_observation(
                    row["params"],
                    metrics if run_success and isinstance(metrics, dict) else None,
                    success=run_success,
                    clean=run_clean,
                    archive_entered=archive_inserted if run_clean else False,
                    delta_hv=archive_delta_hv if run_clean else 0.0,
                )

                faulty_phase_idx = phase_name_to_idx.get(faulty_phase_name) if faulty_phase_name else None
                _backpropagate_runtime_result(
                    mcts,
                    leaf,
                    executed=executed,
                    measured_score=measured_score,
                    success_score=success_score,
                    faulty_phase_idx=faulty_phase_idx,
                    success=run_success,
                    clean=run_clean,
                    normalized_point=normalized_point,
                    delta_hv=archive_delta_hv,
                )

                status = "success" if run_success else "fail"
                if (run_stats or {}).get("failure_reason") == "timeout":
                    status = "timeout"
                if faulty_phase_name:
                    failure_count_by_faulty_phase[faulty_phase_name] = (
                        failure_count_by_faulty_phase.get(faulty_phase_name, 0) + 1
                    )
                if logging_cfg.get("log_candidate_hv_terms", True):
                    event_logger.log_named(
                        "reward_decomposition",
                        {
                            "iter_idx": iter_idx,
                            "run_id": row["run_id"],
                            "leaf_hash": config_hash,
                            "decision_label": decision.label,
                            **_reward_decomposition(
                                metrics if isinstance(metrics, dict) and run_success else None,
                                objective_profile,
                                execution_status=status,
                                faulty_phase=faulty_phase_name,
                            ),
                        },
                    )
                calibration_records.append(
                    {
                        "iter_idx": iter_idx,
                        "batch_idx": batch_idx,
                        "decision_label": decision.label,
                        "decision_reason": decision.reason,
                        "feasibility_prob": row["p_feas"],
                        "pred_score": row["pred_score_normalized"],
                        "pred_score_raw": row["pred_score_raw"],
                        "audit_score": row["audit_score"],
                        "expected_delta_hv_score": row["expected_delta_hv_score"],
                        "selection_core_score": row["selection_core_score"],
                        "selection_core_source": row["selection_core_source"],
                        "p_archive_enter": row["p_archive_enter"],
                        "p_archive_enter_raw": row["p_archive_enter_raw"],
                        "p_positive_delta_hv": row["p_positive_delta_hv"],
                        "p_positive_delta_hv_raw": row["p_positive_delta_hv_raw"],
                        "expected_archive_utility_score": row["expected_archive_utility_score"],
                        "expected_archive_utility_raw": row["expected_archive_utility_raw"],
                        "archive_delta_hv_pred": row["archive_delta_hv_positive_raw"],
                        "archive_event_score": row["archive_event_score"],
                        "archive_event_score_raw": row["archive_event_score_raw"],
                        "hv_gain_sigma": row["hv_gain_sigma"],
                        "score_normalization_method": row["score_normalization_method"],
                        "actual_success": run_success,
                        "actual_clean": run_clean,
                        "actual_final_score": measured_score,
                        "actual_delta_hv": archive_delta_hv if run_clean else None,
                        "actual_archive_entered": archive_inserted if run_clean else False,
                        "actual_status": status,
                    }
                )
                event_logger.log(
                    OrfsRunEvent(
                        event_type="orfs_run",
                        exp_id=event_logger.exp_id,
                        method_id=event_logger.method_id,
                        benchmark_id=event_logger.benchmark_id,
                        seed=event_logger.seed,
                        timestamp=time.time(),
                        iter_idx=iter_idx,
                        leaf_hash=config_hash,
                        run_id=row["run_id"],
                        status=status,  # type: ignore[arg-type]
                        wall_time_s=wall,
                        phase_cache_hits=(run_stats or {}).get("cache_hits"),
                        phase_cache_misses=(run_stats or {}).get("cache_misses"),
                    )
                )
                event_logger.log(
                    TimingEvent(
                        event_type="timing",
                        exp_id=event_logger.exp_id,
                        method_id=event_logger.method_id,
                        benchmark_id=event_logger.benchmark_id,
                        seed=event_logger.seed,
                        timestamp=time.time(),
                        iter_idx=iter_idx,
                        category="orfs",
                        duration_s=wall,
                    )
                )

                constraints_satisfied = bool(
                    run_success
                    and isinstance(metrics, dict)
                    and prediction_satisfies_constraints(metrics, objective_profile, margin=0.0)
                )
                metric_payload = {k: float(v) for k, v in (metrics or {}).items() if isinstance(v, (int, float))}
                score_for_log = measured_score if measured_score is not None else -10.0
                event_logger.log(
                    ScoreEvent(
                        event_type="score",
                        exp_id=event_logger.exp_id,
                        method_id=event_logger.method_id,
                        benchmark_id=event_logger.benchmark_id,
                        seed=event_logger.seed,
                        timestamp=time.time(),
                        iter_idx=iter_idx,
                        leaf_hash=config_hash,
                        run_id=row["run_id"],
                        score=score_for_log,
                        metrics=metric_payload,
                        is_measured=True,
                        best_so_far=best_score_so_far if best_score_so_far != float("-inf") else score_for_log,
                        full_runs_completed=full_runs_completed,
                        elapsed_wall_s=time.perf_counter() - run_start_time,
                        constraints_satisfied=constraints_satisfied,
                        clean_feasible=run_clean,
                        archive_hv=global_archive.hypervolume(),
                        delta_hv=archive_delta_hv,
                    )
                )

                if run_success and measured_score is not None:
                    finish_history.append(
                        {
                            "timestamp": datetime.utcnow().isoformat() + "Z",
                            "score": measured_score,
                            "metrics": metrics,
                            "params": row["params"],
                            "run_id": row["run_id"],
                            "variant": variant_root,
                            "clean_feasible": run_clean,
                            "delta_hv": archive_delta_hv,
                            "archive_inserted": archive_inserted,
                            "archive_size": len(global_archive.records),
                            "archive_hv": global_archive.hypervolume(),
                            "iter_idx": iter_idx,
                        }
                    )

                iter_record = {
                    "iter_idx": iter_idx,
                    "batch_idx": batch_idx,
                    "selected_leaf_hash": row["leaf_hash"],
                    "selected_phase_idx": leaf.phase_idx,
                    "selected_depth": leaf.phase_idx,
                    "selection_duplicates_in_iter": 0,
                    "selection_time_s": row["selection_time_s"],
                    "generator_k": (row["generator_stats"] or {}).get("requested_k"),
                    "generator_unique_count": (row["generator_stats"] or {}).get("unique_count"),
                    "generator_total_returned": (row["generator_stats"] or {}).get("returned_total"),
                    "candidate_pool_size": row.get("candidate_pool_size"),
                    "candidate_pool_unused": row.get("candidate_pool_unused"),
                    "surrogate_mu": row["pred_score_raw"],
                    "surrogate_pred_metrics": dict(row["pred_metrics"]),
                    "surrogate_score_normalized": row["pred_score_normalized"],
                    "surrogate_score_normalization_method": row["score_normalization_method"],
                    "surrogate_sigma": row["uncertainty"],
                    "surrogate_audit_score": row["audit_score"],
                    "surrogate_weight": None,
                    "surrogate_decision": decision.label,
                    "surrogate_is_audit": decision.label == "audit",
                    "surrogate_reason": decision.reason,
                    "surrogate_feasible": decision.feasible,
                    "surrogate_hv_mode": "leaf_triage",
                    "surrogate_hv_method_tag": "mean_delta_hv",
                    "surrogate_delta_hv_mean": row["delta_hv_mean"],
                    "surrogate_expected_delta_hv": row["expected_delta_hv_raw"],
                    "surrogate_expected_delta_hv_score": row["expected_delta_hv_score"],
                    "surrogate_selection_core_score": row["selection_core_score"],
                    "surrogate_selection_core_source": row["selection_core_source"],
                    "surrogate_hv_gain_sigma": row["hv_gain_sigma"],
                    "surrogate_posterior_sample_count": row["posterior_sample_count"],
                    "surrogate_feasible_sample_fraction": row["feasible_sample_fraction"],
                    "surrogate_positive_hv_sample_fraction": row["positive_hv_sample_fraction"],
                    "surrogate_p_success": row["p_success"],
                    "surrogate_p_clean": row["p_clean"],
                    "surrogate_p_feas": row["p_feas"],
                    "surrogate_p_archive_enter_raw": row["p_archive_enter_raw"],
                    "surrogate_p_archive_enter": row["p_archive_enter"],
                    "surrogate_p_positive_delta_hv_raw": row["p_positive_delta_hv_raw"],
                    "surrogate_p_positive_delta_hv": row["p_positive_delta_hv"],
                    "surrogate_archive_delta_hv_pred_log": row["archive_delta_hv_positive_log"],
                    "surrogate_archive_delta_hv_pred": row["archive_delta_hv_positive_raw"],
                    "surrogate_expected_archive_utility_raw": row["expected_archive_utility_raw"],
                    "surrogate_expected_archive_utility_score": row["expected_archive_utility_score"],
                    "surrogate_archive_utility_model_ready": row["archive_utility_model_ready"],
                    "surrogate_archive_event_score_raw": row["archive_event_score_raw"],
                    "surrogate_archive_event_score": row["archive_event_score"],
                    "surrogate_warm_start": None,
                    "surrogate_uncertainty_value": row["uncertainty"],
                    "surrogate_uncertainty_score": row["uncertainty_score"],
                    "surrogate_novelty": row["novelty"],
                    "surrogate_coverage_bonus": row["coverage_bonus"],
                    "surrogate_coverage_score": row["coverage_score"],
                    "surrogate_reference_box_violation_rate": row["reference_box_violation_rate"],
                    "surrogate_mean_sample_reference_box_violation_rate": row[
                        "mean_sample_reference_box_violation_rate"
                    ],
                    "normalization_anchors_frozen": anchor_box.frozen,
                    "surrogate_uncertainty_method": row["uncertainty_method"],
                    "surrogate_archive_clean_count": len(global_archive.records),
                    "surrogate_audit_trigger": decision.reason if decision.label == "audit" else None,
                    "surrogate_calibration_error": None,
                    "unique_leaf_ratio_in_batch": row["unique_leaf_ratio_in_batch"],
                    "orfs_executed": True,
                    "orfs_status": status,
                    "orfs_fail_stage": faulty_phase_name,
                    "orfs_wall_time_s": wall,
                    "cache_hits": (run_stats or {}).get("cache_hits"),
                    "cache_misses": (run_stats or {}).get("cache_misses"),
                    "score_measured": measured_score,
                    "score_predicted": row["pred_score_raw"],
                    "score_predicted_normalized": row["pred_score_normalized"],
                    "best_so_far_measured": best_score_so_far if best_score_so_far != float("-inf") else None,
                    "full_runs_completed": full_runs_completed,
                    "skipped_runs_completed": skipped_runs_completed,
                    "success_count": success_count,
                    "fail_count": fail_count,
                    "constraints_satisfied": constraints_satisfied,
                    "clean_feasible": run_clean,
                    "archive_size": len(global_archive.records),
                    "archive_hv": global_archive.hypervolume(),
                    "delta_hv_measured": archive_delta_hv if run_clean else None,
                    "archive_entered": archive_inserted if run_clean else False,
                    "cache_hit_phases": (run_stats or {}).get("cache_hit_phases"),
                    "resumed_from_phase": (run_stats or {}).get("resumed_from_phase"),
                    "phase_runtime_s": (run_stats or {}).get("phase_runtime_s"),
                    "total_phase_runtime_s": (run_stats or {}).get("total_phase_runtime_s"),
                    "selection_trace": dict(row.get("selection_trace") or {}),
                }
                event_logger.log(
                    IterMetricsEvent(
                        event_type="iter_metrics",
                        exp_id=event_logger.exp_id,
                        method_id=event_logger.method_id,
                        benchmark_id=event_logger.benchmark_id,
                        seed=event_logger.seed,
                        timestamp=time.time(),
                        **iter_record,
                    )
                )
                if wandb_logger:
                    wandb_logger.log_iteration(
                        iter_record,
                        best_score_so_far if best_score_so_far != float("-inf") else None,
                        score=score_for_log,
                        metrics=metrics if isinstance(metrics, dict) else None,
                    )
                completed_iter_stats.append(iter_record)

            if surrogate_screening_enabled:
                surrogate.retrain()

            submitted_in_batch = executed_in_batch
            success_rate_batch = (
                sum(1 for rec in completed_iter_stats if rec.get("orfs_status") == "success") / executed_in_batch
                if executed_in_batch
                else None
            )
            failure_hist: Dict[str, int] = {}
            cache_hits_sum = 0
            cache_misses_sum = 0
            for rec in completed_iter_stats:
                stage = rec.get("orfs_fail_stage")
                if stage:
                    failure_hist[stage] = failure_hist.get(stage, 0) + 1
                cache_hits_sum += int(rec.get("cache_hits") or 0)
                cache_misses_sum += int(rec.get("cache_misses") or 0)
            cache_hit_ratio = None
            if cache_hits_sum + cache_misses_sum > 0:
                cache_hit_ratio = cache_hits_sum / float(cache_hits_sum + cache_misses_sum)
            best_score_batch = max(
                (rec.get("score_measured") for rec in completed_iter_stats if rec.get("score_measured") is not None),
                default=None,
            )
            unique_ratios = [
                rec.get("unique_leaf_ratio_in_batch")
                for rec in completed_iter_stats
                if rec.get("unique_leaf_ratio_in_batch") is not None
            ]
            event_logger.log(
                BatchMetricsEvent(
                    event_type="batch_metrics",
                    exp_id=event_logger.exp_id,
                    method_id=event_logger.method_id,
                    benchmark_id=event_logger.benchmark_id,
                    seed=event_logger.seed,
                    timestamp=time.time(),
                    batch_idx=batch_idx,
                    parallel_runs=args.parallel,
                    unique_leaf_ratio=(sum(unique_ratios) / len(unique_ratios)) if unique_ratios else None,
                    duplicates_in_batch=duplicates_in_batch,
                    success_rate_batch=success_rate_batch,
                    failure_stage_histogram=failure_hist,
                    cache_hit_ratio=cache_hit_ratio,
                    best_score_batch=best_score_batch,
                    best_score_global=best_score_so_far if best_score_so_far != float("-inf") else None,
                    considered_candidates_in_batch=len(candidate_rows),
                    execute_candidates_in_batch=int(routing_summary.get("classified_execute", 0) or 0),
                    audit_candidates_in_batch=int(routing_summary.get("classified_audit", 0) or 0),
                    skip_candidates_in_batch=int(routing_summary.get("classified_skip", 0) or 0),
                    execute_fallback_triggered=bool(routing_summary.get("execute_fallback_triggered", False)),
                    audit_fallback_triggered=bool(routing_summary.get("audit_fallback_triggered", False)),
                    submitted_in_batch=submitted_in_batch,
                    executed_in_batch=executed_in_batch,
                    skipped_in_batch=skipped_in_batch,
                )
            )
            if wandb_logger:
                wandb_logger.log_batch(
                    batch_idx=batch_idx,
                    batch_metrics={
                        "success_rate": success_rate_batch,
                        "duplicates": duplicates_in_batch,
                        "unique_leaf_ratio": (sum(unique_ratios) / len(unique_ratios)) if unique_ratios else None,
                        "best_score_batch": best_score_batch,
                        "best_score_global": best_score_so_far if best_score_so_far != float("-inf") else None,
                        "considered": len(candidate_rows),
                        "execute_candidates": int(routing_summary.get("classified_execute", 0) or 0),
                        "audit_candidates": int(routing_summary.get("classified_audit", 0) or 0),
                        "skip_candidates": int(routing_summary.get("classified_skip", 0) or 0),
                        "execute_fallback_triggered": bool(routing_summary.get("execute_fallback_triggered", False)),
                        "audit_fallback_triggered": bool(routing_summary.get("audit_fallback_triggered", False)),
                        "submitted": submitted_in_batch,
                        "executed": executed_in_batch,
                        "skipped": skipped_in_batch,
                        "cache_hit_ratio": cache_hit_ratio,
                    },
                    failure_hist=failure_hist,
                )

            event_logger.log_named(
                "calibration_summary",
                {
                    "batch_idx": batch_idx,
                    **_summarize_calibration(calibration_records),
                },
            )
            tree_phase_summary = _tree_phase_summary(root)
            event_logger.log_named(
                "phase_failure_summary",
                {
                    "batch_idx": batch_idx,
                    "visits_by_phase": {
                        phase: stats["visits"]
                        for phase, stats in tree_phase_summary.items()
                    },
                    "n_real_by_phase": {
                        phase: stats["n_real"]
                        for phase, stats in tree_phase_summary.items()
                    },
                    "mean_Q_real_by_phase": {
                        phase: stats["mean_Q_real"]
                        for phase, stats in tree_phase_summary.items()
                    },
                    "failure_count_by_faulty_phase": dict(failure_count_by_faulty_phase),
                },
            )

            while (
                next_checkpoint_idx < len(checkpoint_targets)
                and submitted_runs_completed >= checkpoint_targets[next_checkpoint_idx]
            ):
                search_snapshot = mcts.diagnostics_snapshot()
                if logging_cfg.get("log_archive_hv_curve", True):
                    event_logger.log_named(
                        "checkpoint_summary",
                        {
                            "checkpoint_runs": checkpoint_targets[next_checkpoint_idx],
                            "submitted_run_cap": submitted_run_cap,
                            "batch_idx": batch_idx,
                            "best_final_score_so_far": (
                                best_score_so_far if best_score_so_far != float("-inf") else None
                            ),
                            "normalization_anchors_frozen": anchor_box.frozen,
                            "normalization_anchor_drift": anchor_box.last_anchor_drift,
                            "success_score_quantiles": _score_quantiles(successful_scores),
                            "failure_rate": (
                                fail_count / float(submitted_runs_completed)
                                if submitted_runs_completed
                                else None
                            ),
                            "candidate_delta_hv_mean_positive_ratio": (
                                candidate_positive_hv_count / float(candidate_hv_observed_count)
                                if candidate_hv_observed_count
                                else None
                            ),
                            "candidate_expected_delta_hv_positive_ratio": (
                                candidate_expected_positive_hv_count / float(candidate_hv_observed_count)
                                if candidate_hv_observed_count
                                else None
                            ),
                            "measured_delta_hv_positive_ratio": (
                                measured_positive_hv_count / float(max(1, global_archive.measured_clean_points))
                                if global_archive.measured_clean_points
                                else None
                            ),
                            "decision_hit_rates": {
                                label: (
                                    decision_archive_hits.get(label, 0) / float(count)
                                    if count
                                    else None
                                )
                                for label, count in decision_run_counts.items()
                            },
                            "root_new_child_selection_rate": search_snapshot["root_new_child_selection_rate"],
                            "root_active_children": search_snapshot["root_active_children"],
                            "pw_block_rate": search_snapshot["pw_block_rate"],
                            "selection_both_present_events": search_snapshot["selection_both_present_events"],
                            "selection_both_present_root_events": search_snapshot[
                                "selection_both_present_root_events"
                            ],
                            "selection_selected_new_rate_when_both_present": search_snapshot[
                                "selection_selected_new_rate_when_both_present"
                            ],
                            "selection_selected_new_rate_when_both_present_root": search_snapshot[
                                "selection_selected_new_rate_when_both_present_root"
                            ],
                            "selection_avg_pool_new_fraction_when_both_present": search_snapshot[
                                "selection_avg_pool_new_fraction_when_both_present"
                            ],
                            "selection_avg_best_new_minus_best_existing": search_snapshot[
                                "selection_avg_best_new_minus_best_existing"
                            ],
                            "selection_avg_selected_minus_best_other_kind": search_snapshot[
                                "selection_avg_selected_minus_best_other_kind"
                            ],
                            "selection_eval_rate": search_snapshot["selection_eval_rate"],
                            "selection_selected_existing_with_occupancy_bonus_events": search_snapshot[
                                "selection_selected_existing_with_occupancy_bonus_events"
                            ],
                            "selection_selected_existing_with_occupancy_bonus_rate": search_snapshot[
                                "selection_selected_existing_with_occupancy_bonus_rate"
                            ],
                            "selection_occupancy_flip_candidate_events": search_snapshot[
                                "selection_occupancy_flip_candidate_events"
                            ],
                            "selection_occupancy_flip_candidate_root_events": search_snapshot[
                                "selection_occupancy_flip_candidate_root_events"
                            ],
                            "selection_occupancy_flip_candidate_rate": search_snapshot[
                                "selection_occupancy_flip_candidate_rate"
                            ],
                            "selection_occupancy_flip_kind_events": search_snapshot[
                                "selection_occupancy_flip_kind_events"
                            ],
                            "selection_occupancy_flip_kind_root_events": search_snapshot[
                                "selection_occupancy_flip_kind_root_events"
                            ],
                            "selection_occupancy_flip_kind_rate": search_snapshot[
                                "selection_occupancy_flip_kind_rate"
                            ],
                            "selection_occupancy_flip_kind_root_rate": search_snapshot[
                                "selection_occupancy_flip_kind_root_rate"
                            ],
                            "selection_avg_selected_occupancy_bonus": search_snapshot[
                                "selection_avg_selected_occupancy_bonus"
                            ],
                            "selection_avg_selected_existing_occupancy_bonus": search_snapshot[
                                "selection_avg_selected_existing_occupancy_bonus"
                            ],
                            "selection_existing_wins_despite_best_new_higher_count": search_snapshot[
                                "selection_existing_wins_despite_best_new_higher_count"
                            ],
                            "selection_new_wins_despite_best_existing_higher_count": search_snapshot[
                                "selection_new_wins_despite_best_existing_higher_count"
                            ],
                            "selection_near_tie_events": search_snapshot["selection_near_tie_events"],
                            "selection_kind_by_parent_phase": search_snapshot[
                                "selection_kind_by_parent_phase"
                            ],
                            "duplicate_rate": (
                                cumulative_duplicate_candidates / float(cumulative_generation_attempts)
                                if cumulative_generation_attempts
                                else None
                            ),
                            "stop_reason_so_far": stop_reason,
                        },
                    )
                next_checkpoint_idx += 1

            if submitted_in_batch == 0:
                zero_submit_batches += 1
                proposal_stall_batches += 1
                logger.warning(
                    "Zero-submit batch encountered; continuing refill attempts "
                    "(batch_idx=%s, zero_submit_streak=%s, proposal_stall_streak=%s, screened=%s/%s).",
                    batch_idx,
                    zero_submit_batches,
                    proposal_stall_batches,
                    total_candidates_considered,
                    screened_candidate_budget,
                )
            else:
                zero_submit_batches = 0
                proposal_stall_batches = 0
            batch_idx += 1

    if (
        scoring_anchor_box.legacy_mode == "empirical_per_metric"
        and scoring_anchor_box.frozen
        and bool(normalization_cfg.get("recompute_hv_history_after_freeze", True))
    ):
        finish_history, replay_archive = _recompute_finish_history_with_frozen_anchors(
            finish_history,
            anchor_box=scoring_anchor_box,
            objective_keys=global_archive.objective_keys,
        )
        measured_positive_hv_count = sum(
            1 for row in finish_history if float(row.get("delta_hv", 0.0) or 0.0) > 0.0
        )
        if logging_cfg.get("log_anchor_stats", True):
            event_logger.log_named(
                "anchor_diagnostics",
                {
                    "iter_idx": full_runs_completed,
                    "run_id": "freeze_reprojection",
                    "anchor_drift": scoring_anchor_box.last_anchor_drift,
                    "recomputed_hv_history_after_freeze": True,
                    "replayed_archive_hv": replay_archive.hypervolume(),
                    "replayed_archive_size": len(replay_archive.records),
                    **scoring_anchor_box.snapshot(),
                },
            )

    finish_history.sort(key=lambda entry: entry.get("timestamp", ""))
    tree_payload = mcts.serialize_tree()
    with open(results_path / "phase_results.json", "w") as handle:
        json.dump({"finish_history": finish_history, "node_tree": tree_payload}, handle, indent=2)
    mcts.export_tree(results_path / "mcts_tree.json")

    with open(results_path / "archive_summary.json", "w") as handle:
        json.dump(
            {
                "anchor_mode": global_archive.anchor_mode,
                "anchor_source": global_archive.anchor_source,
                "anchors_frozen": global_archive.anchors_frozen,
                "objective_keys": list(global_archive.objective_keys),
                "ideal_point": dict(global_archive.ideal_point or {}),
                "reference_point": dict(global_archive.reference_point or {}),
                "anchor_snapshot": scoring_anchor_box.snapshot(),
                "empirical_anchor_snapshot": anchor_box.snapshot(),
                "hv_method_tag": "mean_delta_hv",
                "archive_hv": global_archive.hypervolume(),
                "archive_size": len(global_archive.records),
                "measured_attempts": global_archive.measured_attempts,
                "measured_clean_points": global_archive.measured_clean_points,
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
                    for row in finish_history
                ],
                "records": [
                    {
                        "run_id": rec.run_id,
                        "iter_idx": rec.iter_idx,
                        "config_hash": rec.config_hash,
                        "objectives": rec.objectives,
                        "metrics": rec.metrics,
                        "params": rec.params,
                        "metadata": rec.metadata,
                    }
                    for rec in global_archive.records
                ],
            },
            handle,
            indent=2,
        )

    final_search_snapshot = mcts.diagnostics_snapshot()
    final_tree_phase_summary = _tree_phase_summary(root)
    run_summary = {
        "exp_id": event_logger.exp_id,
        "method_id": event_logger.method_id,
        "benchmark_id": event_logger.benchmark_id,
        "seed": event_logger.seed,
        "objective_mode": "utility_plus_objective_coverage",
        "objective_input_mode": objective_profile.input_mode,
        "objective_raw_goal": objective_profile.raw_goal,
        "objective_constraints": objective_profile.constraints,
        "archive_objective_keys": list(global_archive.objective_keys),
        "baseline_metrics": baseline_metrics,
        "submitted_run_cap": submitted_run_cap,
        "total_full_runs": full_runs_completed,
        "total_submitted_runs": submitted_runs_completed,
        "total_skipped_runs": skipped_runs_completed,
        "total_candidates_considered": total_candidates_considered,
        "total_generation_attempts": cumulative_generation_attempts,
        "total_duplicate_candidates": cumulative_duplicate_candidates,
        "success_count": success_count,
        "fail_count": fail_count,
        "stop_reason": stop_reason,
        "proposal_attempt_budget": proposal_attempt_budget,
        "screened_candidate_budget": screened_candidate_budget,
        "stall_retry_multiplier_max": stall_retry_multiplier_max,
        "final_zero_candidate_streak": zero_candidate_batches,
        "final_zero_submit_streak": zero_submit_batches,
        "final_proposal_stall_streak": proposal_stall_batches,
        "best_score": float(best_score_so_far) if best_score_so_far != float("-inf") else None,
        "archive_hv": global_archive.hypervolume(),
        "archive_size": len(global_archive.records),
        "measured_clean_points": global_archive.measured_clean_points,
        "hv_scoring_anchor_mode": global_archive.anchor_mode,
        "hv_scoring_anchor_source": global_archive.anchor_source,
        "hv_scoring_anchors_frozen": global_archive.anchors_frozen,
        "hv_scoring_ideal_point": dict(global_archive.ideal_point or {}),
        "hv_scoring_reference_point": dict(global_archive.reference_point or {}),
        "normalization_anchor_mode": anchor_box.snapshot()["hv_anchor_mode"],
        "normalization_anchor_source": anchor_box.anchor_source,
        "normalization_anchors_frozen": anchor_box.frozen,
        "normalization_anchor_stats_pool_size": anchor_box.stats_pool_size,
        "normalization_anchor_drift": anchor_box.last_anchor_drift,
        "normalization_ideal_point": anchor_box.ideal_point,
        "normalization_reference_point": anchor_box.reference_point,
        "hv_method_tag": "mean_delta_hv",
        **_ablation_logging_context(config),
        **_surrogate_logging_context(policy, anchor_box.snapshot(), config=config),
        "candidate_delta_hv_mean_positive_ratio": (
            candidate_positive_hv_count / float(candidate_hv_observed_count)
            if candidate_hv_observed_count
            else None
        ),
        "candidate_expected_delta_hv_positive_ratio": (
            candidate_expected_positive_hv_count / float(candidate_hv_observed_count)
            if candidate_hv_observed_count
            else None
        ),
        "measured_delta_hv_positive_ratio": (
            measured_positive_hv_count / float(max(1, global_archive.measured_clean_points))
            if global_archive.measured_clean_points
            else None
        ),
        "decision_hit_rates": {
            label: (
                decision_archive_hits.get(label, 0) / float(count)
                if count
                else None
            )
            for label, count in decision_run_counts.items()
        },
        "decision_classification_counts": dict(decision_classification_counts),
        "decision_execution_counts": dict(decision_run_counts),
        "audit_count": audit_count,
        "audit_success_count": audit_success_count,
        "audit_clean_count": audit_clean_count,
        "audit_hit_rate": (audit_success_count / audit_count) if audit_count else None,
        "audit_clean_feasible_rate": (audit_clean_count / audit_count) if audit_count else None,
        "calibration_summary": _summarize_calibration(calibration_records),
        "elapsed_wall_s": time.perf_counter() - run_start_time,
        "root_new_child_selection_rate": final_search_snapshot["root_new_child_selection_rate"],
        "root_active_children": final_search_snapshot["root_active_children"],
        "pw_block_rate": final_search_snapshot["pw_block_rate"],
        "selection_both_present_events": final_search_snapshot["selection_both_present_events"],
        "selection_both_present_root_events": final_search_snapshot["selection_both_present_root_events"],
        "selection_selected_new_when_both_present": final_search_snapshot[
            "selection_selected_new_when_both_present"
        ],
        "selection_selected_existing_when_both_present": final_search_snapshot[
            "selection_selected_existing_when_both_present"
        ],
        "selection_selected_new_rate_when_both_present": final_search_snapshot[
            "selection_selected_new_rate_when_both_present"
        ],
        "selection_selected_new_rate_when_both_present_root": final_search_snapshot[
            "selection_selected_new_rate_when_both_present_root"
        ],
        "selection_avg_pool_new_fraction_when_both_present": final_search_snapshot[
            "selection_avg_pool_new_fraction_when_both_present"
        ],
        "selection_avg_best_new_minus_best_existing": final_search_snapshot[
            "selection_avg_best_new_minus_best_existing"
        ],
        "selection_avg_selected_minus_best_other_kind": final_search_snapshot[
            "selection_avg_selected_minus_best_other_kind"
        ],
        "selection_eval_events": final_search_snapshot["selection_eval_events"],
        "selection_eval_rate": final_search_snapshot["selection_eval_rate"],
        "selection_selected_existing_with_occupancy_bonus_events": final_search_snapshot[
            "selection_selected_existing_with_occupancy_bonus_events"
        ],
        "selection_selected_existing_with_occupancy_bonus_rate": final_search_snapshot[
            "selection_selected_existing_with_occupancy_bonus_rate"
        ],
        "selection_occupancy_flip_candidate_events": final_search_snapshot[
            "selection_occupancy_flip_candidate_events"
        ],
        "selection_occupancy_flip_candidate_root_events": final_search_snapshot[
            "selection_occupancy_flip_candidate_root_events"
        ],
        "selection_occupancy_flip_candidate_rate": final_search_snapshot[
            "selection_occupancy_flip_candidate_rate"
        ],
        "selection_occupancy_flip_kind_events": final_search_snapshot[
            "selection_occupancy_flip_kind_events"
        ],
        "selection_occupancy_flip_kind_root_events": final_search_snapshot[
            "selection_occupancy_flip_kind_root_events"
        ],
        "selection_occupancy_flip_kind_rate": final_search_snapshot[
            "selection_occupancy_flip_kind_rate"
        ],
        "selection_occupancy_flip_kind_root_rate": final_search_snapshot[
            "selection_occupancy_flip_kind_root_rate"
        ],
        "selection_avg_selected_occupancy_bonus": final_search_snapshot[
            "selection_avg_selected_occupancy_bonus"
        ],
        "selection_avg_selected_existing_occupancy_bonus": final_search_snapshot[
            "selection_avg_selected_existing_occupancy_bonus"
        ],
        "selection_existing_wins_despite_best_new_higher_count": final_search_snapshot[
            "selection_existing_wins_despite_best_new_higher_count"
        ],
        "selection_new_wins_despite_best_existing_higher_count": final_search_snapshot[
            "selection_new_wins_despite_best_existing_higher_count"
        ],
        "selection_near_tie_events": final_search_snapshot["selection_near_tie_events"],
        "selection_kind_by_parent_phase": final_search_snapshot["selection_kind_by_parent_phase"],
        "tree_phase_summary": final_tree_phase_summary,
        "tree_visits_by_phase": {
            phase: stats["visits"]
            for phase, stats in final_tree_phase_summary.items()
        },
        "tree_n_real_by_phase": {
            phase: stats["n_real"]
            for phase, stats in final_tree_phase_summary.items()
        },
        "tree_mean_q_real_by_phase": {
            phase: stats["mean_Q_real"]
            for phase, stats in final_tree_phase_summary.items()
        },
    }
    with open(results_path / "run_summary.json", "w") as handle:
        json.dump(run_summary, handle, indent=2)
    if wandb_logger:
        wandb_logger.log_summary(run_summary)
    event_logger.log_named(
        "controller_stop",
        {
            "stop_reason": stop_reason,
            "submitted_run_cap": submitted_run_cap,
            "total_submitted_runs": submitted_runs_completed,
            "total_generation_attempts": cumulative_generation_attempts,
            "total_candidates_considered": total_candidates_considered,
            "proposal_attempt_budget": proposal_attempt_budget,
            "screened_candidate_budget": screened_candidate_budget,
            "final_zero_candidate_streak": zero_candidate_batches,
            "final_zero_submit_streak": zero_submit_batches,
            "final_proposal_stall_streak": proposal_stall_batches,
        },
    )

    event_logger.log(
        RunCompletedEvent(
            event_type="run_completed",
            exp_id=event_logger.exp_id,
            method_id=event_logger.method_id,
            benchmark_id=event_logger.benchmark_id,
            seed=event_logger.seed,
            timestamp=time.time(),
            total_full_runs=full_runs_completed,
            total_submitted_runs=submitted_runs_completed,
            best_score=float(best_score_so_far) if best_score_so_far != float("-inf") else float("nan"),
            elapsed_wall_s=time.perf_counter() - run_start_time,
        )
    )
