from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


FAILURE_SCORE_SENTINEL = -10.0


@dataclass
class ObjectiveProfile:
    input_mode: str
    raw_goal: Optional[str] = None
    raw_weights: Optional[Dict[str, float]] = None
    priorities: Dict[str, float] = field(default_factory=dict)
    constraints: Dict[str, Dict[str, float]] = field(default_factory=dict)
    directions: Dict[str, str] = field(
        default_factory=lambda: {
            "power": "minimize",
            "timing": "minimize",
            "area": "minimize",
            "drv": "minimize",
        }
    )
    tradeoff_description: str = ""
    references: Dict[str, float] = field(default_factory=dict)


OBJECTIVE_PRESETS: Dict[str, Dict[str, float]] = {
    "balance": {"power": 1.0, "timing": 1.0, "area": 1.0},
    "power_only": {"power": 1.0, "timing": 0.0, "area": 0.0},
    "clock_only": {"power": 0.0, "timing": 1.0, "area": 0.0},
    "area_only": {"power": 0.0, "timing": 0.0, "area": 1.0},
}

OBJECTIVE_PRESET_IDS: Tuple[str, ...] = tuple(OBJECTIVE_PRESETS.keys())


def get_objective_weights(objective_id: str) -> Dict[str, float]:
    weights = OBJECTIVE_PRESETS.get(objective_id)
    if weights is None:
        supported = ", ".join(OBJECTIVE_PRESET_IDS)
        raise ValueError(f"Unknown objective preset '{objective_id}'. Supported presets: {supported}")
    return dict(weights)


def build_objective_profile(
    *,
    weights: Dict[str, float],
    constraints: Optional[Dict[str, Dict[str, float]]] = None,
    tradeoff_description: str,
    references: Optional[Dict[str, Optional[float]]] = None,
) -> ObjectiveProfile:
    total = sum(weights.values())
    normalized = (
        {key: value / total for key, value in weights.items()}
        if total > 0
        else {"power": 1.0 / 3.0, "timing": 1.0 / 3.0, "area": 1.0 / 3.0}
    )
    refs = {key: float(value) for key, value in (references or {}).items() if value is not None}
    return ObjectiveProfile(
        input_mode="manual",
        raw_weights=dict(weights),
        priorities=normalized,
        constraints=dict(constraints or {}),
        tradeoff_description=tradeoff_description,
        references=refs,
    )


def _metric_value(metrics: Dict[str, float], metric: str) -> Optional[float]:
    if metric == "timing":
        actual = metrics.get("timing")
        if actual is None:
            actual = metrics.get("effective_clock_period")
        return None if actual is None else float(actual)
    actual = metrics.get(metric)
    return None if actual is None else float(actual)


def calculate_score(metrics: Optional[Dict[str, float]], profile: ObjectiveProfile) -> float:
    if not metrics:
        return FAILURE_SCORE_SENTINEL

    score = 0.0
    for metric in ("power", "timing", "area"):
        if metric not in profile.priorities:
            continue
        ref = profile.references.get(metric)
        actual = _metric_value(metrics, metric)
        priority = profile.priorities.get(metric, 0.0)
        if ref is None or actual is None:
            continue
        if abs(ref) < 1e-9:
            improvement = 0.0 if abs(actual) < 1e-9 else -1.0
        else:
            improvement = (ref - actual) / ref
        weighted = priority * improvement
        constraint = profile.constraints.get(metric, {})
        if "max" in constraint and actual > constraint["max"]:
            violation = (actual - constraint["max"]) / constraint["max"]
            weighted -= 10.0 * violation
        if "min" in constraint and actual < constraint["min"]:
            violation = (constraint["min"] - actual) / constraint["min"]
            weighted -= 10.0 * violation
        score += weighted

    drv_count = metrics.get("drc", 0) or 0
    if "drv" in profile.constraints:
        max_drv = profile.constraints["drv"].get("max", 0)
        if drv_count > max_drv:
            score -= 10.0 * (drv_count - max_drv)
    return score / (1 + 0.5 * drv_count)


def calculate_weighted_improvement_score(
    metrics: Optional[Dict[str, float]],
    profile: ObjectiveProfile,
) -> float:
    if not metrics:
        return 0.0

    score = 0.0
    for metric in ("power", "timing", "area"):
        if metric not in profile.priorities:
            continue
        ref = profile.references.get(metric)
        actual = _metric_value(metrics, metric)
        priority = profile.priorities.get(metric, 0.0)
        if ref is None or actual is None:
            continue
        if abs(ref) < 1e-9:
            improvement = 0.0 if abs(actual) < 1e-9 else -1.0
        else:
            improvement = (ref - actual) / ref
        score += priority * improvement
    return score


def calculate_raw_objective(metrics: Optional[Dict[str, float]], profile: ObjectiveProfile) -> Optional[float]:
    if not metrics:
        return None
    return calculate_weighted_improvement_score(metrics, profile)


def calculate_pilot_report_score(metrics: Optional[Dict[str, float]], profile: ObjectiveProfile) -> float:
    return calculate_score(metrics, profile)
