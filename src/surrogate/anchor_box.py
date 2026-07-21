from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


OBJECTIVE_KEYS: Tuple[str, str, str] = ("power", "effective_clock_period", "area")
NORMALIZED_REFERENCE_POINT: Dict[str, float] = {
    "power": 1.0,
    "effective_clock_period": 1.0,
    "area": 1.0,
}
DEPRECATED_HV_KEYS: Tuple[str, ...] = (
    "ideal_scale",
    "reference_scale",
    "fixed_ideal_point",
    "fixed_reference_point",
)


def _safe_float(value: Any) -> Optional[float]:
    try:
        cast = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cast):
        return None
    return cast


def _objective_value(metrics: Mapping[str, Any], key: str) -> Optional[float]:
    if key == "effective_clock_period":
        return _safe_float(metrics.get("effective_clock_period", metrics.get("timing")))
    return _safe_float(metrics.get(key))


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("Percentile requires at least one value.")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * max(0.0, min(1.0, float(q)))
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return (ordered[lower] * (1.0 - weight)) + (ordered[upper] * weight)


@dataclass
class AnchorStatsPool:
    objective_keys: Tuple[str, ...] = OBJECTIVE_KEYS
    points: List[Dict[str, float]] = field(default_factory=list)

    def append(self, metrics: Mapping[str, Any], *, require_finite: bool = True) -> bool:
        point: Dict[str, float] = {}
        for key in self.objective_keys:
            value = _objective_value(metrics, key)
            if value is None:
                return False if require_finite else False
            point[key] = value
        self.points.append(point)
        return True

    def values_for(self, key: str) -> List[float]:
        return [point[key] for point in self.points if key in point]

    @property
    def size(self) -> int:
        return len(self.points)


@dataclass
class EmpiricalHvAnchorBox:
    baseline_metrics: Dict[str, float]
    anchor_quantile_lo: float = 0.10
    anchor_quantile_hi: float = 0.90
    alpha_better: float = 0.25
    alpha_worse: float = 0.25
    min_rel_span: float = 0.05
    min_abs_span: float = 1.0e-12
    freeze_after_real_runs: int = 12
    use_successful_runs_for_anchor_stats: bool = True
    require_finite_metrics_for_anchor_stats: bool = True
    anchor_freeze_strict: bool = True
    anchor_drift_tol: float = 0.02
    clip_normalized_to_box: bool = True
    normalized_ideal_value: float = 0.0
    normalized_reference_value: float = 1.0
    objective_keys: Tuple[str, ...] = OBJECTIVE_KEYS
    legacy_mode: str = "empirical_per_metric"
    stats_pool: AnchorStatsPool = field(init=False)
    frozen: bool = False
    freeze_iter_idx: int | None = None
    freeze_run_id: str | None = None
    last_anchor_drift: float | None = None
    _ideal_point: Dict[str, float] = field(init=False, default_factory=dict)
    _reference_point: Dict[str, float] = field(init=False, default_factory=dict)
    _metric_snapshot: Dict[str, Dict[str, float | bool]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.stats_pool = AnchorStatsPool(objective_keys=self.objective_keys)
        self._recompute_anchors()

    @classmethod
    def from_config(
        cls,
        *,
        baseline_metrics: Mapping[str, Any],
        normalization_config: Mapping[str, Any],
        objective_keys: Sequence[str] = OBJECTIVE_KEYS,
    ) -> "EmpiricalHvAnchorBox":
        mode = str(
            normalization_config.get(
                "hv_anchor_mode",
                normalization_config.get("anchor_mode", "empirical_per_metric"),
            )
        ).lower()

        for key in DEPRECATED_HV_KEYS:
            if key in normalization_config and mode == "empirical_per_metric":
                warnings.warn(
                    f"normalization.{key} is deprecated and ignored when hv_anchor_mode=empirical_per_metric",
                    DeprecationWarning,
                    stacklevel=2,
                )

        resolved_baseline: Dict[str, float] = {}
        keys = tuple(objective_keys)
        for key in keys:
            value = _objective_value(baseline_metrics, key)
            if value is None:
                raise ValueError(f"Missing finite baseline metric for {key}.")
            resolved_baseline[key] = value

        if mode in {"legacy_global_scale", "baseline_scaled"}:
            box = cls(
                baseline_metrics=resolved_baseline,
                objective_keys=keys,
                legacy_mode=mode,
                clip_normalized_to_box=bool(normalization_config.get("clip_normalized_to_box", True)),
                normalized_ideal_value=float(normalization_config.get("normalized_ideal_value", 0.0)),
                normalized_reference_value=float(normalization_config.get("normalized_reference_value", 1.0)),
                anchor_freeze_strict=False,
            )
            box._apply_legacy_scaled_anchors(normalization_config)
            box.frozen = True
            return box

        if mode != "empirical_per_metric":
            raise ValueError(f"Unsupported normalization.hv_anchor_mode={mode}")

        return cls(
            baseline_metrics=resolved_baseline,
            anchor_quantile_lo=float(normalization_config.get("anchor_quantile_lo", 0.10)),
            anchor_quantile_hi=float(normalization_config.get("anchor_quantile_hi", 0.90)),
            alpha_better=float(normalization_config.get("alpha_better", 0.25)),
            alpha_worse=float(normalization_config.get("alpha_worse", 0.25)),
            min_rel_span=float(normalization_config.get("min_rel_span", 0.05)),
            min_abs_span=float(normalization_config.get("min_abs_span", 1.0e-12)),
            freeze_after_real_runs=max(1, int(normalization_config.get("freeze_after_real_runs", 12))),
            use_successful_runs_for_anchor_stats=bool(
                normalization_config.get("use_successful_runs_for_anchor_stats", True)
            ),
            require_finite_metrics_for_anchor_stats=bool(
                normalization_config.get("require_finite_metrics_for_anchor_stats", True)
            ),
            anchor_freeze_strict=bool(normalization_config.get("anchor_freeze_strict", True)),
            anchor_drift_tol=float(normalization_config.get("anchor_drift_tol", 0.02)),
            clip_normalized_to_box=bool(normalization_config.get("clip_normalized_to_box", True)),
            normalized_ideal_value=float(normalization_config.get("normalized_ideal_value", 0.0)),
            normalized_reference_value=float(normalization_config.get("normalized_reference_value", 1.0)),
            objective_keys=keys,
            legacy_mode=mode,
        )

    @property
    def ideal_point(self) -> Dict[str, float]:
        return dict(self._ideal_point)

    @property
    def reference_point(self) -> Dict[str, float]:
        return dict(self._reference_point)

    @property
    def normalized_reference_point(self) -> Dict[str, float]:
        return {key: float(self.normalized_reference_value) for key in self.objective_keys}

    @property
    def anchor_source(self) -> str:
        if self.legacy_mode != "empirical_per_metric":
            return "deprecated_legacy_global_scale"
        return "frozen_empirical" if self.frozen else "provisional_empirical"

    @property
    def stats_pool_size(self) -> int:
        return self.stats_pool.size


    def _apply_legacy_scaled_anchors(self, normalization_config: Mapping[str, Any]) -> None:
        ideal_scale = float(normalization_config.get("ideal_scale", 0.85))
        ref_scale = float(normalization_config.get("reference_scale", 1.15))
        fixed_ideal = normalization_config.get("fixed_ideal_point")
        fixed_ref = normalization_config.get("fixed_reference_point")

        self._ideal_point = {}
        self._reference_point = {}
        self._metric_snapshot = {}
        for key in self.objective_keys:
            baseline = float(self.baseline_metrics[key])
            ideal = _safe_float((fixed_ideal or {}).get(key)) if isinstance(fixed_ideal, Mapping) else None
            ref = _safe_float((fixed_ref or {}).get(key)) if isinstance(fixed_ref, Mapping) else None
            if ideal is None:
                ideal = baseline * ideal_scale
            if ref is None:
                ref = baseline * ref_scale
            self._ideal_point[key] = float(ideal)
            self._reference_point[key] = float(ref)
            self._metric_snapshot[key] = {
                "baseline": baseline,
                "q_lo": baseline,
                "q_hi": baseline,
                "s_minus": max(self.min_abs_span, self.min_rel_span * abs(baseline)),
                "s_plus": max(self.min_abs_span, self.min_rel_span * abs(baseline)),
                "ideal": float(ideal),
                "ref": float(ref),
                "frozen": True,
            }

    def observe_success(
        self,
        metrics: Mapping[str, Any],
        *,
        iter_idx: int | None = None,
        run_id: str | None = None,
        success_flag: bool = True,
    ) -> Dict[str, Any]:
        if self.legacy_mode != "empirical_per_metric":
            return {
                "accepted": False,
                "frozen": True,
                "just_froze": False,
                "anchor_drift": 0.0,
                "stats_pool_size": self.stats_pool.size,
                "legacy_mode": self.legacy_mode,
            }

        if self.use_successful_runs_for_anchor_stats and not success_flag:
            return {
                "accepted": False,
                "frozen": self.frozen,
                "just_froze": False,
                "anchor_drift": self.last_anchor_drift,
                "stats_pool_size": self.stats_pool.size,
            }

        accepted = self.stats_pool.append(metrics, require_finite=self.require_finite_metrics_for_anchor_stats)
        if not accepted:
            return {
                "accepted": False,
                "frozen": self.frozen,
                "just_froze": False,
                "anchor_drift": self.last_anchor_drift,
                "stats_pool_size": self.stats_pool.size,
            }

        just_froze = False
        if not self.frozen:
            prev_ideal = dict(self._ideal_point)
            prev_ref = dict(self._reference_point)
            self._recompute_anchors()
            self.last_anchor_drift = self._compute_anchor_drift(prev_ideal, prev_ref)
            if self.stats_pool.size >= self.freeze_after_real_runs:
                drift_ready = (
                    self.last_anchor_drift is None
                    or self.last_anchor_drift <= float(self.anchor_drift_tol)
                )
                if not self.anchor_freeze_strict or drift_ready:
                    self.frozen = True
                    self.freeze_iter_idx = iter_idx
                    self.freeze_run_id = run_id
                    self._recompute_anchors()
                    just_froze = True

        return {
            "accepted": True,
            "frozen": self.frozen,
            "just_froze": just_froze,
            "anchor_drift": self.last_anchor_drift,
            "stats_pool_size": self.stats_pool.size,
            "ideal_point": self.ideal_point,
            "reference_point": self.reference_point,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "anchor_mode": self.legacy_mode,
            "hv_anchor_mode": self.legacy_mode,
            "anchor_source": self.anchor_source,
            "frozen": self.frozen,
            "freeze_after_real_runs": self.freeze_after_real_runs,
            "freeze_iter_idx": self.freeze_iter_idx,
            "freeze_run_id": self.freeze_run_id,
            "stats_pool_size": self.stats_pool.size,
            "last_anchor_drift": self.last_anchor_drift,
            "ideal_point": self.ideal_point,
            "reference_point": self.reference_point,
            "clip_normalized_to_box": self.clip_normalized_to_box,
            "normalized_ideal_value": self.normalized_ideal_value,
            "normalized_reference_value": self.normalized_reference_value,
            "metrics": {
                key: dict(payload)
                for key, payload in self._metric_snapshot.items()
            },
        }

    def normalize_point(
        self,
        metrics: Mapping[str, Any],
        *,
        clip_to_box: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        raw_projected: Dict[str, float] = {}
        normalized: Dict[str, float] = {}
        violations: Dict[str, bool] = {}
        violation_count = 0
        should_clip = self.clip_normalized_to_box if clip_to_box is None else bool(clip_to_box)
        low = float(self.normalized_ideal_value)
        high = float(self.normalized_reference_value)
        scale = high - low

        for key in self.objective_keys:
            value = _objective_value(metrics, key)
            ideal = _safe_float(self._ideal_point.get(key))
            reference = _safe_float(self._reference_point.get(key))
            if value is None or ideal is None or reference is None:
                return None
            span = reference - ideal
            if span <= 1.0e-12:
                return None
            projected = (value - ideal) / span
            raw_value = low + projected * scale
            violated = raw_value < min(low, high) or raw_value > max(low, high)
            raw_projected[key] = raw_value
            violations[key] = violated
            violation_count += 1 if violated else 0
            if should_clip:
                normalized[key] = min(max(low, high), max(min(low, high), raw_value))
            else:
                normalized[key] = raw_value

        return {
            "raw_normalized_point": raw_projected,
            "normalized_point": normalized,
            "reference_box_violations": violations,
            "reference_box_violation_rate": violation_count / float(max(1, len(self.objective_keys))),
            "clipped_to_box": bool(should_clip and violation_count > 0),
        }


    def _compute_anchor_drift(
        self,
        previous_ideal: Mapping[str, float],
        previous_reference: Mapping[str, float],
    ) -> float | None:
        if not previous_ideal or not previous_reference:
            return None
        observed: List[float] = []
        for key in self.objective_keys:
            old_ideal = _safe_float(previous_ideal.get(key))
            old_reference = _safe_float(previous_reference.get(key))
            new_ideal = _safe_float(self._ideal_point.get(key))
            new_reference = _safe_float(self._reference_point.get(key))
            if old_ideal is None or old_reference is None or new_ideal is None or new_reference is None:
                continue
            span = max(abs(old_reference - old_ideal), 1.0e-9)
            observed.append(abs(new_ideal - old_ideal) / span)
            observed.append(abs(new_reference - old_reference) / span)
        return float(max(observed)) if observed else None

    def _recompute_anchors(self) -> None:
        ideal_point: Dict[str, float] = {}
        reference_point: Dict[str, float] = {}
        metric_snapshot: Dict[str, Dict[str, float | bool]] = {}
        for key in self.objective_keys:
            baseline = float(self.baseline_metrics[key])
            values = self.stats_pool.values_for(key)
            q_lo = _percentile(values, self.anchor_quantile_lo) if values else baseline
            q_hi = _percentile(values, self.anchor_quantile_hi) if values else baseline
            epsilon = max(float(self.min_abs_span), float(self.min_rel_span) * abs(baseline), 1.0e-12)
            s_minus = max(baseline - q_lo, epsilon)
            s_plus = max(q_hi - baseline, epsilon)
            ideal = min(baseline, q_lo) - float(self.alpha_better) * s_minus
            reference = max(baseline, q_hi) + float(self.alpha_worse) * s_plus
            ideal = min(ideal, q_lo)
            reference = max(reference, q_hi)
            ideal_point[key] = float(ideal)
            reference_point[key] = float(reference)
            metric_snapshot[key] = {
                "baseline": baseline,
                "q_lo": float(q_lo),
                "q_hi": float(q_hi),
                "s_minus": float(s_minus),
                "s_plus": float(s_plus),
                "ideal": float(ideal),
                "ref": float(reference),
                "frozen": bool(self.frozen),
            }
        self._ideal_point = ideal_point
        self._reference_point = reference_point
        self._metric_snapshot = metric_snapshot
