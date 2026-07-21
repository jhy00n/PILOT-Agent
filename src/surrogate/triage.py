from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from surrogate.hv_metrics import (
    OBJECTIVE_KEYS,
    compute_delta_hv,
    compute_delta_hv_sigma,
    compute_expected_delta_hv_mc,
    normalize_expected_delta_hv_score,
)


def _objective_keys(objective_keys: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    keys = tuple(objective_keys or OBJECTIVE_KEYS)
    return keys if keys else OBJECTIVE_KEYS


def _project_point(point: Mapping[str, Any], objective_keys: Optional[Sequence[str]] = None) -> Dict[str, float]:
    keys = _objective_keys(objective_keys)
    return {key: float(point[key]) for key in keys}


def _point_distance(
    lhs: Mapping[str, float],
    rhs: Mapping[str, float],
    *,
    objective_keys: Optional[Sequence[str]] = None,
) -> float:
    keys = _objective_keys(objective_keys)
    return math.sqrt(sum((float(lhs[key]) - float(rhs[key])) ** 2 for key in keys))


def compute_expected_delta_hv(
    *,
    archive_points: Sequence[Mapping[str, float]],
    posterior_samples: Sequence[Mapping[str, Any]],
    reference_point: Mapping[str, float],
    feasible_mask: Optional[Sequence[bool]] = None,
    objective_keys: Optional[Sequence[str]] = None,
    infeasible_sample_delta_hv_zero: bool = True,
    ) -> float:
    return compute_expected_delta_hv_mc(
        archive_points=archive_points,
        posterior_samples=posterior_samples,
        reference_point=reference_point,
        feasible_mask=feasible_mask,
        objective_keys=_objective_keys(objective_keys),
        infeasible_sample_delta_hv_zero=infeasible_sample_delta_hv_zero,
    )


def compute_delta_hv_mean(
    predicted_mean: Mapping[str, Any],
    *,
    archive_points: Sequence[Mapping[str, float]],
    reference_point: Mapping[str, float],
    objective_keys: Optional[Sequence[str]] = None,
) -> float:
    return compute_delta_hv(
        _project_point(predicted_mean, _objective_keys(objective_keys)),
        [_project_point(point, _objective_keys(objective_keys)) for point in archive_points],
        reference_point,
        objective_keys=_objective_keys(objective_keys),
    )


def compute_delta_hv_samples(
    *,
    archive_points: Sequence[Mapping[str, float]],
    posterior_samples: Sequence[Mapping[str, Any]],
    reference_point: Mapping[str, float],
    feasible_mask: Optional[Sequence[bool]] = None,
    objective_keys: Optional[Sequence[str]] = None,
    infeasible_sample_delta_hv_zero: bool = True,
) -> list[float]:
    # The public helper returns per-sample values via repeated single-sample calls.
    observed: list[float] = []
    for index, sample in enumerate(posterior_samples):
        sample_mask = None
        if feasible_mask is not None and index < len(feasible_mask):
            sample_mask = [feasible_mask[index]]
        observed.append(
            compute_expected_delta_hv_mc(
                archive_points=archive_points,
                posterior_samples=[sample],
                reference_point=reference_point,
                feasible_mask=sample_mask,
                objective_keys=_objective_keys(objective_keys),
                infeasible_sample_delta_hv_zero=infeasible_sample_delta_hv_zero,
            )
        )
    return observed


def compute_delta_hv_uncertainty(
    *,
    archive_points: Sequence[Mapping[str, float]],
    posterior_samples: Sequence[Mapping[str, Any]],
    reference_point: Mapping[str, float],
    feasible_mask: Optional[Sequence[bool]] = None,
    objective_keys: Optional[Sequence[str]] = None,
    infeasible_sample_delta_hv_zero: bool = True,
) -> float:
    return compute_delta_hv_sigma(
        archive_points=archive_points,
        posterior_samples=posterior_samples,
        reference_point=reference_point,
        feasible_mask=feasible_mask,
        objective_keys=_objective_keys(objective_keys),
        infeasible_sample_delta_hv_zero=infeasible_sample_delta_hv_zero,
    )


def compute_coverage_score(
    predicted_mean: Mapping[str, Any],
    *,
    archive_points: Sequence[Mapping[str, float]],
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    objective_keys: Optional[Sequence[str]] = None,
) -> float:
    keys = _objective_keys(objective_keys)
    if not archive_points:
        return float(max(clip_min, min(clip_max, 1.0)))
    projected_mean = _project_point(predicted_mean, keys)
    projected_archive = [_project_point(point, keys) for point in archive_points]
    diagonal = math.sqrt(max(1, len(keys)))
    nearest_idx, nearest_anchor = min(
        enumerate(projected_archive),
        key=lambda item: _point_distance(projected_mean, item[1], objective_keys=keys),
    )
    nearest_distance = _point_distance(projected_mean, nearest_anchor, objective_keys=keys)

    # Preserve the existing coverage_score API, but reinterpret it as a frontier-gap score:
    # reward candidates that land in sparse archive neighborhoods and penalize candidates that
    # simply drift outside the productive archive envelope.
    if len(projected_archive) > 1:
        local_spacing = min(
            _point_distance(nearest_anchor, point, objective_keys=keys)
            for idx, point in enumerate(projected_archive)
            if idx != nearest_idx
        )
    else:
        local_spacing = diagonal * 0.25
    local_spacing = max(local_spacing, diagonal * 0.05, 1.0e-12)
    relative_gap = nearest_distance / local_spacing
    gap_score = relative_gap / (1.0 + relative_gap)

    bad_components = []
    for key in keys:
        axis_values = [float(point[key]) for point in projected_archive]
        axis_max = max(axis_values)
        value = float(projected_mean[key])
        if value > axis_max:
            bad_components.append(value - axis_max)
        else:
            bad_components.append(0.0)
    outside_distance = math.sqrt(sum(component * component for component in bad_components))
    boundary_scale = max(local_spacing, diagonal * 0.1, 1.0e-12)
    boundary_penalty = 1.0 / (1.0 + (outside_distance / boundary_scale))
    score = gap_score * boundary_penalty
    return float(max(clip_min, min(clip_max, score)))




def compute_uncertainty_score(
    uncertainty_value: float | Sequence[float],
    *,
    mode: str = "identity",
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> float:
    if mode not in {"identity", "hv_gain_sigma", "normalized_anchor_span"}:
        raise ValueError(f"Unsupported uncertainty_mode={mode}")
    if isinstance(uncertainty_value, Sequence) and not isinstance(uncertainty_value, (str, bytes)):
        values = [float(value) for value in uncertainty_value]
        if not values:
            scalar = 0.0
        elif len(values) == 1:
            scalar = abs(values[0])
        else:
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            scalar = math.sqrt(max(0.0, variance)) / 0.5
    else:
        scalar = max(0.0, float(uncertainty_value))
    return float(max(clip_min, min(clip_max, scalar)))


def expected_delta_hv_from_samples(
    samples: Sequence[Mapping[str, Any]],
    archive_points: Sequence[Mapping[str, float]],
    reference_point: Mapping[str, float],
    config: Mapping[str, Any],
    *,
    feasible_mask: Optional[Sequence[bool]] = None,
    history: Optional[Sequence[float]] = None,
    objective_keys: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    raw = compute_expected_delta_hv(
        archive_points=archive_points,
        posterior_samples=samples,
        reference_point=reference_point,
        feasible_mask=feasible_mask,
        objective_keys=objective_keys,
        infeasible_sample_delta_hv_zero=bool(config.get("infeasible_sample_delta_hv_zero", True)),
    )
    score = normalize_expected_delta_hv_score(
        raw,
        history or [],
        mode=str(config.get("delta_hv_normalizer", "running_max")),
    ) if bool(config.get("normalize_expected_delta_hv", True)) else raw
    return {"expected_delta_hv_raw": raw, "expected_delta_hv_score": score}


def delta_hv_sigma_from_samples(
    samples: Sequence[Mapping[str, Any]],
    archive_points: Sequence[Mapping[str, float]],
    reference_point: Mapping[str, float],
    config: Mapping[str, Any],
    *,
    feasible_mask: Optional[Sequence[bool]] = None,
    objective_keys: Optional[Sequence[str]] = None,
) -> float:
    return compute_delta_hv_uncertainty(
        archive_points=archive_points,
        posterior_samples=samples,
        reference_point=reference_point,
        feasible_mask=feasible_mask,
        objective_keys=objective_keys,
        infeasible_sample_delta_hv_zero=bool(config.get("infeasible_sample_delta_hv_zero", True)),
    )


def coverage_score_from_archive(
    mu_obj: Mapping[str, Any],
    archive_points: Sequence[Mapping[str, float]],
    config: Mapping[str, Any],
    *,
    objective_keys: Optional[Sequence[str]] = None,
) -> float:
    return compute_coverage_score(
        mu_obj,
        archive_points=archive_points,
        clip_min=float(config.get("coverage_clip_min", 0.0)),
        clip_max=float(config.get("coverage_clip_max", 1.0)),
        objective_keys=objective_keys,
    )


def uncertainty_score_from_hv_gain(
    samples: Sequence[Mapping[str, Any]],
    archive_points: Sequence[Mapping[str, float]],
    reference_point: Mapping[str, float],
    config: Mapping[str, Any],
    *,
    feasible_mask: Optional[Sequence[bool]] = None,
    objective_keys: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    sigma = delta_hv_sigma_from_samples(
        samples,
        archive_points,
        reference_point,
        config,
        feasible_mask=feasible_mask,
        objective_keys=objective_keys,
    )
    score = compute_uncertainty_score(
        sigma,
        mode=str(config.get("uncertainty_mode", "hv_gain_sigma")),
        clip_min=float(config.get("uncertainty_clip_min", 0.0)),
        clip_max=float(config.get("uncertainty_clip_max", 1.0)),
    )
    return {"delta_hv_sigma": sigma, "uncertainty_score": score}










