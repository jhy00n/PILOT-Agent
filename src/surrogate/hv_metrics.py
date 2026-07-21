from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


ObjectivePoint = Dict[str, float]
OBJECTIVE_KEYS: Tuple[str, str, str] = ("power", "effective_clock_period", "area")
NORMALIZED_REFERENCE_POINT: ObjectivePoint = {
    "power": 1.0,
    "effective_clock_period": 1.0,
    "area": 1.0,
}


def dominates(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    eps: float = 1.0e-12,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
) -> bool:
    not_worse = True
    strictly_better = False
    for key in objective_keys:
        av = a.get(key)
        bv = b.get(key)
        if av is None or bv is None:
            return False
        if float(av) > float(bv) + eps:
            not_worse = False
            break
        if float(av) < float(bv) - eps:
            strictly_better = True
    return not_worse and strictly_better


def points_equal(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    eps: float = 1.0e-12,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
) -> bool:
    for key in objective_keys:
        av = a.get(key)
        bv = b.get(key)
        if av is None or bv is None:
            return False
        if abs(float(av) - float(bv)) > eps:
            return False
    return True


def prune_dominated(
    points: Sequence[ObjectivePoint],
    *,
    eps: float = 1.0e-12,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
) -> list[ObjectivePoint]:
    nondominated: list[ObjectivePoint] = []
    for point in points:
        if any(
            other is not point and dominates(other, point, eps=eps, objective_keys=objective_keys)
            for other in points
        ):
            continue
        nondominated.append(dict(point))
    return nondominated


def update_pareto_archive(
    archive: Sequence[ObjectivePoint],
    point: ObjectivePoint,
    *,
    eps: float = 1.0e-12,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
) -> list[ObjectivePoint]:
    for existing in archive:
        if points_equal(existing, point, eps=eps, objective_keys=objective_keys):
            return [dict(entry) for entry in archive]
    for existing in archive:
        if dominates(existing, point, eps=eps, objective_keys=objective_keys):
            return [dict(entry) for entry in archive]

    updated: list[ObjectivePoint] = []
    for existing in archive:
        if not dominates(point, existing, eps=eps, objective_keys=objective_keys):
            updated.append(dict(existing))
    updated.append(dict(point))
    return updated


def _nondominated_2d(points: Sequence[tuple[float, float]], *, eps: float = 1.0e-12) -> list[tuple[float, float]]:
    if not points:
        return []
    sorted_points = sorted(points, key=lambda item: (item[0], item[1]))
    front: list[tuple[float, float]] = []
    best_z = float("inf")
    for y, z in sorted_points:
        if z < best_z - eps:
            front.append((y, z))
            best_z = z
    return front


def _hypervolume_2d_min(points: Sequence[tuple[float, float]], reference_point: tuple[float, float]) -> float:
    ref_y, ref_z = reference_point
    if not points:
        return 0.0
    front = _nondominated_2d(points)
    area = 0.0
    for index, (y, z) in enumerate(front):
        y_next = front[index + 1][0] if index + 1 < len(front) else ref_y
        area += max(0.0, y_next - y) * max(0.0, ref_z - z)
    return max(0.0, area)


def compute_hv_normalized(
    points: Sequence[ObjectivePoint],
    reference_point: Mapping[str, float],
    *,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
) -> float:
    keys = tuple(objective_keys)
    if len(keys) == 1:
        ref = float(reference_point[keys[0]])
        return max(0.0, max((ref - float(point[keys[0]]) for point in prune_dominated(points, objective_keys=keys)), default=0.0))
    if len(keys) == 2:
        nd_points = prune_dominated(points, objective_keys=keys)
        contrib = [
            point
            for point in nd_points
            if point[keys[0]] < float(reference_point[keys[0]]) and point[keys[1]] < float(reference_point[keys[1]])
        ]
        return _hypervolume_2d_min(
            [(point[keys[0]], point[keys[1]]) for point in contrib],
            (float(reference_point[keys[0]]), float(reference_point[keys[1]])),
        )
    if len(keys) != 3:
        raise ValueError(f"Hypervolume supports 1D/2D/3D only; got {len(keys)} dimensions.")

    ref_x = float(reference_point[keys[0]])
    ref_y = float(reference_point[keys[1]])
    ref_z = float(reference_point[keys[2]])
    nd_points = prune_dominated(points, objective_keys=keys)
    contrib = [
        point
        for point in nd_points
        if point[keys[0]] < ref_x and point[keys[1]] < ref_y and point[keys[2]] < ref_z
    ]
    if not contrib:
        return 0.0

    ordered = sorted(contrib, key=lambda point: point[keys[0]])
    hv = 0.0
    prev_x = ref_x
    for index in range(len(ordered) - 1, -1, -1):
        x = ordered[index][keys[0]]
        width = max(0.0, prev_x - x)
        yz_points = [(point[keys[1]], point[keys[2]]) for point in ordered[: index + 1]]
        hv += width * _hypervolume_2d_min(yz_points, (ref_y, ref_z))
        prev_x = x
    return max(0.0, hv)


def compute_delta_hv(
    point: ObjectivePoint,
    archive: Sequence[ObjectivePoint],
    reference_point: Mapping[str, float],
    *,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
) -> float:
    before = compute_hv_normalized(archive, reference_point, objective_keys=objective_keys)
    after = compute_hv_normalized(
        update_pareto_archive(archive, point, objective_keys=objective_keys),
        reference_point,
        objective_keys=objective_keys,
    )
    return max(0.0, after - before)


def _project_point(point: Mapping[str, Any], objective_keys: Sequence[str]) -> ObjectivePoint:
    return {key: float(point[key]) for key in objective_keys}


def _delta_hv_samples(
    *,
    archive_points: Sequence[Mapping[str, float]],
    posterior_samples: Sequence[Mapping[str, Any]],
    reference_point: Mapping[str, float],
    feasible_mask: Optional[Sequence[bool]],
    objective_keys: Sequence[str],
    infeasible_sample_delta_hv_zero: bool,
) -> list[float]:
    archive = [_project_point(point, objective_keys) for point in archive_points]
    observed: list[float] = []
    for index, sample in enumerate(posterior_samples):
        if infeasible_sample_delta_hv_zero and feasible_mask is not None and index < len(feasible_mask) and not feasible_mask[index]:
            observed.append(0.0)
            continue
        observed.append(
            compute_delta_hv(
                _project_point(sample, objective_keys),
                archive,
                reference_point,
                objective_keys=objective_keys,
            )
        )
    return observed


def compute_expected_delta_hv_mc(
    *,
    archive_points: Sequence[Mapping[str, float]],
    posterior_samples: Sequence[Mapping[str, Any]],
    reference_point: Mapping[str, float],
    feasible_mask: Optional[Sequence[bool]] = None,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
    infeasible_sample_delta_hv_zero: bool = True,
) -> float:
    if not posterior_samples:
        return 0.0
    deltas = _delta_hv_samples(
        archive_points=archive_points,
        posterior_samples=posterior_samples,
        reference_point=reference_point,
        feasible_mask=feasible_mask,
        objective_keys=tuple(objective_keys),
        infeasible_sample_delta_hv_zero=infeasible_sample_delta_hv_zero,
    )
    return float(sum(max(0.0, delta) for delta in deltas) / len(deltas)) if deltas else 0.0


def compute_delta_hv_sigma(
    *,
    archive_points: Sequence[Mapping[str, float]],
    posterior_samples: Sequence[Mapping[str, Any]],
    reference_point: Mapping[str, float],
    feasible_mask: Optional[Sequence[bool]] = None,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
    infeasible_sample_delta_hv_zero: bool = True,
) -> float:
    deltas = _delta_hv_samples(
        archive_points=archive_points,
        posterior_samples=posterior_samples,
        reference_point=reference_point,
        feasible_mask=feasible_mask,
        objective_keys=tuple(objective_keys),
        infeasible_sample_delta_hv_zero=infeasible_sample_delta_hv_zero,
    )
    if len(deltas) <= 1:
        return 0.0
    mean = sum(deltas) / len(deltas)
    variance = sum((delta - mean) ** 2 for delta in deltas) / len(deltas)
    return float(math.sqrt(max(0.0, variance)))


def normalize_expected_delta_hv_score(
    raw_value: float,
    history: Sequence[float],
    *,
    mode: str = "running_max",
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    percentile: float = 0.95,
) -> float:
    value = max(0.0, float(raw_value))
    normalized: float
    if mode == "none":
        normalized = value
    else:
        observed = [max(0.0, float(item)) for item in history if float(item) > 0.0]
        observed.append(value)
        if mode == "running_max":
            denom = max(observed, default=1.0e-12)
        elif mode == "percentile":
            ordered = sorted(observed)
            if not ordered:
                denom = 1.0e-12
            else:
                position = (len(ordered) - 1) * max(0.0, min(1.0, percentile))
                lower = int(math.floor(position))
                upper = int(math.ceil(position))
                if lower == upper:
                    denom = ordered[lower]
                else:
                    weight = position - lower
                    denom = (ordered[lower] * (1.0 - weight)) + (ordered[upper] * weight)
        else:
            raise ValueError(f"Unsupported delta_hv_normalizer={mode}")
        normalized = value / max(denom, 1.0e-12)
    return float(max(clip_min, min(clip_max, normalized)))


delta_hv = compute_delta_hv
