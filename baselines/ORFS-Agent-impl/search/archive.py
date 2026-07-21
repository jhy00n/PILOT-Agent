from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

ObjectivePoint = Dict[str, float]
NORMALIZED_REFERENCE_POINT: ObjectivePoint = {
    "power": 1.0,
    "effective_clock_period": 1.0,
    "area": 1.0,
}


def _safe_float(value: Any) -> Optional[float]:
    try:
        cast = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cast):
        return None
    return cast


def normalize_objectives(
    metrics: Mapping[str, Any],
    ideal_point: Mapping[str, float],
    reference_point: Mapping[str, float],
) -> Optional[ObjectivePoint]:
    """
    Normalize minimization objectives with:
      z_k = (y_k - I_k) / (R_k - I_k)
    Returns None when required metrics/anchors are invalid.
    """
    alias_timing = metrics.get("effective_clock_period", metrics.get("timing"))
    raw = {
        "power": metrics.get("power"),
        "effective_clock_period": alias_timing,
        "area": metrics.get("area"),
    }
    normalized: ObjectivePoint = {}
    for key, value in raw.items():
        y = _safe_float(value)
        ideal = _safe_float(ideal_point.get(key))
        ref = _safe_float(reference_point.get(key))
        if y is None or ideal is None or ref is None:
            return None
        denom = ref - ideal
        if abs(denom) < 1e-12:
            return None
        normalized[key] = (y - ideal) / denom
    return normalized


def dominates(a: Mapping[str, float], b: Mapping[str, float], eps: float = 1e-12) -> bool:
    """
    Minimization dominance: a <= b in all objectives and < in at least one objective.
    """
    keys = ("power", "effective_clock_period", "area")
    not_worse = True
    strictly_better = False
    for key in keys:
        av = a.get(key)
        bv = b.get(key)
        if av is None or bv is None:
            return False
        if av > bv + eps:
            not_worse = False
            break
        if av < bv - eps:
            strictly_better = True
    return not_worse and strictly_better


def points_equal(a: Mapping[str, float], b: Mapping[str, float], eps: float = 1e-12) -> bool:
    keys = ("power", "effective_clock_period", "area")
    for key in keys:
        av = a.get(key)
        bv = b.get(key)
        if av is None or bv is None:
            return False
        if abs(float(av) - float(bv)) > eps:
            return False
    return True


def update_pareto_archive(
    archive: Sequence[ObjectivePoint],
    point: ObjectivePoint,
    eps: float = 1e-12,
) -> List[ObjectivePoint]:
    """
    Insert a point into a minimization non-dominated set.
    """
    for existing in archive:
        if points_equal(existing, point, eps=eps):
            return list(archive)

    # New point is dominated -> keep archive as-is.
    for existing in archive:
        if dominates(existing, point, eps=eps):
            return list(archive)

    updated: List[ObjectivePoint] = []
    for existing in archive:
        if not dominates(point, existing, eps=eps):
            updated.append(dict(existing))
    updated.append(dict(point))
    return updated


def _nondominated_2d(points: Sequence[Tuple[float, float]], eps: float = 1e-12) -> List[Tuple[float, float]]:
    if not points:
        return []
    sorted_points = sorted(points, key=lambda item: (item[0], item[1]))
    front: List[Tuple[float, float]] = []
    best_z = float("inf")
    for y, z in sorted_points:
        if z < best_z - eps:
            front.append((y, z))
            best_z = z
    return front


def _hypervolume_2d_min(points: Sequence[Tuple[float, float]], reference_point: Tuple[float, float]) -> float:
    ref_y, ref_z = reference_point
    if not points:
        return 0.0
    nd = _nondominated_2d(points)
    if not nd:
        return 0.0
    area = 0.0
    for idx, (y, z) in enumerate(nd):
        y_next = nd[idx + 1][0] if idx + 1 < len(nd) else ref_y
        width = max(0.0, y_next - y)
        height = max(0.0, ref_z - z)
        area += width * height
    return max(0.0, area)


def _nondominated_3d(points: Sequence[ObjectivePoint], eps: float = 1e-12) -> List[ObjectivePoint]:
    nd: List[ObjectivePoint] = []
    for point in points:
        dominated = False
        for other in points:
            if other is point:
                continue
            if dominates(other, point, eps=eps):
                dominated = True
                break
        if not dominated:
            nd.append(dict(point))
    return nd


def compute_hypervolume_3d(points: Sequence[ObjectivePoint], reference_point: Mapping[str, float]) -> float:
    """
    Exact 3D hypervolume in minimization space.

    Convention:
    - lower objective values are better
    - the hyper-rectangles extend from each non-dominated point to the
      provided reference point
    - points outside the reference box contribute zero volume
    - an empty archive has hypervolume 0
    """
    ref_x = float(reference_point["power"])
    ref_y = float(reference_point["effective_clock_period"])
    ref_z = float(reference_point["area"])
    if not points:
        return 0.0
    nd = _nondominated_3d(points)
    if not nd:
        return 0.0

    # Ignore points that cannot contribute under the reference box.
    contrib = [
        p
        for p in nd
        if p["power"] < ref_x and p["effective_clock_period"] < ref_y and p["area"] < ref_z
    ]
    if not contrib:
        return 0.0

    by_x = sorted(contrib, key=lambda p: p["power"])
    hv = 0.0
    prev_x = ref_x
    for idx in range(len(by_x) - 1, -1, -1):
        x = by_x[idx]["power"]
        width = max(0.0, prev_x - x)
        yz_points = [(p["effective_clock_period"], p["area"]) for p in by_x[: idx + 1]]
        yz_area = _hypervolume_2d_min(yz_points, (ref_y, ref_z))
        hv += width * yz_area
        prev_x = x
    return max(0.0, hv)


def delta_hv(
    point: ObjectivePoint,
    archive: Sequence[ObjectivePoint],
    reference_point: Mapping[str, float],
) -> float:
    """
    Delta-HV for adding one point to a minimization archive.

    When the archive is empty, this reduces to the hypervolume of the
    singleton set under the same reference point.
    """
    before = compute_hypervolume_3d(archive, reference_point)
    after_points = update_pareto_archive(archive, point)
    after = compute_hypervolume_3d(after_points, reference_point)
    return max(0.0, after - before)


def _clip_prob(value: Any, fallback: float = 0.5) -> float:
    cast = _safe_float(value)
    if cast is None:
        return fallback
    return max(0.0, min(1.0, cast))


@dataclass
class ArchiveRecord:
    objectives: ObjectivePoint
    metrics: Dict[str, Any]
    config_hash: str
    iter_idx: int
    run_id: str
    params: Optional[Dict[int, Dict[str, Any]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CleanFeasibleParetoArchive:
    """
    Global measured clean-feasible non-dominated archive in normalized objective space.
    """

    ideal_point: Mapping[str, float]
    reference_point: Mapping[str, float]
    normalized_reference_point: Mapping[str, float] = field(
        default_factory=lambda: dict(NORMALIZED_REFERENCE_POINT)
    )
    objective_keys: Tuple[str, str, str] = ("power", "effective_clock_period", "area")
    anchor_mode: str = "fixed"
    anchor_source: str = "explicit"
    anchors_frozen: bool = True
    records: List[ArchiveRecord] = field(default_factory=list)
    archive_version: int = 0

    measured_attempts: int = 0
    measured_clean_points: int = 0

    def objective_points(self) -> List[ObjectivePoint]:
        return [dict(rec.objectives) for rec in self.records]

    def hypervolume(self) -> float:
        return compute_hypervolume_3d(self.objective_points(), self.normalized_reference_point)

    def _filter_records(
        self,
        points: Sequence[ObjectivePoint],
        *,
        source_records: Optional[Sequence[ArchiveRecord]] = None,
    ) -> List[ArchiveRecord]:
        point_keys = {
            (
                round(p["power"], 14),
                round(p["effective_clock_period"], 14),
                round(p["area"], 14),
            )
            for p in points
        }
        by_key: Dict[Tuple[float, float, float], ArchiveRecord] = {}
        records = list(source_records) if source_records is not None else self.records
        for rec in records:
            key = (
                round(rec.objectives["power"], 14),
                round(rec.objectives["effective_clock_period"], 14),
                round(rec.objectives["area"], 14),
            )
            if key in point_keys:
                by_key[key] = rec
        return list(by_key.values())

    def add_measured(
        self,
        *,
        metrics: Mapping[str, Any],
        success: bool,
        clean: bool,
        config_hash: str,
        iter_idx: int,
        run_id: str,
        params: Optional[Dict[int, Dict[str, Any]]] = None,
        metadata: Optional[MutableMapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.measured_attempts += 1
        if not success or not clean:
            return {
                "inserted": False,
                "reason": "infeasible",
                "delta_hv": 0.0,
                "archive_hv": self.hypervolume(),
                "archive_size": len(self.records),
            }

        normalized = normalize_objectives(metrics, self.ideal_point, self.reference_point)
        if normalized is None:
            return {
                "inserted": False,
                "reason": "invalid_metrics",
                "delta_hv": 0.0,
                "archive_hv": self.hypervolume(),
                "archive_size": len(self.records),
            }

        self.measured_clean_points += 1
        before_points = self.objective_points()
        before_hv = compute_hypervolume_3d(before_points, self.normalized_reference_point)
        after_points = update_pareto_archive(before_points, normalized)
        after_hv = compute_hypervolume_3d(after_points, self.normalized_reference_point)
        delta = max(0.0, after_hv - before_hv)

        inserted = len(after_points) != len(before_points) or delta > 0.0
        if inserted:
            new_record = ArchiveRecord(
                objectives=normalized,
                metrics=dict(metrics),
                config_hash=config_hash,
                iter_idx=iter_idx,
                run_id=run_id,
                params=params,
                metadata=dict(metadata or {}),
            )
            retained = self._filter_records(after_points)
            retained.append(new_record)
            self.records = self._filter_records(after_points, source_records=retained)
            self.archive_version += 1

        return {
            "inserted": inserted,
            "reason": "ok" if inserted else "dominated_or_duplicate",
            "delta_hv": delta,
            "archive_hv": after_hv if inserted else before_hv,
            "archive_size": len(self.records),
            "normalized_point": normalized,
        }
