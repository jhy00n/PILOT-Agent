from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

from surrogate.hv_metrics import (
    NORMALIZED_REFERENCE_POINT,
    OBJECTIVE_KEYS,
    ObjectivePoint,
    compute_hv_normalized,
    update_pareto_archive,
)


def _safe_float(value: Any) -> Optional[float]:
    try:
        cast = float(value)
    except (TypeError, ValueError):
        return None
    return cast


def normalize_objectives(
    metrics: Mapping[str, Any],
    ideal_point: Mapping[str, float],
    reference_point: Mapping[str, float],
    *,
    objective_keys: Sequence[str] = OBJECTIVE_KEYS,
) -> Optional[ObjectivePoint]:
    normalized: ObjectivePoint = {}
    for key in objective_keys:
        value = metrics.get(key)
        if key == "effective_clock_period":
            value = metrics.get("effective_clock_period", metrics.get("timing"))
        y = _safe_float(value)
        ideal = _safe_float(ideal_point.get(key))
        ref = _safe_float(reference_point.get(key))
        if y is None or ideal is None or ref is None:
            return None
        denom = ref - ideal
        if abs(denom) < 1.0e-12:
            return None
        normalized[key] = (y - ideal) / denom
    return normalized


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
    ideal_point: Mapping[str, float] | None = None
    reference_point: Mapping[str, float] | None = None
    normalized_reference_point: Mapping[str, float] = field(default_factory=lambda: dict(NORMALIZED_REFERENCE_POINT))
    objective_keys: Tuple[str, ...] = OBJECTIVE_KEYS
    anchor_mode: str = "empirical_per_metric"
    anchor_source: str = "provisional_empirical"
    anchors_frozen: bool = False
    records: List[ArchiveRecord] = field(default_factory=list)
    archive_version: int = 0
    measured_attempts: int = 0
    measured_clean_points: int = 0

    def objective_points(self, hv_core_only: bool = False) -> List[ObjectivePoint]:
        if not hv_core_only:
            return [dict(record.objectives) for record in self.records]
        return [
            dict(record.objectives)
            for record in self.records
            if bool(record.metadata.get("hv_contributing", False))
        ]


    def get_archive_array(self) -> List[ObjectivePoint]:
        return self.objective_points()

    def hypervolume(self) -> float:
        return compute_hv_normalized(
            self.objective_points(),
            self.normalized_reference_point,
            objective_keys=self.objective_keys,
        )

    def compute_archive_hv(self) -> float:
        return self.hypervolume()

    def set_anchor_metadata(
        self,
        *,
        ideal_point: Mapping[str, float],
        reference_point: Mapping[str, float],
        anchor_mode: str,
        anchor_source: str,
        anchors_frozen: bool,
    ) -> None:
        self.ideal_point = dict(ideal_point)
        self.reference_point = dict(reference_point)
        self.anchor_mode = str(anchor_mode)
        self.anchor_source = str(anchor_source)
        self.anchors_frozen = bool(anchors_frozen)

    def _filter_records(
        self,
        points: Sequence[ObjectivePoint],
        *,
        source_records: Optional[Sequence[ArchiveRecord]] = None,
    ) -> List[ArchiveRecord]:
        point_keys = {
            tuple(round(float(point[key]), 14) for key in self.objective_keys)
            for point in points
        }
        indexed: Dict[Tuple[float, ...], ArchiveRecord] = {}
        for record in source_records or self.records:
            record_key = tuple(round(float(record.objectives[key]), 14) for key in self.objective_keys)
            if record_key in point_keys:
                indexed[record_key] = record
        return list(indexed.values())


    def add_measured(
        self,
        *,
        metrics: Mapping[str, Any],
        normalized_objectives: Mapping[str, Any] | None = None,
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

        if normalized_objectives is not None:
            normalized = {key: float(normalized_objectives[key]) for key in self.objective_keys}
        elif self.ideal_point is not None and self.reference_point is not None:
            normalized = normalize_objectives(
                metrics,
                self.ideal_point,
                self.reference_point,
                objective_keys=self.objective_keys,
            )
        else:
            normalized = None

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
        before_hv = compute_hv_normalized(
            before_points,
            self.normalized_reference_point,
            objective_keys=self.objective_keys,
        )
        after_points = update_pareto_archive(before_points, normalized, objective_keys=self.objective_keys)
        after_hv = compute_hv_normalized(
            after_points,
            self.normalized_reference_point,
            objective_keys=self.objective_keys,
        )
        delta = max(0.0, after_hv - before_hv)
        inserted = len(after_points) != len(before_points) or delta > 0.0
        if inserted:
            retained = self._filter_records(after_points)
            record_metadata = dict(metadata or {})
            record_metadata["hv_contributing"] = bool(delta > 0.0)
            record_metadata["delta_hv_at_insert"] = float(delta)
            retained.append(
                ArchiveRecord(
                    objectives=normalized,
                    metrics=dict(metrics),
                    config_hash=config_hash,
                    iter_idx=iter_idx,
                    run_id=run_id,
                    params=params,
                    metadata=record_metadata,
                )
            )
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




def get_archive_array(archive: CleanFeasibleParetoArchive) -> List[ObjectivePoint]:
    return archive.get_archive_array()


def compute_archive_hv(archive: CleanFeasibleParetoArchive) -> float:
    return archive.compute_archive_hv()
