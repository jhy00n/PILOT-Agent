from __future__ import annotations

import json
import os
import socket
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, IO, Iterator, Literal, Mapping, Optional, TypedDict


ParamValue = float | int | str | bool
PhaseParams = Dict[str, ParamValue]
FullConfig = Dict[int, PhaseParams]


class BaseEvent(TypedDict):
    event_type: str
    exp_id: str
    method_id: str
    benchmark_id: str
    seed: int
    timestamp: float


class RunStartedEvent(BaseEvent):
    event_type: Literal["run_started"]
    config_path: str
    git_commit: str
    hostname: str
    max_iterations: int
    submitted_run_cap: int | None
    parallel_runs: int
    objective_mode: str | None
    objective_input_mode: str | None
    objective_raw_goal: str | None
    objective_tradeoff_description: str | None
    objective_constraints: Dict[str, Dict[str, float]] | None
    normalization_anchor_mode: str | None
    normalization_anchor_source: str | None
    normalization_ideal_point: Dict[str, float] | None
    normalization_reference_point: Dict[str, float] | None
    hv_method_tag: str | None
    hv_warmstart_min_clean_points: int | None


class LeafSelectedEvent(BaseEvent):
    event_type: Literal["leaf_selected"]
    iter_idx: int
    leaf_hash: str
    phase_idx: int
    depth: int
    selection_time_s: float


class SurrogatePredEvent(BaseEvent):
    event_type: Literal["surrogate_pred"]
    iter_idx: int
    leaf_hash: str
    mu: float
    sigma: float
    acq: float | None
    decision: Literal["execute", "skip", "audit"]
    reason: str | None
    feasible: bool | None
    pred_time_s: float
    hv_mode: str | None
    hv_method_tag: str | None
    expected_delta_hv: float | None
    p_success: float | None
    p_clean: float | None
    warmstart_value: float | None
    uncertainty_value: float | None
    novelty: float | None
    uncertainty_method: str | None
    archive_clean_count: int | None


class OrfsRunEvent(BaseEvent):
    event_type: Literal["orfs_run"]
    iter_idx: int
    leaf_hash: str
    run_id: str
    status: Literal["success", "fail", "timeout"]
    wall_time_s: float
    phase_cache_hits: int | None
    phase_cache_misses: int | None


class ScoreEvent(BaseEvent):
    event_type: Literal["score"]
    iter_idx: int
    leaf_hash: str
    run_id: str
    score: float
    metrics: Dict[str, float]
    is_measured: bool
    best_so_far: float
    full_runs_completed: int
    elapsed_wall_s: float
    constraints_satisfied: bool | None
    clean_feasible: bool | None
    archive_hv: float | None
    delta_hv: float | None


class TimingEvent(BaseEvent):
    event_type: Literal["timing"]
    iter_idx: int
    category: Literal["llm", "surrogate", "selection", "expansion", "backprop", "scoring", "orfs", "io", "other"]
    duration_s: float


class RunCompletedEvent(BaseEvent):
    event_type: Literal["run_completed"]
    total_full_runs: int
    total_submitted_runs: int | None
    best_score: float
    elapsed_wall_s: float


class IterMetricsEvent(BaseEvent):
    event_type: Literal["iter_metrics"]
    iter_idx: int
    batch_idx: int | None
    selected_leaf_hash: str
    selected_phase_idx: int
    selected_depth: int
    selection_duplicates_in_iter: int
    selection_time_s: float
    generator_k: int | None
    generator_unique_count: int | None
    generator_total_returned: int | None
    candidate_pool_size: int | None
    candidate_pool_unused: int | None
    priors_entropy: float | None
    surrogate_mu: float | None
    surrogate_sigma: float | None
    surrogate_acq: float | None
    surrogate_weight: float | None
    surrogate_decision: Literal["execute", "skip", "audit", "unknown"] | None
    surrogate_is_audit: bool | None
    surrogate_reason: str | None
    surrogate_feasible: bool | None
    surrogate_hv_mode: str | None
    surrogate_hv_method_tag: str | None
    surrogate_expected_delta_hv: float | None
    surrogate_hv_gain_sigma: float | None
    surrogate_p_success: float | None
    surrogate_p_clean: float | None
    surrogate_warm_start: float | None
    surrogate_uncertainty_value: float | None
    surrogate_novelty: float | None
    surrogate_uncertainty_method: str | None
    surrogate_archive_clean_count: int | None
    surrogate_audit_trigger: str | None
    surrogate_calibration_error: float | None
    unique_leaf_ratio_in_batch: float | None
    orfs_executed: bool
    orfs_status: Literal["success", "fail", "timeout", "skipped", "unknown"] | None
    orfs_fail_stage: str | None
    orfs_wall_time_s: float | None
    cache_hits: int | None
    cache_misses: int | None
    score_measured: float | None
    score_predicted: float | None
    best_so_far_measured: float | None
    full_runs_completed: int
    skipped_runs_completed: int
    success_count: int
    fail_count: int
    constraints_satisfied: bool | None
    clean_feasible: bool | None
    archive_size: int | None
    archive_hv: float | None
    delta_hv_measured: float | None
    cache_hit_phases: list[int] | None
    resumed_from_phase: int | None
    phase_runtime_s: Dict[int, float] | None
    total_phase_runtime_s: float | None


class BatchMetricsEvent(BaseEvent):
    event_type: Literal["batch_metrics"]
    batch_idx: int
    parallel_runs: int
    unique_leaf_ratio: float | None
    duplicates_in_batch: int
    success_rate_batch: float | None
    failure_stage_histogram: Dict[str, int]
    cache_hit_ratio: float | None
    best_score_batch: float | None
    best_score_global: float | None
    considered_candidates_in_batch: int
    submitted_in_batch: int
    executed_in_batch: int
    skipped_in_batch: int


ExperimentEvent = (
    RunStartedEvent
    | LeafSelectedEvent
    | SurrogatePredEvent
    | OrfsRunEvent
    | ScoreEvent
    | TimingEvent
    | IterMetricsEvent
    | BatchMetricsEvent
    | RunCompletedEvent
)


@dataclass
class ExperimentEventLogger:
    exp_id: str
    method_id: str
    benchmark_id: str
    seed: int
    output_dir: Path
    debug_diagnostics: bool = False
    _file: IO[str] | None = field(init=False, default=None)
    _named_records: Dict[str, list[Dict[str, Any]]] = field(init=False, default_factory=dict)
    _diagnostics_dir: Path | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file = (self.output_dir / "events.jsonl").open("a", buffering=1)
        if self.debug_diagnostics:
            self._diagnostics_dir = self.output_dir / "debug_diagnostics"
            self._diagnostics_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        if self._file and not self._file.closed:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()
        if self.debug_diagnostics and self._diagnostics_dir is not None:
            for stream_name, records in self._named_records.items():
                output_path = self._diagnostics_dir / f"{stream_name}.json"
                output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        self._named_records.clear()

    def log(self, event: ExperimentEvent) -> None:
        payload = dict(event)
        payload.setdefault("exp_id", self.exp_id)
        payload.setdefault("method_id", self.method_id)
        payload.setdefault("benchmark_id", self.benchmark_id)
        payload.setdefault("seed", self.seed)
        payload.setdefault("timestamp", time.time())
        if self._file is None:
            raise RuntimeError("Logger not initialized")
        self._file.write(json.dumps(payload) + "\n")

    def log_named(self, stream_name: str, payload: Mapping[str, Any]) -> None:
        if not self.debug_diagnostics:
            return
        event_payload = dict(payload)
        event_payload.setdefault("exp_id", self.exp_id)
        event_payload.setdefault("method_id", self.method_id)
        event_payload.setdefault("benchmark_id", self.benchmark_id)
        event_payload.setdefault("seed", self.seed)
        event_payload.setdefault("timestamp", time.time())
        self._named_records.setdefault(stream_name, []).append(event_payload)


def detect_git_commit(repo_root: Optional[str] = None) -> str:
    try:
        root = repo_root or Path(__file__).resolve().parents[2]
        head = (Path(root) / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(" ")[1].strip()
            ref_path = Path(root) / ".git" / ref
            if ref_path.exists():
                return ref_path.read_text().strip()
        return head
    except Exception:
        return "unknown"


def default_meta(config_path: str, max_iterations: int, parallel_runs: int) -> Dict[str, str | int]:
    return {
        "config_path": config_path,
        "git_commit": detect_git_commit(),
        "hostname": socket.gethostname(),
        "max_iterations": max_iterations,
        "parallel_runs": parallel_runs,
    }


@contextmanager
def timed_event(
    logger: ExperimentEventLogger | None,
    category: str,
    iter_idx: int,
) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        if logger is None:
            return
        logger.log(
            TimingEvent(
                event_type="timing",
                exp_id=logger.exp_id,
                method_id=logger.method_id,
                benchmark_id=logger.benchmark_id,
                seed=logger.seed,
                timestamp=time.time(),
                iter_idx=iter_idx,
                category=category,  # type: ignore[arg-type]
                duration_s=time.perf_counter() - start,
            )
        )
