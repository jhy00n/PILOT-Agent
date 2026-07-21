from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional



def resolve_selection_eval_config(runtime_config: Mapping[str, Any]) -> Dict[str, Any]:
    legacy = dict(runtime_config.get("surrogate", {}) or {})
    triage_alias = dict(runtime_config.get("triage", {}) or {})
    modern = dict(runtime_config.get("selection_eval", {}) or {})
    merged = dict(legacy)
    merged.update(triage_alias)
    merged.update(modern)
    return merged




@dataclass(frozen=True)
class SurrogateConfig:
    warmup_min_real_runs: int = 8
    posterior_samples: int = 32
    execute_score_mode: str = "scalar_utility"
    execute_hv_blend_beta: float = 0.20
    lambda_cov: float = 0.15
    lambda_unc: float = 0.40
    lambda_cov_audit: float = 0.5
    feasibility_mode: str = "product"
    min_execute_feasibility: float = 0.30
    min_audit_feasibility: float = 0.05
    infeasible_sample_delta_hv_zero: bool = True
    normalize_expected_delta_hv: bool = True
    delta_hv_normalizer: str = "running_max"
    coverage_mode: str = "nn_distance"
    coverage_clip_min: float = 0.0
    coverage_clip_max: float = 1.0
    uncertainty_mode: str = "hv_gain_sigma"
    uncertainty_clip_min: float = 0.0
    uncertainty_clip_max: float = 1.0
    execute_score_threshold: float = 0.05
    audit_score_threshold: float = 0.40
    max_audit_ratio: float = 0.25
    max_execute_batch: int = 8
    min_execute_per_batch: int = 1
    min_audit_per_batch: int = 1
    audit_coverage_threshold: float = 0.20
    empty_archive_coverage_bonus: float = 1.0


@dataclass(frozen=True)
class SurrogateDecision:
    should_run: bool
    label: str
    reason: str
    feasible: Optional[bool] = None


class SurrogatePolicy:
    def __init__(self, config: SurrogateConfig) -> None:
        self.config = config

    @classmethod
    def from_dict(
        cls,
        config: Mapping[str, object],
        *,
        parallel_runs: int = 1,
    ) -> "SurrogatePolicy":
        warmup_min_real_runs_raw = config.get("warmup_min_real_runs")
        if warmup_min_real_runs_raw is None and config.get("warmup_batches") is not None:
            warmup_min_real_runs_raw = int(config.get("warmup_batches", 0)) * max(1, int(parallel_runs))

        min_execute_feasibility = config.get("min_execute_feasibility", config.get("execute_feasibility_threshold", 0.30))
        min_audit_feasibility = config.get(
            "min_audit_feasibility",
            config.get("audit_feasibility_floor", config.get("skip_feasibility_threshold", 0.05)),
        )

        policy_cfg = SurrogateConfig(
            warmup_min_real_runs=8 if warmup_min_real_runs_raw is None else int(warmup_min_real_runs_raw),
            posterior_samples=int(config.get("posterior_samples", 32)),
            execute_score_mode=str(config.get("execute_score_mode", "scalar_utility")),
            execute_hv_blend_beta=float(config.get("execute_hv_blend_beta", 0.20)),
            lambda_cov=float(config.get("lambda_cov", 0.15)),
            lambda_unc=float(config.get("lambda_unc", 0.40)),
            lambda_cov_audit=float(config.get("lambda_cov_audit", 0.5)),
            feasibility_mode=str(config.get("feasibility_mode", "product")),
            min_execute_feasibility=float(min_execute_feasibility),
            min_audit_feasibility=float(min_audit_feasibility),
            infeasible_sample_delta_hv_zero=bool(config.get("infeasible_sample_delta_hv_zero", True)),
            normalize_expected_delta_hv=bool(config.get("normalize_expected_delta_hv", True)),
            delta_hv_normalizer=str(config.get("delta_hv_normalizer", "running_max")),
            coverage_mode=str(config.get("coverage_mode", "nn_distance")),
            coverage_clip_min=float(config.get("coverage_clip_min", 0.0)),
            coverage_clip_max=float(config.get("coverage_clip_max", 1.0)),
            uncertainty_mode=str(config.get("uncertainty_mode", "hv_gain_sigma")),
            uncertainty_clip_min=float(config.get("uncertainty_clip_min", 0.0)),
            uncertainty_clip_max=float(config.get("uncertainty_clip_max", 1.0)),
            execute_score_threshold=float(config.get("execute_score_threshold", 0.05)),
            audit_score_threshold=float(config.get("audit_score_threshold", 0.40)),
            max_audit_ratio=float(config.get("max_audit_ratio", 0.25)),
            max_execute_batch=int(config.get("max_execute_batch", 8)),
            min_execute_per_batch=max(0, int(config.get("min_execute_per_batch", 1))),
            min_audit_per_batch=max(0, int(config.get("min_audit_per_batch", 1))),
            audit_coverage_threshold=float(config.get("audit_coverage_threshold", 0.20)),
            empty_archive_coverage_bonus=float(config.get("empty_archive_coverage_bonus", 1.0)),
        )
        return cls(policy_cfg)

