from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


ParamValue = float | int | str | bool
PhaseParams = dict[str, ParamValue]
FullConfig = dict[int, PhaseParams]


def canonicalize_param_value(value: Any, round_digits: int = 3) -> ParamValue | Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return round(value, max(round_digits, 0))
    return value


def canonicalize_phase_params(params: Mapping[str, Any], round_digits: int = 3) -> PhaseParams:
    return {
        str(key): canonicalize_param_value(value, round_digits=round_digits)
        for key, value in sorted(params.items(), key=lambda item: str(item[0]))
    }


def canonical_phase_params_key(params: Mapping[str, Any], round_digits: int = 3) -> str:
    canonical = canonicalize_phase_params(params, round_digits=round_digits)
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"))


def phase_params_hash(phase_idx: int, params: Mapping[str, Any], round_digits: int = 3) -> str:
    payload = canonical_phase_params_key(params, round_digits=round_digits)
    return hashlib.sha256(f"{phase_idx}|{payload}".encode("utf-8")).hexdigest()


@dataclass
class ActionCandidate:
    phase_idx: int
    params: PhaseParams
    canonical_round_digits: int = 3
    param_hash: str = field(init=False)
    prior: float | None = None
    created_at_iter: int | None = None
    remaining_params: FullConfig | None = None
    full_config: FullConfig | None = None
    selection_eval: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.param_hash = phase_params_hash(
            self.phase_idx,
            self.params,
            round_digits=self.canonical_round_digits,
        )


class TreeNode:
    def __init__(
        self,
        parent: Optional["TreeNode"] = None,
        phase_idx: int = 0,
        params: Optional[PhaseParams] = None,
        prior: float = 1.0,
    ) -> None:
        self.parent = parent
        self.phase_idx = phase_idx
        self.params: PhaseParams = params or {}
        self.prior = float(prior)
        self.children: list["TreeNode"] = []
        self.exhausted = False

        self.visits = 0
        self.value_sum = 0.0
        self.value_avg = 0.0
        self.virtual_loss = 0.0

        self.n_real = 0
        self.real_value_sum = 0.0
        self.Q_real = 0.0

        self.n_trials = 0
        self.n_success = 0
        self.n_clean = 0
        self.success_value_sum = 0.0
        self.Q_success = 0.0
        self.archive_value_sum = 0.0
        self.Q_archive = 0.0
        self.frontier_value = 0.0
        self.frontier_updates = 0
        self.frontier_last_delta_hv = 0.0
        self.hv_core_frontier_value = 0.0
        self.hv_core_frontier_updates = 0
        self.hv_core_frontier_last_delta_hv = 0.0
        self.rollout_tail_params: FullConfig | None = None
        self.rollout_full_config: FullConfig | None = None
        self.selection_eval: dict[str, Any] | None = None

        self.id = id(self)


    def add_child(self, child_node: "TreeNode") -> None:
        self.children.append(child_node)
        child_node.parent = self


    @property
    def p_feasible(self) -> float:
        return float(self.n_success) / float(self.n_trials) if self.n_trials > 0 else 0.0

    def record_success(
        self,
        score: float,
        *,
        clean: bool = False,
        archive_reward: float = 0.0,
        use_archive_value_for_q: bool = False,
    ) -> None:
        self.visits += 1
        self.value_sum += score
        self.value_avg = self.value_sum / max(1, self.visits)

        self.n_trials += 1
        self.n_real = self.n_trials
        self.n_success += 1
        if clean:
            self.n_clean += 1
        self.success_value_sum += score
        self.archive_value_sum += max(0.0, float(archive_reward))
        self.Q_archive = self.archive_value_sum / max(1, self.n_trials)
        self.Q_success = self.success_value_sum / max(1, self.n_success)
        self.real_value_sum = self.archive_value_sum if use_archive_value_for_q else self.success_value_sum
        self.Q_real = self.Q_archive if use_archive_value_for_q else self.Q_success

    def record_failure(self, *, use_archive_value_for_q: bool = False) -> None:
        self.visits += 1
        self.value_avg = self.value_sum / max(1, self.visits)
        self.n_trials += 1
        self.n_real = self.n_trials
        self.Q_archive = self.archive_value_sum / max(1, self.n_trials)
        self.real_value_sum = self.archive_value_sum if use_archive_value_for_q else self.success_value_sum
        self.Q_real = self.Q_archive if use_archive_value_for_q else self.Q_success

    def record_frontier_observation(self, delta_hv: float, *, alpha: float) -> None:
        clipped_alpha = max(0.0, min(1.0, float(alpha)))
        observed_delta_hv = max(0.0, float(delta_hv))
        self.frontier_last_delta_hv = observed_delta_hv
        if self.frontier_updates <= 0:
            self.frontier_value = observed_delta_hv
            self.frontier_updates = 1
            return
        self.frontier_value = (clipped_alpha * observed_delta_hv) + (
            (1.0 - clipped_alpha) * float(self.frontier_value)
        )
        self.frontier_updates += 1

    def record_hv_core_frontier_observation(self, delta_hv: float, *, alpha: float) -> None:
        clipped_alpha = max(0.0, min(1.0, float(alpha)))
        observed_delta_hv = max(0.0, float(delta_hv))
        self.hv_core_frontier_last_delta_hv = observed_delta_hv
        if self.hv_core_frontier_updates <= 0:
            self.hv_core_frontier_value = observed_delta_hv
            self.hv_core_frontier_updates = 1
            return
        self.hv_core_frontier_value = (clipped_alpha * observed_delta_hv) + (
            (1.0 - clipped_alpha) * float(self.hv_core_frontier_value)
        )
        self.hv_core_frontier_updates += 1

