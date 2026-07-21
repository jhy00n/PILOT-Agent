from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, TYPE_CHECKING

from search.normalization import normalize_positive_scalar
from search.tree import ActionCandidate, FullConfig, TreeNode, canonicalize_phase_params
from utils.config import (
    resolve_ablation_archive_aware_selection_enabled,
    resolve_ablation_frontier_memory_enabled,
)
from utils.events import ExperimentEventLogger, TimingEvent
from utils.tracing import drop_self, summarize_tree_node, weave

if TYPE_CHECKING:
    from llm.generator import GeneratorAgent
    from search.objectives import ObjectiveProfile

logger = logging.getLogger(__name__)


class MCTS:
    def __init__(
        self,
        root: TreeNode,
        generator_agent: "GeneratorAgent",
        config: Dict[str, Any],
        event_logger: Optional[ExperimentEventLogger] = None,
        selection_evaluator: Optional[Callable[[FullConfig], Mapping[str, Any]]] = None,
    ) -> None:
        self.root = root
        self.generator_agent = generator_agent
        self.config = config
        self.event_logger = event_logger
        self.selection_evaluator = selection_evaluator

        mcts_cfg = config.get("mcts", {}) or {}
        pw_cfg = mcts_cfg.get("progressive_widening", {}) or {}
        selection_eval_cfg = config.get("selection_eval", {}) or {}

        self.max_depth = int(mcts_cfg.get("max_depth", 5))
        self.c_puct = float(mcts_cfg.get("c_puct", 1.5))
        self.topk_candidates = int(mcts_cfg.get("topk_candidates", 12))
        self.selection_new_candidates = int(mcts_cfg.get("selection_new_candidates", self.topk_candidates))
        self.lambda_feasible = float(mcts_cfg.get("lambda_feasible", 0.25))
        self.failure_penalty = float(mcts_cfg.get("failure_penalty", -10.0))
        self.failure_neutral_reward = float(mcts_cfg.get("failure_neutral_reward", 0.0))
        self.value_normalization_window = int(mcts_cfg.get("value_normalization_window", 64))
        self.value_normalization_epsilon = float(mcts_cfg.get("value_normalization_epsilon", 1e-6))
        self.frontier_ewma_alpha = float(mcts_cfg.get("frontier_ewma_alpha", 0.30))
        self.frontier_value_weight = float(mcts_cfg.get("frontier_value_weight", 0.0))
        self.frontier_new_node_score_weight = float(
            mcts_cfg.get("frontier_new_node_score_weight", self.frontier_value_weight)
        )
        self.use_hv_core_frontier_memory = bool(mcts_cfg.get("use_hv_core_frontier_memory", False))
        self.frontier_blend_mode = str(mcts_cfg.get("frontier_blend_mode", "rave")).lower()
        self.frontier_rave_equivalence_k = float(mcts_cfg.get("frontier_rave_equivalence_k", 4.0))
        self.frontier_value_normalizer = str(
            mcts_cfg.get(
                "frontier_value_normalizer",
                selection_eval_cfg.get("delta_hv_normalizer", "running_max"),
            )
        ).lower()
        self.frontier_value_normalizer_percentile = float(
            mcts_cfg.get("frontier_value_normalizer_percentile", 0.95)
        )
        self.use_archive_return_for_q = bool(mcts_cfg.get("use_archive_return_for_q", True))
        self.archive_reward_mode = str(mcts_cfg.get("archive_reward_mode", "log1p_delta_hv")).lower()
        self.archive_value_normalizer = str(
            mcts_cfg.get(
                "archive_value_normalizer",
                selection_eval_cfg.get("delta_hv_normalizer", "running_max"),
            )
        ).lower()
        self.archive_value_normalizer_percentile = float(
            mcts_cfg.get("archive_value_normalizer_percentile", self.frontier_value_normalizer_percentile)
        )
        self.occupancy_regularizer_weight = float(mcts_cfg.get("occupancy_regularizer_weight", 0.0))
        self.occupancy_smoothing_tau = float(mcts_cfg.get("occupancy_smoothing_tau", 1.0))
        self.selection_eval_new_candidate_topk = max(
            0,
            int(mcts_cfg.get("selection_eval_new_candidate_topk", self.selection_new_candidates)),
        )
        self.selection_eval_skip_existing_when_archive_q_ready = bool(
            mcts_cfg.get("selection_eval_skip_existing_when_archive_q_ready", False)
        )

        self.pw_enabled = bool(pw_cfg.get("enabled", True))
        self.pw_k = float(pw_cfg.get("k", 2.0))
        self.pw_alpha = float(pw_cfg.get("alpha", 0.5))
        self.min_visits_per_child = float(mcts_cfg.get("min_visits_per_child", 2.0))
        self.archive_aware_selection_enabled = resolve_ablation_archive_aware_selection_enabled(config)
        self.frontier_memory_enabled = resolve_ablation_frontier_memory_enabled(config)

        self._last_generation_stats: Dict[str, Any] = {}
        self._iter_counter = 0
        self._selection_events = 0
        self._root_selection_events = 0
        self._root_new_child_events = 0
        self._selection_both_present_events = 0
        self._selection_both_present_root_events = 0
        self._selection_selected_new_when_both_present = 0
        self._selection_selected_existing_when_both_present = 0
        self._selection_selected_new_when_both_present_root = 0
        self._selection_eval_events = 0
        self._selection_selected_occupancy_bonus_sum = 0.0
        self._selection_selected_existing_with_occupancy_bonus_events = 0
        self._selection_selected_existing_occupancy_bonus_sum = 0.0
        self._selection_occupancy_flip_candidate_events = 0
        self._selection_occupancy_flip_candidate_root_events = 0
        self._selection_occupancy_flip_kind_events = 0
        self._selection_occupancy_flip_kind_root_events = 0
        self._selection_pool_new_fraction_sum = 0.0
        self._selection_best_new_minus_existing_sum = 0.0
        self._selection_selected_minus_other_sum = 0.0
        self._selection_existing_wins_despite_best_new_higher = 0
        self._selection_new_wins_despite_best_existing_higher = 0
        self._selection_near_tie_events = 0
        self._selection_by_parent_phase: Dict[int, Dict[str, int]] = {}
        self._pw_events = 0
        self._pw_blocked_events = 0
        self._recent_measured_rewards: list[float] = []
        self._recent_measured_archive_rewards: list[float] = []
        self._recent_measured_delta_hv: list[float] = []
        self._canonical_round_digits = int(getattr(self.generator_agent, "canonical_round_digits", 3))
        self._prompt_history: list[Mapping[str, Any]] = []
        self._prompt_fail_counts: Dict[str, int] = {}
        self._selection_eval_cache: Dict[str, Dict[str, Any]] = {}
        self._last_selection_trace_summary: Dict[str, Any] = {}

    def _record_timing(self, category: str, duration: float, iter_idx: int = -1) -> None:
        if not self.event_logger or duration <= 0:
            return
        self.event_logger.log(
            TimingEvent(
                event_type="timing",
                exp_id=self.event_logger.exp_id,
                method_id=self.event_logger.method_id,
                benchmark_id=self.event_logger.benchmark_id,
                seed=self.event_logger.seed,
                timestamp=time.time(),
                iter_idx=iter_idx,
                category=category,  # type: ignore[arg-type]
                duration_s=duration,
            )
        )

    def _active_children(self, node: TreeNode) -> list[TreeNode]:
        return [child for child in node.children if not child.exhausted]

    def _make_action_candidate(self, phase_idx: int, params: Dict[str, Any]) -> ActionCandidate:
        return ActionCandidate(
            phase_idx=phase_idx,
            params=params,
            canonical_round_digits=self._canonical_round_digits,
        )

    def _normalize_generated_candidate_record(
        self,
        next_phase: int,
        payload: Mapping[str, Any],
    ) -> Dict[str, Any] | None:
        params = payload.get("params")
        if not isinstance(params, Mapping):
            return None
        remaining_params: FullConfig = {}
        remaining_raw = payload.get("remaining_parameters")
        if isinstance(remaining_raw, Mapping):
            for raw_phase_idx, phase_params in remaining_raw.items():
                try:
                    phase_idx = int(raw_phase_idx)
                except (TypeError, ValueError):
                    continue
                if (
                    phase_idx <= next_phase
                    or phase_idx > self.max_depth
                    or not isinstance(phase_params, Mapping)
                ):
                    continue
                remaining_params[phase_idx] = dict(phase_params)
        return {
            "params": dict(params),
            "remaining_parameters": remaining_params,
        }

    def _generate_new_candidate_records(
        self,
        node: TreeNode,
        objective_profile: "ObjectiveProfile",
        *,
        next_phase: int,
        new_budget: int,
        diversity_boost: bool,
    ) -> list[Dict[str, Any]]:
        generate_with_suffix = getattr(self.generator_agent, "generate_next_phase_candidates_with_suffix", None)
        if callable(generate_with_suffix):
            try:
                generated = generate_with_suffix(
                    node,
                    objective_profile,
                    next_phase_idx=next_phase,
                    k=new_budget,
                    history=self._prompt_history,
                    fail_counts=self._prompt_fail_counts,
                    diversity_boost=diversity_boost,
                )
            except TypeError:
                generated = None
            if isinstance(generated, Sequence):
                normalized: list[Dict[str, Any]] = []
                for entry in generated:
                    if not isinstance(entry, Mapping):
                        continue
                    record = self._normalize_generated_candidate_record(next_phase, entry)
                    if record is not None:
                        normalized.append(record)
                if normalized:
                    return normalized

        generated = self.generator_agent.generate_next_phase_candidates(
            node,
            objective_profile,
            next_phase_idx=next_phase,
            k=new_budget,
            history=self._prompt_history,
            fail_counts=self._prompt_fail_counts,
            diversity_boost=diversity_boost,
        )
        normalized: list[Dict[str, Any]] = []
        for params in generated:
            if not isinstance(params, Mapping):
                continue
            normalized.append({"params": dict(params), "remaining_parameters": {}})
        return normalized

    def _max_children_allowed(self, node: TreeNode) -> int:
        if not self.pw_enabled:
            return self.selection_new_candidates + len(self._active_children(node))
        parent_visits = max(1.0, float(node.visits))
        allowed = int(math.floor(self.pw_k * (parent_visits ** self.pw_alpha)))
        return max(1, allowed)

    def _candidate_generation_budget(self, node: TreeNode) -> int:
        active_children = self._active_children(node)
        if active_children and node.visits < (self.min_visits_per_child * len(active_children)):
            return 0
        if not self.pw_enabled:
            return self.selection_new_candidates
        remaining = self._max_children_allowed(node) - len(active_children)
        if not active_children:
            remaining = max(1, remaining)
        return max(0, min(self.selection_new_candidates, remaining))

    def set_prompt_context(
        self,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
        fail_counts: Mapping[str, int] | None = None,
    ) -> None:
        self._prompt_history = [dict(row) for row in (history or [])]
        self._prompt_fail_counts = {
            str(key): int(value)
            for key, value in dict(fail_counts or {}).items()
            if int(value) > 0
        }

    def set_selection_evaluator(
        self,
        evaluator: Optional[Callable[[FullConfig], Mapping[str, Any]]],
    ) -> None:
        self.selection_evaluator = evaluator
        self._selection_eval_cache = {}

    def _phase_overrides_from_node(self, node: TreeNode) -> FullConfig:
        overrides: FullConfig = {}
        cursor: Optional[TreeNode] = node
        while cursor is not None and cursor.parent is not None:
            overrides[cursor.phase_idx] = dict(cursor.params)
            cursor = cursor.parent
        return {phase_idx: overrides[phase_idx] for phase_idx in sorted(overrides)}

    def _canonical_rollout_key(self, rollout_config: FullConfig) -> str:
        payload = {
            str(phase_idx): canonicalize_phase_params(params, round_digits=self._canonical_round_digits)
            for phase_idx, params in sorted(rollout_config.items())
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def _evaluate_rollout_config(self, rollout_config: FullConfig) -> Dict[str, Any] | None:
        if self.selection_evaluator is None:
            return None
        rollout_key = self._canonical_rollout_key(rollout_config)
        cached = self._selection_eval_cache.get(rollout_key)
        if cached is not None:
            return dict(cached)
        evaluated = dict(self.selection_evaluator(rollout_config))
        self._selection_eval_cache[rollout_key] = dict(evaluated)
        return evaluated

    def _complete_rollout_overrides(
        self,
        start_node: TreeNode,
        objective_profile: "ObjectiveProfile",
        *,
        diversity_boost: bool = False,
    ) -> tuple[FullConfig, FullConfig]:
        rollout_full_config = self._phase_overrides_from_node(start_node)
        rollout_tail_params: FullConfig = {}
        if start_node.phase_idx >= self.max_depth:
            return rollout_full_config, rollout_tail_params

        generated_remaining: FullConfig = {}
        generate_parameters = getattr(self.generator_agent, "generate_parameters", None)
        if callable(generate_parameters):
            start = time.perf_counter()
            try:
                generated_raw = generate_parameters(
                    start_node,
                    objective_profile,
                    history=self._prompt_history,
                    fail_counts=self._prompt_fail_counts,
                )
            except TypeError:
                generated_raw = generate_parameters(start_node, objective_profile)
            self._record_timing("expansion", time.perf_counter() - start, iter_idx=start_node.phase_idx)
            if isinstance(generated_raw, Mapping):
                for key, value in generated_raw.items():
                    try:
                        phase_idx = int(key)
                    except (TypeError, ValueError):
                        continue
                    if (
                        phase_idx > start_node.phase_idx
                        and phase_idx <= self.max_depth
                        and isinstance(value, Mapping)
                    ):
                        generated_remaining[phase_idx] = dict(value)

        cursor = start_node
        for phase_idx in range(start_node.phase_idx + 1, self.max_depth + 1):
            phase_params = generated_remaining.get(phase_idx)
            if phase_params is None:
                start = time.perf_counter()
                generated = self.generator_agent.generate_next_phase_candidates(
                    cursor,
                    objective_profile,
                    next_phase_idx=phase_idx,
                    k=1,
                    history=self._prompt_history,
                    fail_counts=self._prompt_fail_counts,
                    diversity_boost=diversity_boost,
                )
                self._record_timing("expansion", time.perf_counter() - start, iter_idx=cursor.phase_idx)
                phase_params = (
                    dict(generated[0]) if generated else self.generator_agent.fallback_phase_params(phase_idx)
                )
            else:
                phase_params = dict(phase_params)
            rollout_tail_params[phase_idx] = phase_params
            rollout_full_config[phase_idx] = phase_params
            cursor = TreeNode(parent=cursor, phase_idx=phase_idx, params=phase_params, prior=1.0)
        return rollout_full_config, rollout_tail_params

    def _prepare_new_candidate_rollout(
        self,
        parent: TreeNode,
        candidate: ActionCandidate,
        objective_profile: "ObjectiveProfile",
        *,
        diversity_boost: bool = False,
    ) -> None:
        rollout_full_config = candidate.full_config
        if rollout_full_config is None:
            temp_child = TreeNode(
                parent=parent,
                phase_idx=candidate.phase_idx,
                params=dict(candidate.params),
                prior=float(candidate.prior if candidate.prior is not None else 1.0),
            )
            rollout_full_config, rollout_tail_params = self._complete_rollout_overrides(
                temp_child,
                objective_profile,
                diversity_boost=diversity_boost,
            )
            candidate.remaining_params = rollout_tail_params
            candidate.full_config = rollout_full_config
        rollout_eval_config = candidate.full_config or rollout_full_config
        candidate.selection_eval = (
            self._evaluate_rollout_config(rollout_eval_config)
            if rollout_eval_config is not None
            else None
        )

    def _ensure_child_rollout(
        self,
        child: TreeNode,
        objective_profile: "ObjectiveProfile",
        *,
        diversity_boost: bool = False,
    ) -> None:
        if child.rollout_full_config is None:
            rollout_full_config, rollout_tail_params = self._complete_rollout_overrides(
                child,
                objective_profile,
                diversity_boost=diversity_boost,
            )
            child.rollout_full_config = rollout_full_config
            child.rollout_tail_params = rollout_tail_params
        child.selection_eval = self._evaluate_rollout_config(
            child.rollout_full_config or self._phase_overrides_from_node(child)
        )

    def _assign_priors(
        self,
        parent_node: TreeNode,
        existing_children: list[TreeNode],
        new_candidates: list[ActionCandidate],
    ) -> None:
        total = len(existing_children) + len(new_candidates)
        if total == 0:
            return
        uniform = 1.0 / total
        for child in existing_children:
            child.prior = uniform
        for candidate in new_candidates:
            candidate.prior = uniform

    def _build_candidate_set(
        self,
        node: TreeNode,
        objective_profile: "ObjectiveProfile",
        *,
        diversity_boost: bool = False,
    ) -> tuple[list[TreeNode], list[ActionCandidate]]:
        if node.phase_idx >= self.max_depth:
            return (self._active_children(node), [])

        next_phase = node.phase_idx + 1
        existing_children = self._active_children(node)
        blocked_by_min_visits = bool(
            existing_children and node.visits < (self.min_visits_per_child * len(existing_children))
        )
        pw_limit = self._max_children_allowed(node) if self.pw_enabled else None
        pw_remaining = (pw_limit - len(existing_children)) if pw_limit is not None else self.selection_new_candidates
        existing_hashes = {
            self._make_action_candidate(next_phase, child.params).param_hash
            for child in existing_children
        }
        new_candidates: list[ActionCandidate] = []
        new_budget = self._candidate_generation_budget(node)
        self._last_generation_stats = {
            "requested_k": new_budget,
            "returned_total": 0,
            "raw_children_returned": 0,
            "canonical_children_count": 0,
            "unique_candidate_pool_count": 0,
            "unique_count": 0,
            "selected_count": 0,
            "attempts": 0,
            "retry_count": 0,
            "duplicate_within_batch_count": 0,
            "duplicate_against_existing_count": 0,
            "candidate_generation_budget": new_budget,
            "existing_children_count": len(existing_children),
            "expansion_stop_reason": "generation_budget_zero" if new_budget <= 0 else None,
        }
        self._pw_events += 1
        if blocked_by_min_visits:
            self._pw_blocked_events += 1
        if self.event_logger:
            self.event_logger.log_named(
                "progressive_widening_diagnostics",
                {
                    "tree_iter": self._iter_counter,
                    "phase_idx": node.phase_idx,
                    "next_phase_idx": next_phase,
                    "parent_visits": node.visits,
                    "active_children": len(existing_children),
                    "pw_limit": pw_limit,
                    "pw_remaining": pw_remaining,
                    "pw_blocked_by_min_visits": blocked_by_min_visits,
                    "candidate_generation_budget": new_budget,
                    "selection_new_candidates": self.selection_new_candidates,
                    "progressive_widening_enabled": self.pw_enabled,
                    "progressive_widening_k": self.pw_k,
                    "progressive_widening_alpha": self.pw_alpha,
                    "min_visits_per_child": self.min_visits_per_child,
                },
            )
        if new_budget > 0:
            start = time.perf_counter()
            generated_records = self._generate_new_candidate_records(
                node,
                objective_profile,
                next_phase=next_phase,
                new_budget=new_budget,
                diversity_boost=diversity_boost,
            )
            self._record_timing("expansion", time.perf_counter() - start, iter_idx=node.phase_idx)
            generator_stats = self.generator_agent.get_last_generation_stats()

            seen_new: set[str] = set()
            duplicate_within_batch_count = 0
            duplicate_against_existing_count = 0
            parent_prefix = self._phase_overrides_from_node(node)
            for record in generated_records:
                params = record.get("params")
                if not isinstance(params, Mapping):
                    continue
                candidate = self._make_action_candidate(next_phase, params)
                remaining_params = record.get("remaining_parameters")
                if isinstance(remaining_params, Mapping) and remaining_params:
                    candidate.remaining_params = {
                        int(phase_idx): dict(phase_params)
                        for phase_idx, phase_params in sorted(remaining_params.items())
                        if isinstance(phase_params, Mapping)
                    }
                    candidate.full_config = {
                        **parent_prefix,
                        next_phase: dict(candidate.params),
                        **candidate.remaining_params,
                    }
                if candidate.param_hash in existing_hashes:
                    duplicate_against_existing_count += 1
                    continue
                if candidate.param_hash in seen_new:
                    duplicate_within_batch_count += 1
                    continue
                candidate.created_at_iter = self._iter_counter
                new_candidates.append(candidate)
                seen_new.add(candidate.param_hash)

            self._last_generation_stats = {
                **generator_stats,
                "requested_k": new_budget,
                "returned_candidate_count": len(generated_records),
                "selected_count": len(new_candidates),
                "unique_count": len(new_candidates),
                "duplicate_within_batch_count": duplicate_within_batch_count,
                "duplicate_against_existing_count": duplicate_against_existing_count,
                "candidate_generation_budget": new_budget,
                "existing_children_count": len(existing_children),
            }

            if not new_candidates:
                fallback = self._make_action_candidate(
                    next_phase,
                    self.generator_agent.fallback_phase_params(next_phase),
                )
                if fallback.param_hash not in existing_hashes:
                    fallback.created_at_iter = self._iter_counter
                    new_candidates.append(fallback)
                    self._last_generation_stats["selected_count"] = len(new_candidates)
                    self._last_generation_stats["unique_count"] = len(new_candidates)

            if self.event_logger:
                canonical_children_count = int(self._last_generation_stats.get("canonical_children_count", 0) or 0)
                unique_candidate_pool_count = int(
                    self._last_generation_stats.get("unique_candidate_pool_count", 0) or 0
                )
                self.event_logger.log_named(
                    "expansion_uniqueness_diagnostics",
                    {
                        "tree_iter": self._iter_counter,
                        "phase_idx": node.phase_idx,
                        "next_phase_idx": next_phase,
                        "active_children": len(existing_children),
                        "candidate_generation_budget": new_budget,
                        "pw_remaining": pw_remaining,
                        "raw_children_returned": self._last_generation_stats.get("raw_children_returned"),
                        "canonical_children_count": canonical_children_count,
                        "unique_candidate_pool_count": unique_candidate_pool_count,
                        "selected_unique_children_count": len(new_candidates),
                        "duplicate_within_batch_count": self._last_generation_stats.get(
                            "duplicate_within_batch_count"
                        ),
                        "duplicate_against_existing_count": self._last_generation_stats.get(
                            "duplicate_against_existing_count"
                        ),
                        "retry_count": self._last_generation_stats.get("retry_count"),
                        "attempts": self._last_generation_stats.get("attempts"),
                        "expansion_stop_reason": self._last_generation_stats.get("expansion_stop_reason"),
                        "unique_fraction_after_canonicalization": (
                            unique_candidate_pool_count / float(canonical_children_count)
                            if canonical_children_count
                            else None
                        ),
                    },
                )

        self._assign_priors(node, existing_children, new_candidates)
        if self.selection_evaluator is not None:
            for child in existing_children:
                self._ensure_child_rollout(
                    child,
                    objective_profile,
                    diversity_boost=diversity_boost,
                )
            for candidate in self._new_candidates_for_rollout_eval(new_candidates):
                self._prepare_new_candidate_rollout(
                    node,
                    candidate,
                    objective_profile,
                    diversity_boost=diversity_boost,
                )
        return existing_children, new_candidates

    def _select_child(
        self,
        node: TreeNode,
        combined: "Sequence[TreeNode | ActionCandidate]",
    ) -> "TreeNode | ActionCandidate":
        """Child-selection seam during tree descent.

        Base policy = the archive-aware PUCT traversal score. Subclasses (e.g. the
        no_tree_search ablation) override this to descend the same phase-prefix
        tree with a different policy, without touching the rest of the loop.
        """
        return max(
            combined,
            key=lambda candidate: self._candidate_score(node, candidate, total_candidates=len(combined)),
        )

    def _candidate_score(
        self,
        parent: TreeNode,
        candidate: TreeNode | ActionCandidate,
        *,
        total_candidates: int,
    ) -> float:
        return float(
            self._candidate_score_components(
                parent,
                candidate,
                total_candidates=total_candidates,
            )["total_selection_score"]
        )

    def _record_measured_delta_hv(self, delta_hv: float) -> None:
        observed_delta_hv = max(0.0, float(delta_hv))
        if self.use_hv_core_frontier_memory and observed_delta_hv <= 0.0:
            return
        self._recent_measured_delta_hv.append(observed_delta_hv)
        window = max(1, self.value_normalization_window)
        if len(self._recent_measured_delta_hv) > window:
            self._recent_measured_delta_hv = self._recent_measured_delta_hv[-window:]

    def _archive_reward_from_delta_hv(self, delta_hv: float) -> float:
        observed_delta_hv = max(0.0, float(delta_hv))
        if self.archive_reward_mode == "raw_delta_hv":
            return observed_delta_hv
        return float(math.log1p(observed_delta_hv))

    def _record_measured_archive_reward(self, archive_reward: float) -> None:
        self._recent_measured_archive_rewards.append(max(0.0, float(archive_reward)))
        window = max(1, self.value_normalization_window)
        if len(self._recent_measured_archive_rewards) > window:
            self._recent_measured_archive_rewards = self._recent_measured_archive_rewards[-window:]

    def _normalize_archive_value(self, archive_value: float) -> float:
        return normalize_positive_scalar(
            archive_value,
            self._recent_measured_archive_rewards,
            mode=self.archive_value_normalizer,
            percentile=self.archive_value_normalizer_percentile,
        )

    def _can_use_measured_archive_value(self, candidate: TreeNode) -> bool:
        return (
            self.use_archive_return_for_q
            and candidate.n_trials > 0
            and bool(self._recent_measured_archive_rewards)
        )

    def _new_candidates_for_rollout_eval(
        self,
        new_candidates: Sequence[ActionCandidate],
    ) -> list[ActionCandidate]:
        return list(new_candidates)

    def _normalize_frontier_value(self, frontier_value: float) -> float:
        return normalize_positive_scalar(
            frontier_value,
            self._recent_measured_delta_hv,
            mode=self.frontier_value_normalizer,
            percentile=self.frontier_value_normalizer_percentile,
        )

    def _selection_blend_beta(self, measured_updates: int) -> float:
        if self.frontier_blend_mode != "rave":
            return 1.0
        k = max(0.0, float(self.frontier_rave_equivalence_k))
        if k <= 0.0:
            return 0.0
        m_i = max(0.0, float(measured_updates))
        return float(math.sqrt(k / ((3.0 * m_i) + k)))

    def _frontier_memory(self, node: TreeNode) -> tuple[float, int]:
        if not self.frontier_memory_enabled:
            return 0.0, 0
        if self.use_hv_core_frontier_memory:
            return float(node.hv_core_frontier_value), int(node.hv_core_frontier_updates)
        return float(node.frontier_value), int(node.frontier_updates)

    def _occupancy_regularizer(
        self,
        parent: TreeNode,
        candidate: TreeNode | ActionCandidate,
        *,
        total_candidates: int,
    ) -> tuple[float, float | None, float | None]:
        if self.occupancy_regularizer_weight <= 0.0 or total_candidates <= 1:
            return 0.0, None, None

        tau = max(0.0, float(self.occupancy_smoothing_tau))
        existing_children = self._active_children(parent)
        new_candidate_count = max(0, total_candidates - len(existing_children))
        occupancy_masses = [max(0.0, float(child.n_trials)) + tau for child in existing_children]
        occupancy_masses.extend([tau] * new_candidate_count)
        total_mass = sum(occupancy_masses)
        if total_mass <= 0.0:
            return 0.0, None, None

        if isinstance(candidate, TreeNode):
            candidate_mass = max(0.0, float(candidate.n_trials)) + tau
        else:
            candidate_mass = tau
        occupancy_probability = candidate_mass / total_mass
        uniform_probability = 1.0 / float(max(1, total_candidates))
        regularizer_score = max(0.0, 1.0 - (occupancy_probability / uniform_probability))
        occupancy_bonus = self.occupancy_regularizer_weight * regularizer_score
        return occupancy_bonus, regularizer_score, occupancy_probability

    def _candidate_score_components(
        self,
        parent: TreeNode,
        candidate: TreeNode | ActionCandidate,
        *,
        total_candidates: int,
    ) -> Dict[str, Any]:
        parent_visits = max(1, parent.visits)
        selection_eval = candidate.selection_eval if hasattr(candidate, "selection_eval") else None
        occupancy_bonus, occupancy_regularizer_score, occupancy_probability = self._occupancy_regularizer(
            parent,
            candidate,
            total_candidates=total_candidates,
        )
        if isinstance(candidate, TreeNode):
            child_visits_before = candidate.visits
            q_success_before = float(candidate.Q_success)
            q_archive_before = float(candidate.Q_archive)
            p_feasible_before = float(candidate.p_feasible)
            frontier_value_before, frontier_updates_before = self._frontier_memory(candidate)
            if selection_eval is not None:
                surrogate_score_before = float(selection_eval.get("expected_delta_hv_score", 0.0) or 0.0)
                acquisition_score_before = selection_eval.get("acquisition_score")
                objective_score_before = float(selection_eval.get("objective_score_normalized", 0.0) or 0.0)
                if self.archive_aware_selection_enabled:
                    rollout_selection_score_before = float(
                        (
                            acquisition_score_before
                            if acquisition_score_before is not None
                            else selection_eval.get("selection_score", surrogate_score_before)
                        )
                        or 0.0
                    )
                else:
                    rollout_selection_score_before = objective_score_before
                coverage_score_before = float(selection_eval.get("coverage_score", 0.0) or 0.0)
                counterfactual_value_before = rollout_selection_score_before
                if self.archive_aware_selection_enabled and self.frontier_memory_enabled:
                    frontier_score_normalized = self._normalize_frontier_value(frontier_value_before)
                    blend_beta = self._selection_blend_beta(frontier_updates_before)
                    surrogate_weighted_contribution = blend_beta * rollout_selection_score_before
                    frontier_weighted_contribution = (1.0 - blend_beta) * frontier_score_normalized
                    if frontier_updates_before > 0 and (1.0 - blend_beta) > 1.0e-12:
                        value_before = surrogate_weighted_contribution + frontier_weighted_contribution
                        value_source = (
                            "acquisition_score_frontier_blend_occupancy"
                            if acquisition_score_before is not None
                            else "selection_score_frontier_blend_occupancy"
                        )
                    else:
                        value_before = counterfactual_value_before
                        value_source = (
                            "acquisition_score_occupancy"
                            if acquisition_score_before is not None
                            else "selection_score_occupancy"
                        )
                else:
                    frontier_score_normalized = None
                    blend_beta = None
                    surrogate_weighted_contribution = None
                    frontier_weighted_contribution = None
                    value_before = counterfactual_value_before
                    value_source = (
                        "objective_score_occupancy"
                        if not self.archive_aware_selection_enabled
                        else (
                            "acquisition_score_occupancy"
                            if acquisition_score_before is not None
                            else "selection_score_occupancy"
                        )
                    )
                frontier_bonus = 0.0
            else:
                surrogate_score_before = None
                acquisition_score_before = None
                objective_score_before = None
                rollout_selection_score_before = None
                coverage_score_before = None
                frontier_score_normalized = None
                blend_beta = None
                surrogate_weighted_contribution = None
                frontier_weighted_contribution = None
                counterfactual_value_before = q_success_before + (self.lambda_feasible * p_feasible_before)
                use_measured_archive_value = self._can_use_measured_archive_value(candidate)
                if use_measured_archive_value:
                    value_before = self._normalize_archive_value(q_archive_before)
                    value_source = "measured_archive_return"
                else:
                    value_before = counterfactual_value_before
                    value_source = "legacy_q_success_occupancy"
                frontier_bonus = 0.0
            prior_weight = float(candidate.prior)
            selected_kind = "existing"
            candidate_phase_idx = candidate.phase_idx
        else:
            child_visits_before = 0
            q_success_before = 0.0
            q_archive_before = 0.0
            p_feasible_before = 0.0
            frontier_value_before = 0.0
            frontier_updates_before = 0
            if selection_eval is not None:
                surrogate_score_before = float(selection_eval.get("expected_delta_hv_score", 0.0) or 0.0)
                acquisition_score_before = selection_eval.get("acquisition_score")
                objective_score_before = float(selection_eval.get("objective_score_normalized", 0.0) or 0.0)
                if self.archive_aware_selection_enabled:
                    rollout_selection_score_before = float(
                        (
                            acquisition_score_before
                            if acquisition_score_before is not None
                            else selection_eval.get("selection_score", surrogate_score_before)
                        )
                        or 0.0
                    )
                else:
                    rollout_selection_score_before = objective_score_before
                coverage_score_before = float(selection_eval.get("coverage_score", 0.0) or 0.0)
                frontier_score_normalized = 0.0
                blend_beta = None
                surrogate_weighted_contribution = None
                frontier_weighted_contribution = None
                counterfactual_value_before = rollout_selection_score_before
                value_before = rollout_selection_score_before
                frontier_bonus = 0.0
                value_source = (
                    "objective_score_occupancy"
                    if not self.archive_aware_selection_enabled
                    else (
                        "acquisition_score_occupancy"
                        if acquisition_score_before is not None
                        else "selection_score_occupancy"
                    )
                )
            else:
                surrogate_score_before = None
                acquisition_score_before = None
                objective_score_before = None
                rollout_selection_score_before = None
                coverage_score_before = None
                frontier_score_normalized = None
                blend_beta = None
                surrogate_weighted_contribution = None
                frontier_weighted_contribution = None
                counterfactual_value_before = 0.0
                value_before = counterfactual_value_before
                frontier_value_before = float(parent.frontier_value)
                frontier_bonus = 0.0
                value_source = "legacy_new_candidate_occupancy"
            prior_weight = float(candidate.prior or 0.0)
            selected_kind = "new"
            candidate_phase_idx = candidate.phase_idx
        candidate_key = (
            f"{selected_kind}:{candidate_phase_idx}:"
            f"{json.dumps(canonicalize_phase_params(candidate.params, round_digits=self._canonical_round_digits), separators=(',', ':'), sort_keys=True)}"
        )
        u_bonus = self.c_puct * (
            math.sqrt(parent_visits) / (1 + child_visits_before)
        )
        total_selection_score = value_before + frontier_bonus + occupancy_bonus + u_bonus
        return {
            "candidate_key": candidate_key,
            "selected_kind": selected_kind,
            "phase_idx": candidate_phase_idx,
            "child_visits_before": child_visits_before,
            "Q_success_before": q_success_before,
            "Q_archive_before": q_archive_before,
            "p_feasible_before": p_feasible_before,
            "counterfactual_value_before": counterfactual_value_before,
            "value_before": value_before,
            "surrogate_score_before": surrogate_score_before,
            "rollout_selection_score_before": rollout_selection_score_before,
            "coverage_score_before": coverage_score_before,
            "frontier_value_before": frontier_value_before,
            "frontier_updates_before": frontier_updates_before,
            "frontier_score_normalized": frontier_score_normalized,
            "blend_beta": blend_beta,
            "surrogate_weighted_contribution": surrogate_weighted_contribution,
            "frontier_weighted_contribution": frontier_weighted_contribution,
            "frontier_bonus": frontier_bonus,
            "occupancy_bonus": occupancy_bonus,
            "occupancy_regularizer_score": occupancy_regularizer_score,
            "occupancy_probability": occupancy_probability,
            "prior_weight": prior_weight,
            "effective_c_puct": self.c_puct,
            "u_bonus": u_bonus,
            "total_selection_score": total_selection_score,
            "selection_value_source": value_source,
            "expected_delta_hv_score": (
                None if selection_eval is None else float(selection_eval.get("expected_delta_hv_score", 0.0) or 0.0)
            ),
            "expected_delta_hv_raw": (
                None if selection_eval is None else float(selection_eval.get("expected_delta_hv_raw", 0.0) or 0.0)
            ),
            "acquisition_score_before": (
                None if selection_eval is None else float(selection_eval.get("acquisition_score", 0.0) or 0.0)
            ),
            "objective_score_before": (
                None if selection_eval is None else float(selection_eval.get("objective_score_normalized", 0.0) or 0.0)
            ),
        }

    @staticmethod
    def _selection_score_without_regularizer(component: Mapping[str, Any]) -> float:
        return float(component["value_before"]) + float(component["u_bonus"])

    def _selection_pool_summary(
        self,
        parent: TreeNode,
        existing_children: Sequence[TreeNode],
        new_candidates: Sequence[ActionCandidate],
    ) -> Dict[str, Any]:
        total_candidates = len(existing_children) + len(new_candidates)
        existing_components = [
            self._candidate_score_components(parent, child, total_candidates=total_candidates)
            for child in existing_children
        ]
        new_components = [
            self._candidate_score_components(parent, candidate, total_candidates=total_candidates)
            for candidate in new_candidates
        ]
        best_existing = (
            max(existing_components, key=lambda component: float(component["total_selection_score"]))
            if existing_components
            else None
        )
        best_new = (
            max(new_components, key=lambda component: float(component["total_selection_score"]))
            if new_components
            else None
        )
        best_existing_without_regularizer = (
            max(existing_components, key=self._selection_score_without_regularizer)
            if existing_components
            else None
        )
        best_new_without_regularizer = (
            max(new_components, key=self._selection_score_without_regularizer)
            if new_components
            else None
        )
        best_without_regularizer = (
            max(existing_components + new_components, key=self._selection_score_without_regularizer)
            if existing_components or new_components
            else None
        )
        best_existing_total_score = (
            float(best_existing["total_selection_score"]) if best_existing is not None else None
        )
        best_new_total_score = float(best_new["total_selection_score"]) if best_new is not None else None
        best_existing_total_score_without_regularizer = (
            self._selection_score_without_regularizer(best_existing_without_regularizer)
            if best_existing_without_regularizer is not None
            else None
        )
        best_new_total_score_without_regularizer = (
            self._selection_score_without_regularizer(best_new_without_regularizer)
            if best_new_without_regularizer is not None
            else None
        )
        best_total_score_without_regularizer = (
            self._selection_score_without_regularizer(best_without_regularizer)
            if best_without_regularizer is not None
            else None
        )
        both_present = bool(existing_components and new_components)
        pool_new_fraction = (
            len(new_candidates) / float(total_candidates)
            if total_candidates > 0
            else None
        )
        best_new_minus_best_existing = (
            best_new_total_score - best_existing_total_score
            if best_existing_total_score is not None and best_new_total_score is not None
            else None
        )
        return {
            "pool_existing_count": len(existing_children),
            "pool_new_count": len(new_candidates),
            "pool_total_count": total_candidates,
            "pool_both_present": both_present,
            "pool_new_fraction": pool_new_fraction,
            "best_existing": best_existing,
            "best_new": best_new,
            "best_existing_without_regularizer": best_existing_without_regularizer,
            "best_new_without_regularizer": best_new_without_regularizer,
            "best_without_regularizer": best_without_regularizer,
            "best_existing_total_score": best_existing_total_score,
            "best_new_total_score": best_new_total_score,
            "best_existing_total_score_without_regularizer": (
                best_existing_total_score_without_regularizer
            ),
            "best_new_total_score_without_regularizer": best_new_total_score_without_regularizer,
            "best_total_score_without_regularizer": best_total_score_without_regularizer,
            "best_new_minus_best_existing": best_new_minus_best_existing,
        }

    def _phase_selection_bias_bucket(self, phase_idx: int) -> Dict[str, int]:
        bucket = self._selection_by_parent_phase.get(phase_idx)
        if bucket is None:
            bucket = {
                "both_present": 0,
                "selected_new": 0,
                "selected_existing": 0,
            }
            self._selection_by_parent_phase[phase_idx] = bucket
        return bucket

    def _record_measured_reward(self, reward: float) -> None:
        self._recent_measured_rewards.append(float(reward))
        window = max(1, self.value_normalization_window)
        if len(self._recent_measured_rewards) > window:
            self._recent_measured_rewards = self._recent_measured_rewards[-window:]


    def _renormalize_priors(self, parent: TreeNode) -> None:
        children = self._active_children(parent)
        if not children:
            return
        total = sum(max(0.0, child.prior) for child in children)
        if total <= 0.0:
            uniform = 1.0 / len(children)
            for child in children:
                child.prior = uniform
            return
        for child in children:
            child.prior = max(0.0, child.prior) / total

    def _create_child_from_candidate(self, parent: TreeNode, candidate: ActionCandidate) -> TreeNode:
        child = TreeNode(
            parent=parent,
            phase_idx=parent.phase_idx + 1,
            params=candidate.params,
            prior=float(candidate.prior if candidate.prior is not None else 1.0),
        )
        if candidate.remaining_params is not None:
            child.rollout_tail_params = {
                int(phase_idx): dict(params)
                for phase_idx, params in sorted(candidate.remaining_params.items())
            }
        if candidate.full_config is not None:
            child.rollout_full_config = {
                int(phase_idx): dict(params)
                for phase_idx, params in sorted(candidate.full_config.items())
            }
        if candidate.selection_eval is not None:
            child.selection_eval = dict(candidate.selection_eval)
        parent.add_child(child)
        self._renormalize_priors(parent)
        return child

    def _materialize_remaining_chain(
        self,
        start_node: TreeNode,
        objective_profile: "ObjectiveProfile",
        *,
        remaining_params: FullConfig | None = None,
        diversity_boost: bool = False,
    ) -> TreeNode:
        if start_node.phase_idx >= self.max_depth:
            return start_node

        cursor = start_node
        provided_remaining = {
            int(phase_idx): dict(params)
            for phase_idx, params in sorted((remaining_params or {}).items())
        }
        for phase_idx in range(start_node.phase_idx + 1, self.max_depth + 1):
            phase_params = provided_remaining.get(phase_idx)
            if phase_params is None:
                start = time.perf_counter()
                generated = self.generator_agent.generate_next_phase_candidates(
                    cursor,
                    objective_profile,
                    next_phase_idx=phase_idx,
                    k=1,
                    history=self._prompt_history,
                    fail_counts=self._prompt_fail_counts,
                    diversity_boost=diversity_boost,
                )
                self._record_timing("expansion", time.perf_counter() - start, iter_idx=cursor.phase_idx)
                phase_params = generated[0] if generated else self.generator_agent.fallback_phase_params(phase_idx)
            phase_candidate = self._make_action_candidate(phase_idx, phase_params)
            existing = next(
                (
                    child
                    for child in self._active_children(cursor)
                    if self._make_action_candidate(phase_idx, child.params).param_hash == phase_candidate.param_hash
                ),
                None,
            )
            if existing is not None:
                cursor = existing
                continue
            cursor = self._create_child_from_candidate(
                cursor,
                ActionCandidate(
                    phase_idx=phase_idx,
                    params=phase_params,
                    canonical_round_digits=self._canonical_round_digits,
                    prior=1.0,
                ),
            )
        cursor.rollout_full_config = self._phase_overrides_from_node(cursor)
        return cursor

    @weave.op(
        name="mcts.select_leaf",
        postprocess_inputs=drop_self,
        postprocess_output=summarize_tree_node,
    )
    def select_and_expand(
        self,
        objective_profile: "ObjectiveProfile",
        *,
        diversity_boost: bool = False,
        diversity_boost_max_parent_phase_idx: int | None = None,
    ) -> TreeNode:
        node = self.root
        start = time.perf_counter()
        self._iter_counter += 1
        self._last_generation_stats = {}
        self._last_selection_trace_summary = {}
        selection_step = 0
        selection_trace_summary: Dict[str, Any] = {
            "selection_steps": 0,
            "selection_existing_steps": 0,
            "selection_new_steps": 0,
            "selection_steps_with_selection_eval": 0,
            "selection_steps_both_present": 0,
            "selection_occupancy_flip_candidate_steps": 0,
            "selection_occupancy_flip_kind_steps": 0,
            "selection_selected_existing_with_occupancy_bonus_steps": 0,
            "selection_selected_occupancy_bonus_sum": 0.0,
            "selection_selected_existing_occupancy_bonus_sum": 0.0,
            "selection_root_selected_kind": None,
            "selection_root_selected_kind_without_occupancy_bonus": None,
            "selection_root_occupancy_bonus_flipped_selected_candidate": None,
            "selection_root_occupancy_bonus_flipped_selected_kind": None,
            "selection_terminal_selected_kind": None,
            "selection_terminal_selected_kind_without_occupancy_bonus": None,
            "selection_terminal_occupancy_bonus_flipped_selected_candidate": None,
            "selection_terminal_occupancy_bonus_flipped_selected_kind": None,
            "selection_terminal_value_source": None,
            "selection_terminal_occupancy_bonus": None,
            "selection_terminal_value_before": None,
            "selection_terminal_u_bonus": None,
            "selection_terminal_total_selection_score": None,
            "selection_terminal_total_score_without_occupancy_bonus": None,
            "selection_terminal_expected_delta_hv_score": None,
            "selection_terminal_pool_both_present": None,
        }

        while node.phase_idx < self.max_depth:
            existing_children, new_candidates = self._build_candidate_set(
                node,
                objective_profile,
                diversity_boost=bool(diversity_boost),
            )
            combined: list[TreeNode | ActionCandidate] = list(existing_children) + list(new_candidates)
            if not combined:
                break
            pool_summary = self._selection_pool_summary(node, existing_children, new_candidates)
            selected = self._select_child(node, combined)
            parent_visits = max(1, node.visits)
            selected_components = self._candidate_score_components(
                node,
                selected,
                total_candidates=len(combined),
            )
            child_visits_before = int(selected_components["child_visits_before"])
            q_success_before = float(selected_components["Q_success_before"])
            p_feasible_before = float(selected_components["p_feasible_before"])
            q_value_before = float(selected_components["value_before"])
            frontier_value_before = float(selected_components["frontier_value_before"])
            frontier_updates_before = int(selected_components["frontier_updates_before"])
            frontier_score_normalized = selected_components["frontier_score_normalized"]
            blend_beta = selected_components["blend_beta"]
            surrogate_score_before = selected_components["surrogate_score_before"]
            counterfactual_value_before = float(selected_components["counterfactual_value_before"])
            surrogate_weighted_contribution = selected_components["surrogate_weighted_contribution"]
            frontier_weighted_contribution = selected_components["frontier_weighted_contribution"]
            occupancy_bonus = float(selected_components["occupancy_bonus"])
            occupancy_regularizer_score = selected_components["occupancy_regularizer_score"]
            occupancy_probability = selected_components["occupancy_probability"]
            prior_weight = float(selected_components["prior_weight"])
            u_bonus = float(selected_components["u_bonus"])
            total_selection_score = float(selected_components["total_selection_score"])
            selected_kind = str(selected_components["selected_kind"])
            candidate_phase_idx = int(selected_components["phase_idx"])
            selection_value_source = str(selected_components["selection_value_source"])
            selected_expected_delta_hv_score = selected_components["expected_delta_hv_score"]
            selected_expected_delta_hv_raw = selected_components["expected_delta_hv_raw"]
            selected_candidate_key = str(selected_components["candidate_key"])
            selected_total_score_without_occupancy_bonus = q_value_before + u_bonus
            best_without_occupancy_bonus = pool_summary.get("best_without_regularizer")
            best_without_occupancy_bonus_kind = (
                None if best_without_occupancy_bonus is None else str(best_without_occupancy_bonus["selected_kind"])
            )
            best_without_occupancy_bonus_candidate_key = (
                None if best_without_occupancy_bonus is None else str(best_without_occupancy_bonus["candidate_key"])
            )
            best_total_score_without_occupancy_bonus = pool_summary.get("best_total_score_without_regularizer")
            occupancy_bonus_flipped_selected_candidate = (
                best_without_occupancy_bonus_candidate_key is not None
                and best_without_occupancy_bonus_candidate_key != selected_candidate_key
            )
            occupancy_bonus_flipped_selected_kind = (
                best_without_occupancy_bonus_kind is not None
                and best_without_occupancy_bonus_kind != selected_kind
            )
            occupancy_bonus_margin_over_counterfactual = (
                total_selection_score - float(best_total_score_without_occupancy_bonus)
                if best_total_score_without_occupancy_bonus is not None
                else None
            )
            selection_eval_active = selected_expected_delta_hv_score is not None

            self._selection_events += 1
            selection_step += 1
            at_root = node.parent is None
            if at_root:
                self._root_selection_events += 1
                if selected_kind == "new":
                    self._root_new_child_events += 1
            if selection_eval_active:
                self._selection_eval_events += 1
            self._selection_selected_occupancy_bonus_sum += occupancy_bonus
            if selected_kind == "existing" and occupancy_bonus > 0.0:
                self._selection_selected_existing_with_occupancy_bonus_events += 1
                self._selection_selected_existing_occupancy_bonus_sum += occupancy_bonus
            if occupancy_bonus_flipped_selected_candidate:
                self._selection_occupancy_flip_candidate_events += 1
                if at_root:
                    self._selection_occupancy_flip_candidate_root_events += 1
            if occupancy_bonus_flipped_selected_kind:
                self._selection_occupancy_flip_kind_events += 1
                if at_root:
                    self._selection_occupancy_flip_kind_root_events += 1
            selection_trace_summary["selection_steps"] += 1
            selection_trace_summary["selection_selected_occupancy_bonus_sum"] += occupancy_bonus
            if selection_eval_active:
                selection_trace_summary["selection_steps_with_selection_eval"] += 1
            if pool_summary["pool_both_present"]:
                selection_trace_summary["selection_steps_both_present"] += 1
            if selected_kind == "existing":
                selection_trace_summary["selection_existing_steps"] += 1
                if occupancy_bonus > 0.0:
                    selection_trace_summary["selection_selected_existing_with_occupancy_bonus_steps"] += 1
                    selection_trace_summary["selection_selected_existing_occupancy_bonus_sum"] += occupancy_bonus
            else:
                selection_trace_summary["selection_new_steps"] += 1
            if occupancy_bonus_flipped_selected_candidate:
                selection_trace_summary["selection_occupancy_flip_candidate_steps"] += 1
            if occupancy_bonus_flipped_selected_kind:
                selection_trace_summary["selection_occupancy_flip_kind_steps"] += 1
            if at_root:
                selection_trace_summary["selection_root_selected_kind"] = selected_kind
                selection_trace_summary["selection_root_selected_kind_without_occupancy_bonus"] = (
                    best_without_occupancy_bonus_kind
                )
                selection_trace_summary["selection_root_occupancy_bonus_flipped_selected_candidate"] = (
                    occupancy_bonus_flipped_selected_candidate
                )
                selection_trace_summary["selection_root_occupancy_bonus_flipped_selected_kind"] = (
                    occupancy_bonus_flipped_selected_kind
                )
            selection_trace_summary["selection_terminal_selected_kind"] = selected_kind
            selection_trace_summary["selection_terminal_selected_kind_without_occupancy_bonus"] = (
                best_without_occupancy_bonus_kind
            )
            selection_trace_summary["selection_terminal_occupancy_bonus_flipped_selected_candidate"] = (
                occupancy_bonus_flipped_selected_candidate
            )
            selection_trace_summary["selection_terminal_occupancy_bonus_flipped_selected_kind"] = (
                occupancy_bonus_flipped_selected_kind
            )
            selection_trace_summary["selection_terminal_value_source"] = selection_value_source
            selection_trace_summary["selection_terminal_occupancy_bonus"] = occupancy_bonus
            selection_trace_summary["selection_terminal_occupancy_regularizer_score"] = (
                occupancy_regularizer_score
            )
            selection_trace_summary["selection_terminal_occupancy_probability"] = occupancy_probability
            selection_trace_summary["selection_terminal_frontier_updates"] = frontier_updates_before
            selection_trace_summary["selection_terminal_frontier_score_normalized"] = frontier_score_normalized
            selection_trace_summary["selection_terminal_blend_beta"] = blend_beta
            selection_trace_summary["selection_terminal_surrogate_score_before"] = surrogate_score_before
            selection_trace_summary["selection_terminal_value_before"] = q_value_before
            selection_trace_summary["selection_terminal_u_bonus"] = u_bonus
            selection_trace_summary["selection_terminal_total_selection_score"] = total_selection_score
            selection_trace_summary["selection_terminal_total_score_without_occupancy_bonus"] = (
                selected_total_score_without_occupancy_bonus
            )
            selection_trace_summary["selection_terminal_expected_delta_hv_score"] = (
                selected_expected_delta_hv_score
            )
            selection_trace_summary["selection_terminal_pool_both_present"] = pool_summary["pool_both_present"]
            selected_minus_best_other_kind = None
            selected_kind_matches_best_kind = None
            best_existing = pool_summary.get("best_existing")
            best_new = pool_summary.get("best_new")
            if pool_summary["pool_both_present"]:
                self._selection_both_present_events += 1
                if at_root:
                    self._selection_both_present_root_events += 1
                self._selection_pool_new_fraction_sum += float(pool_summary["pool_new_fraction"] or 0.0)
                self._selection_best_new_minus_existing_sum += float(
                    pool_summary["best_new_minus_best_existing"] or 0.0
                )
                other_best = (
                    pool_summary["best_existing_total_score"]
                    if selected_kind == "new"
                    else pool_summary["best_new_total_score"]
                )
                selected_minus_best_other_kind = (
                    total_selection_score - float(other_best)
                    if other_best is not None
                    else None
                )
                if selected_minus_best_other_kind is not None:
                    self._selection_selected_minus_other_sum += selected_minus_best_other_kind
                phase_bucket = self._phase_selection_bias_bucket(node.phase_idx)
                phase_bucket["both_present"] += 1
                if selected_kind == "new":
                    self._selection_selected_new_when_both_present += 1
                    phase_bucket["selected_new"] += 1
                    if at_root:
                        self._selection_selected_new_when_both_present_root += 1
                    selected_kind_matches_best_kind = best_new is not None and math.isclose(
                        total_selection_score,
                        float(best_new["total_selection_score"]),
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                    if (
                        pool_summary["best_existing_total_score"] is not None
                        and float(pool_summary["best_existing_total_score"]) > total_selection_score + 1e-12
                    ):
                        self._selection_new_wins_despite_best_existing_higher += 1
                else:
                    self._selection_selected_existing_when_both_present += 1
                    phase_bucket["selected_existing"] += 1
                    selected_kind_matches_best_kind = best_existing is not None and math.isclose(
                        total_selection_score,
                        float(best_existing["total_selection_score"]),
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                    if (
                        pool_summary["best_new_total_score"] is not None
                        and float(pool_summary["best_new_total_score"]) > total_selection_score + 1e-12
                    ):
                        self._selection_existing_wins_despite_best_new_higher += 1
                if (
                    pool_summary["best_new_minus_best_existing"] is not None
                    and abs(float(pool_summary["best_new_minus_best_existing"])) <= 1e-6
                ):
                    self._selection_near_tie_events += 1
            if self.event_logger:
                self.event_logger.log_named(
                    "puct_selection_diagnostics",
                    {
                        "tree_iter": self._iter_counter,
                        "selection_step": selection_step,
                        "selected_kind": selected_kind,
                        "phase_idx": candidate_phase_idx,
                        "parent_phase_idx": node.phase_idx,
                        "parent_visits": parent_visits,
                        "child_visits_before": child_visits_before,
                        "Q_success_before": q_success_before,
                        "Q_archive_before": float(selected_components["Q_archive_before"]),
                        "p_feasible_before": p_feasible_before,
                        "value_before": q_value_before,
                        "counterfactual_value_before": counterfactual_value_before,
                        "surrogate_score_before": surrogate_score_before,
                        "frontier_value_before": frontier_value_before,
                        "frontier_updates_before": frontier_updates_before,
                        "frontier_score_normalized": frontier_score_normalized,
                        "blend_beta": blend_beta,
                        "surrogate_weighted_contribution": surrogate_weighted_contribution,
                        "frontier_weighted_contribution": frontier_weighted_contribution,
                        "occupancy_bonus": occupancy_bonus,
                        "occupancy_regularizer_score": occupancy_regularizer_score,
                        "occupancy_probability": occupancy_probability,
                        "occupancy_regularizer_weight": self.occupancy_regularizer_weight,
                        "occupancy_smoothing_tau": self.occupancy_smoothing_tau,
                        "lambda_feasible": self.lambda_feasible,
                        "prior_weight": prior_weight,
                        "effective_c_puct": self.c_puct,
                        "u_bonus": u_bonus,
                        "total_selection_score": total_selection_score,
                        "selection_value_source": selection_value_source,
                        "selected_expected_delta_hv_score": selected_expected_delta_hv_score,
                        "selected_expected_delta_hv_raw": selected_expected_delta_hv_raw,
                        "selection_at_root": at_root,
                        "selection_competition_at_root": at_root and pool_summary["pool_both_present"],
                        "pool_existing_count": pool_summary["pool_existing_count"],
                        "pool_new_count": pool_summary["pool_new_count"],
                        "pool_total_count": pool_summary["pool_total_count"],
                        "pool_both_present": pool_summary["pool_both_present"],
                        "pool_new_fraction": pool_summary["pool_new_fraction"],
                        "best_existing_total_score": pool_summary["best_existing_total_score"],
                        "best_new_total_score": pool_summary["best_new_total_score"],
                        "best_existing_total_score_without_occupancy_bonus": pool_summary[
                            "best_existing_total_score_without_regularizer"
                        ],
                        "best_new_total_score_without_occupancy_bonus": pool_summary[
                            "best_new_total_score_without_regularizer"
                        ],
                        "best_total_score_without_occupancy_bonus": best_total_score_without_occupancy_bonus,
                        "best_new_minus_best_existing": pool_summary["best_new_minus_best_existing"],
                        "best_existing_value_before": (
                            None if best_existing is None else best_existing["value_before"]
                        ),
                        "best_new_value_before": None if best_new is None else best_new["value_before"],
                        "best_existing_occupancy_bonus": (
                            None if best_existing is None else best_existing["occupancy_bonus"]
                        ),
                        "best_new_occupancy_bonus": None if best_new is None else best_new["occupancy_bonus"],
                        "best_existing_u_bonus": None if best_existing is None else best_existing["u_bonus"],
                        "best_new_u_bonus": None if best_new is None else best_new["u_bonus"],
                        "best_existing_prior_weight": (
                            None if best_existing is None else best_existing["prior_weight"]
                        ),
                        "best_new_prior_weight": (
                            None if best_new is None else best_new["prior_weight"]
                        ),
                        "best_existing_child_visits_before": (
                            None if best_existing is None else best_existing["child_visits_before"]
                        ),
                        "best_new_child_visits_before": (
                            None if best_new is None else best_new["child_visits_before"]
                        ),
                        "selected_total_score_without_occupancy_bonus": (
                            selected_total_score_without_occupancy_bonus
                        ),
                        "selected_kind_without_occupancy_bonus": best_without_occupancy_bonus_kind,
                        "occupancy_bonus_flipped_selected_candidate": (
                            occupancy_bonus_flipped_selected_candidate
                        ),
                        "occupancy_bonus_flipped_selected_kind": occupancy_bonus_flipped_selected_kind,
                        "occupancy_bonus_margin_over_counterfactual": occupancy_bonus_margin_over_counterfactual,
                        "selected_minus_best_other_kind": selected_minus_best_other_kind,
                        "selected_kind_matches_best_kind": selected_kind_matches_best_kind,
                    },
                )
            if isinstance(selected, TreeNode):
                node = selected
                continue
            node = self._materialize_remaining_chain(
                self._create_child_from_candidate(node, selected),
                objective_profile,
                remaining_params=selected.remaining_params,
                diversity_boost=bool(diversity_boost),
            )
            break

        self._last_selection_trace_summary = dict(selection_trace_summary)
        self._record_timing("selection", time.perf_counter() - start, iter_idx=node.phase_idx)
        return node

    def consume_generation_stats(self) -> Dict[str, Any]:
        stats = dict(self._last_generation_stats)
        self._last_generation_stats = {}
        return stats

    def consume_selection_trace_summary(self) -> Dict[str, Any]:
        summary = dict(self._last_selection_trace_summary)
        self._last_selection_trace_summary = {}
        return summary

    @weave.op(name="mcts.backpropagate", postprocess_inputs=drop_self)
    def backpropagate(
        self,
        leaf_node: TreeNode,
        score: float,
        success_score: Optional[float] = None,
        faulty_phase: Optional[int] = None,
        *,
        measured: bool = True,
        success: Optional[bool] = None,
        clean: Optional[bool] = None,
        normalized_point: Optional[Dict[str, float]] = None,
        delta_hv: Optional[float] = None,
    ) -> None:
        if not measured:
            return

        del success, normalized_point
        run_reward = self.failure_penalty if faulty_phase is not None else score
        self._record_measured_reward(run_reward)
        observed_delta_hv = max(0.0, float(delta_hv or 0.0))
        self._record_measured_delta_hv(observed_delta_hv)
        archive_reward = self._archive_reward_from_delta_hv(observed_delta_hv)
        self._record_measured_archive_reward(archive_reward)
        node: Optional[TreeNode] = leaf_node
        start = time.perf_counter()
        while node is not None:
            node.record_frontier_observation(observed_delta_hv, alpha=self.frontier_ewma_alpha)
            if observed_delta_hv > 0.0:
                node.record_hv_core_frontier_observation(observed_delta_hv, alpha=self.frontier_ewma_alpha)
            if faulty_phase is not None:
                node.record_failure(use_archive_value_for_q=self.use_archive_return_for_q)
                if node.phase_idx >= faulty_phase:
                    node.exhausted = True
            else:
                node.record_success(
                    float(success_score if success_score is not None else score),
                    clean=bool(clean),
                    archive_reward=archive_reward,
                    use_archive_value_for_q=self.use_archive_return_for_q,
                )
            node = node.parent
        self._record_timing("backprop", time.perf_counter() - start, iter_idx=leaf_node.phase_idx)

    def apply_virtual_loss(self, leaf_node: TreeNode, loss_value: float = 1.0) -> None:
        node: Optional[TreeNode] = leaf_node
        while node is not None:
            node.virtual_loss += loss_value
            node.visits += 1
            node = node.parent

    def remove_virtual_loss(self, leaf_node: TreeNode, loss_value: float = 1.0) -> None:
        node: Optional[TreeNode] = leaf_node
        while node is not None:
            node.virtual_loss -= loss_value
            node.visits -= 1
            node = node.parent


    def diagnostics_snapshot(self) -> Dict[str, Any]:
        root_active_children = len(self._active_children(self.root))
        root_new_child_selection_rate = (
            self._root_new_child_events / float(self._root_selection_events)
            if self._root_selection_events
            else None
        )
        pw_block_rate = (self._pw_blocked_events / float(self._pw_events)) if self._pw_events else None
        selection_selected_new_rate_when_both_present = (
            self._selection_selected_new_when_both_present / float(self._selection_both_present_events)
            if self._selection_both_present_events
            else None
        )
        selection_selected_new_rate_when_both_present_root = (
            self._selection_selected_new_when_both_present_root / float(self._selection_both_present_root_events)
            if self._selection_both_present_root_events
            else None
        )
        selection_avg_pool_new_fraction_when_both_present = (
            self._selection_pool_new_fraction_sum / float(self._selection_both_present_events)
            if self._selection_both_present_events
            else None
        )
        selection_avg_best_new_minus_best_existing = (
            self._selection_best_new_minus_existing_sum / float(self._selection_both_present_events)
            if self._selection_both_present_events
            else None
        )
        selection_avg_selected_minus_best_other_kind = (
            self._selection_selected_minus_other_sum / float(self._selection_both_present_events)
            if self._selection_both_present_events
            else None
        )
        selection_eval_rate = (
            self._selection_eval_events / float(self._selection_events)
            if self._selection_events
            else None
        )
        selection_selected_existing_with_occupancy_bonus_rate = (
            self._selection_selected_existing_with_occupancy_bonus_events / float(self._selection_events)
            if self._selection_events
            else None
        )
        selection_occupancy_flip_candidate_rate = (
            self._selection_occupancy_flip_candidate_events / float(self._selection_events)
            if self._selection_events
            else None
        )
        selection_occupancy_flip_kind_rate = (
            self._selection_occupancy_flip_kind_events / float(self._selection_events)
            if self._selection_events
            else None
        )
        selection_occupancy_flip_kind_root_rate = (
            self._selection_occupancy_flip_kind_root_events / float(self._root_selection_events)
            if self._root_selection_events
            else None
        )
        selection_avg_selected_occupancy_bonus = (
            self._selection_selected_occupancy_bonus_sum / float(self._selection_events)
            if self._selection_events
            else None
        )
        selection_avg_selected_existing_occupancy_bonus = (
            self._selection_selected_existing_occupancy_bonus_sum
            / float(self._selection_selected_existing_with_occupancy_bonus_events)
            if self._selection_selected_existing_with_occupancy_bonus_events
            else None
        )
        return {
            "selection_events": self._selection_events,
            "root_selection_events": self._root_selection_events,
            "root_new_child_selection_events": self._root_new_child_events,
            "root_new_child_selection_rate": root_new_child_selection_rate,
            "root_active_children": root_active_children,
            "pw_events": self._pw_events,
            "pw_blocked_events": self._pw_blocked_events,
            "pw_block_rate": pw_block_rate,
            "selection_both_present_events": self._selection_both_present_events,
            "selection_both_present_root_events": self._selection_both_present_root_events,
            "selection_selected_new_when_both_present": self._selection_selected_new_when_both_present,
            "selection_selected_existing_when_both_present": self._selection_selected_existing_when_both_present,
            "selection_selected_new_rate_when_both_present": selection_selected_new_rate_when_both_present,
            "selection_selected_new_rate_when_both_present_root": (
                selection_selected_new_rate_when_both_present_root
            ),
            "selection_avg_pool_new_fraction_when_both_present": (
                selection_avg_pool_new_fraction_when_both_present
            ),
            "selection_avg_best_new_minus_best_existing": selection_avg_best_new_minus_best_existing,
            "selection_avg_selected_minus_best_other_kind": (
                selection_avg_selected_minus_best_other_kind
            ),
            "selection_eval_events": self._selection_eval_events,
            "selection_eval_rate": selection_eval_rate,
            "selection_selected_existing_with_occupancy_bonus_events": (
                self._selection_selected_existing_with_occupancy_bonus_events
            ),
            "selection_selected_existing_with_occupancy_bonus_rate": (
                selection_selected_existing_with_occupancy_bonus_rate
            ),
            "selection_occupancy_flip_candidate_events": (
                self._selection_occupancy_flip_candidate_events
            ),
            "selection_occupancy_flip_candidate_root_events": (
                self._selection_occupancy_flip_candidate_root_events
            ),
            "selection_occupancy_flip_candidate_rate": (
                selection_occupancy_flip_candidate_rate
            ),
            "selection_occupancy_flip_kind_events": self._selection_occupancy_flip_kind_events,
            "selection_occupancy_flip_kind_root_events": (
                self._selection_occupancy_flip_kind_root_events
            ),
            "selection_occupancy_flip_kind_rate": selection_occupancy_flip_kind_rate,
            "selection_occupancy_flip_kind_root_rate": (
                selection_occupancy_flip_kind_root_rate
            ),
            "selection_avg_selected_occupancy_bonus": selection_avg_selected_occupancy_bonus,
            "selection_avg_selected_existing_occupancy_bonus": (
                selection_avg_selected_existing_occupancy_bonus
            ),
            "selection_existing_wins_despite_best_new_higher_count": (
                self._selection_existing_wins_despite_best_new_higher
            ),
            "selection_new_wins_despite_best_existing_higher_count": (
                self._selection_new_wins_despite_best_existing_higher
            ),
            "selection_near_tie_events": self._selection_near_tie_events,
            "selection_kind_by_parent_phase": {
                str(phase_idx): dict(stats)
                for phase_idx, stats in sorted(self._selection_by_parent_phase.items())
            },
        }

    def serialize_tree(self) -> Dict[str, Any]:
        def _serialize(node: TreeNode) -> Dict[str, Any]:
            return {
                "phase_idx": node.phase_idx,
                "params": node.params,
                "visits": node.visits,
                "value": node.value_avg,
                "prior": node.prior,
                "virtual_loss": node.virtual_loss,
                "n_real": node.n_real,
                "Q_real": node.Q_real,
                "n_trials": node.n_trials,
                "n_success": node.n_success,
                "n_clean": node.n_clean,
                "Q_success": node.Q_success,
                "Q_archive": node.Q_archive,
                "p_feasible": node.p_feasible,
                "frontier_value": node.frontier_value,
                "frontier_updates": node.frontier_updates,
                "frontier_last_delta_hv": node.frontier_last_delta_hv,
                "exhausted": node.exhausted,
                "children": [_serialize(child) for child in node.children],
            }

        return _serialize(self.root)

    def export_tree(self, filepath: str = "mcts_tree.json") -> None:
        try:
            with open(filepath, "w") as handle:
                json.dump(self.serialize_tree(), handle, indent=2)
            logger.info("MCTS tree exported to %s", filepath)
        except Exception as exc:
            logger.error("Failed to export MCTS tree: %s", exc)
