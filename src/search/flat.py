from __future__ import annotations

import time
from typing import Any, Mapping, TYPE_CHECKING

from search.mcts import MCTS
from search.tree import ActionCandidate, TreeNode
from utils.config import resolve_ablation_surrogate_candidate_selection

if TYPE_CHECKING:
    from search.objectives import ObjectiveProfile


class FlatLLMSearch(MCTS):
    """Flat LLM-guided search ablation (``ablation.search_mode: "flat"``).

    Removes the phase-structured tree search: every proposal asks the
    generator for fresh full-flow configurations from the root, completes
    each rollout, scores it with the selection evaluator, and materializes
    only the argmax as a root-to-leaf chain. There is no tree descent, no
    PUCT bonus, and no reuse of tree statistics for
    selection; the inherited ``backpropagate`` still records node statistics
    so serialization and diagnostics stay comparable with the full method.
    """

    search_mode = "flat"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # When False, the surrogate is still trained/queried but is NOT used to
        # rank the LLM candidate set; the LLM's proposed order is executed
        # directly (retrieval-only baseline). Controls only candidate ranking.
        self.surrogate_candidate_selection = resolve_ablation_surrogate_candidate_selection(self.config)

    def _flat_candidate_score(self, candidate: ActionCandidate) -> float:
        if not self.surrogate_candidate_selection:
            # Uniform score -> argmax falls back to LLM proposal order (the
            # order tie-break in select_and_expand keeps the earliest candidate).
            return 0.0
        selection_eval = candidate.selection_eval
        if not selection_eval:
            return 0.0
        if not self.archive_aware_selection_enabled:
            return float(selection_eval.get("objective_score_normalized", 0.0) or 0.0)
        acquisition_score = selection_eval.get("acquisition_score")
        if acquisition_score is not None:
            return float(acquisition_score)
        return float(
            selection_eval.get(
                "selection_score",
                selection_eval.get("expected_delta_hv_score", 0.0),
            )
            or 0.0
        )

    def _flat_value_source(self, candidate: ActionCandidate) -> str:
        if not self.surrogate_candidate_selection:
            return "flat_llm_order"
        if not candidate.selection_eval:
            return "flat_llm_order"
        if not self.archive_aware_selection_enabled:
            return "flat_objective_score"
        if candidate.selection_eval.get("acquisition_score") is not None:
            return "flat_acquisition_score"
        return "flat_selection_score"

    def select_and_expand(
        self,
        objective_profile: "ObjectiveProfile",
        *,
        diversity_boost: bool = False,
        diversity_boost_max_parent_phase_idx: int | None = None,
    ) -> TreeNode:
        del diversity_boost_max_parent_phase_idx
        start = time.perf_counter()
        self._iter_counter += 1
        first_phase = self.root.phase_idx + 1
        new_budget = max(1, self.selection_new_candidates)

        generation_start = time.perf_counter()
        generated_records = self._generate_new_candidate_records(
            self.root,
            objective_profile,
            next_phase=first_phase,
            new_budget=new_budget,
            diversity_boost=diversity_boost,
        )
        self._record_timing(
            "expansion",
            time.perf_counter() - generation_start,
            iter_idx=self.root.phase_idx,
        )
        generator_stats = self.generator_agent.get_last_generation_stats()

        candidates: list[ActionCandidate] = []
        for record in generated_records:
            params = record.get("params")
            if not isinstance(params, Mapping):
                continue
            candidate = self._make_action_candidate(first_phase, dict(params))
            remaining_params = record.get("remaining_parameters")
            if isinstance(remaining_params, Mapping) and remaining_params:
                candidate.remaining_params = {
                    int(phase_idx): dict(phase_params)
                    for phase_idx, phase_params in sorted(remaining_params.items())
                    if isinstance(phase_params, Mapping)
                }
                candidate.full_config = {
                    first_phase: dict(candidate.params),
                    **candidate.remaining_params,
                }
            candidate.created_at_iter = self._iter_counter
            candidates.append(candidate)

        if not candidates:
            fallback = self._make_action_candidate(
                first_phase,
                self.generator_agent.fallback_phase_params(first_phase),
            )
            fallback.created_at_iter = self._iter_counter
            candidates.append(fallback)

        # Complete every rollout to a full configuration and score it. The
        # candidate pool is small (selection_new_candidates), and records from
        # suffix-capable generators already carry the remaining phases, so
        # completion rarely needs extra LLM calls.
        seen_rollout_keys: set[str] = set()
        duplicate_within_batch_count = 0
        scored: list[tuple[float, int, ActionCandidate]] = []
        for order_idx, candidate in enumerate(candidates):
            self._prepare_new_candidate_rollout(
                self.root,
                candidate,
                objective_profile,
                diversity_boost=diversity_boost,
            )
            rollout_config = candidate.full_config or {first_phase: dict(candidate.params)}
            rollout_key = self._canonical_rollout_key(rollout_config)
            if rollout_key in seen_rollout_keys:
                duplicate_within_batch_count += 1
                continue
            seen_rollout_keys.add(rollout_key)
            scored.append((self._flat_candidate_score(candidate), order_idx, candidate))

        best_score, best_order_idx, best_candidate = max(
            scored,
            key=lambda item: (item[0], -item[1]),
        )
        selection_eval_active = best_candidate.selection_eval is not None
        evaluated_count = sum(1 for _, _, candidate in scored if candidate.selection_eval is not None)

        self._last_generation_stats = {
            **generator_stats,
            "requested_k": new_budget,
            "returned_candidate_count": len(generated_records),
            "selected_count": len(scored),
            "unique_count": len(scored),
            "duplicate_within_batch_count": duplicate_within_batch_count,
            "duplicate_against_existing_count": 0,
            "candidate_generation_budget": new_budget,
            "existing_children_count": 0,
            "search_mode": self.search_mode,
        }

        self._selection_events += 1
        self._root_selection_events += 1
        self._root_new_child_events += 1
        if selection_eval_active:
            self._selection_eval_events += 1

        if self.event_logger:
            self.event_logger.log_named(
                "flat_selection_diagnostics",
                {
                    "tree_iter": self._iter_counter,
                    "candidate_pool_count": len(scored),
                    "duplicate_within_batch_count": duplicate_within_batch_count,
                    "selection_eval_active": selection_eval_active,
                    "evaluated_candidate_count": evaluated_count,
                    "selected_order_idx": best_order_idx,
                    "selected_score": best_score,
                    "selection_value_source": self._flat_value_source(best_candidate),
                    "candidate_scores": [round(score, 6) for score, _, _ in scored],
                },
            )

        first_child = next(
            (
                child
                for child in self._active_children(self.root)
                if self._make_action_candidate(first_phase, child.params).param_hash
                == best_candidate.param_hash
            ),
            None,
        )
        if first_child is None:
            first_child = self._create_child_from_candidate(self.root, best_candidate)
        leaf = self._materialize_remaining_chain(
            first_child,
            objective_profile,
            remaining_params=best_candidate.remaining_params,
            diversity_boost=diversity_boost,
        )
        if best_candidate.selection_eval is not None:
            leaf.selection_eval = dict(best_candidate.selection_eval)

        self._last_selection_trace_summary = {
            "selection_steps": 1,
            "selection_existing_steps": 0,
            "selection_new_steps": 1,
            "selection_steps_with_selection_eval": 1 if selection_eval_active else 0,
            "selection_steps_both_present": 0,
            "selection_occupancy_flip_candidate_steps": 0,
            "selection_occupancy_flip_kind_steps": 0,
            "selection_selected_existing_with_occupancy_bonus_steps": 0,
            "selection_selected_occupancy_bonus_sum": 0.0,
            "selection_selected_existing_occupancy_bonus_sum": 0.0,
            "selection_root_selected_kind": "new",
            "selection_terminal_selected_kind": "new",
            "selection_terminal_value_source": self._flat_value_source(best_candidate),
            "selection_terminal_total_selection_score": best_score,
            "selection_terminal_expected_delta_hv_score": (
                None
                if best_candidate.selection_eval is None
                else float(best_candidate.selection_eval.get("expected_delta_hv_score", 0.0) or 0.0)
            ),
            "selection_terminal_pool_both_present": False,
            "search_mode": self.search_mode,
            "flat_candidate_pool_count": len(scored),
            "flat_duplicate_within_batch_count": duplicate_within_batch_count,
        }
        self._record_timing("selection", time.perf_counter() - start, iter_idx=leaf.phase_idx)
        return leaf
