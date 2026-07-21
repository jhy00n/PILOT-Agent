"""no_tree_search ablation: the phase-prefix tree without the MCTS search policy.

Sits between ``flat_llm`` (no tree at all) and ``ours`` (full PUCT tree) in the
tree-axis ablation ladder. It keeps the phase-prefix tree, rollouts, proposal,
and surrogate exactly as PILOT-Agent uses them, but replaces the
archive-aware PUCT traversal with a policy that carries no accumulated search
evidence:

    flat_llm  --(add tree structure)-->  no_tree_search  --(add MCTS policy)-->  ours

So ``flat_llm -> no_tree_search`` isolates the value of the phase-prefix
*structure*, and ``no_tree_search -> ours`` isolates the value of the MCTS
*search policy* (PUCT exploration, Q-values, archive-aware value, frontier
memory). Only the child-selection seam (``_select_child``) is overridden; the
rest of the descent/expansion loop in :class:`MCTS` is reused unchanged.
"""

from __future__ import annotations

import random
from typing import Sequence

from search.mcts import MCTS
from search.tree import ActionCandidate, TreeNode
from utils.config import resolve_ablation_tree_policy_mode


class NoSearchMCTS(MCTS):
    """Descend the phase-prefix tree greedily by proposal order (``greedy``) or
    uniformly at random (``random``), with no PUCT / Q-value / archive /
    frontier-memory influence on selection."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # "greedy" (default here) or "random"; "puct" would defeat the ablation
        # but degrades gracefully to the base policy if mistakenly configured.
        self.tree_policy_mode = resolve_ablation_tree_policy_mode(self.config)
        seed = getattr(self.event_logger, "seed", None)
        self._tree_policy_rng = random.Random(int(seed) if seed is not None else 0)

    @staticmethod
    def _selection_prior(candidate: "TreeNode | ActionCandidate") -> float:
        """Selection weight of a candidate (its uniform tree prior); ties
        resolve to proposal order. Missing priors sort last."""
        return float(getattr(candidate, "prior", None) or 0.0)

    def _select_child(
        self,
        node: TreeNode,
        combined: "Sequence[TreeNode | ActionCandidate]",
    ) -> "TreeNode | ActionCandidate":
        # Trace scores (via _candidate_score / pool summary) are still computed by
        # the base loop for logging; they simply do not steer selection here.
        if self.tree_policy_mode == "random":
            return combined[self._tree_policy_rng.randrange(len(combined))]
        if self.tree_policy_mode == "greedy":
            return max(combined, key=self._selection_prior)
        return super()._select_child(node, combined)
