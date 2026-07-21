from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from utils.config import clone_phase_params


SUPPORTED_ALGORITHMS = ("hyperopt", "ax", "optuna", "pbt", "random")


@dataclass
class ProposedCandidate:
    params_by_phase: Dict[int, Dict[str, Any]]
    source: str
    rationale: str


class AutoTunerSearchPolicy:
    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        flow_phases: Mapping[int, str],
        baseline_params: Dict[int, Dict[str, Any]],
        algorithm: str,
        seed: int,
    ) -> None:
        self.config = dict(config)
        self.flow_phases = dict(flow_phases)
        self.baseline_params = clone_phase_params(baseline_params)
        self.algorithm = algorithm
        self.rng = random.Random(seed)
        self.search_space = self._build_search_space()

    def _build_search_space(self) -> Dict[int, Dict[str, Dict[str, Any]]]:
        configured = self.config.get("parameters", {}) or {}
        by_phase: Dict[int, Dict[str, Dict[str, Any]]] = {}
        for phase_idx, phase_name in self.flow_phases.items():
            phase_space = configured.get(phase_name, {}) or {}
            by_phase[phase_idx] = {str(name): dict(spec) for name, spec in phase_space.items()}
        return by_phase

    def propose_candidates(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        builders = {
            "random": self._random_candidates,
            "hyperopt": self._hyperopt_like_candidates,
            "optuna": self._optuna_like_candidates,
            "ax": self._ax_like_candidates,
            "pbt": self._pbt_like_candidates,
        }
        candidates = builders[self.algorithm](iter_idx=iter_idx, batch_size=batch_size, history=history)
        return self._dedupe_candidates(candidates)[:batch_size]

    def _ranked_history(self, history: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        return sorted(
            history,
            key=lambda item: (
                0 if item.get("status") == "success" else 1,
                0 if item.get("clean_feasible") else 1,
                -float(item.get("score", -1e9)),
            ),
        )

    def _extract_anchor_params(self, record: Mapping[str, Any]) -> Dict[int, Dict[str, Any]]:
        params = record.get("params_by_phase")
        if isinstance(params, dict):
            return {int(idx): dict(values) for idx, values in params.items()}
        return self.baseline_params

    def _top_anchors(self, history: Sequence[Mapping[str, Any]], limit: int = 4) -> List[Dict[int, Dict[str, Any]]]:
        anchors = []
        for record in self._ranked_history(history):
            if record.get("status") != "success":
                continue
            anchors.append(self._extract_anchor_params(record))
            if len(anchors) >= limit:
                break
        return anchors or [self.baseline_params]

    def _random_candidates(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        candidates: List[ProposedCandidate] = []
        for _ in range(batch_size * 3):
            full_params = clone_phase_params(self.baseline_params)
            for phase_idx, name, spec in self._sample_knob_subset(min_changes=2, max_changes=5):
                full_params.setdefault(phase_idx, {})
                full_params[phase_idx][name] = self._sample_value(spec)
            candidates.append(
                ProposedCandidate(
                    params_by_phase=full_params,
                    source="random",
                    rationale=f"random_uniform_iter_{iter_idx}",
                )
            )
        return candidates

    def _hyperopt_like_candidates(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        anchors = self._top_anchors(history)
        candidates: List[ProposedCandidate] = []
        for _ in range(batch_size * 3):
            anchor = clone_phase_params(self.rng.choice(anchors))
            for phase_idx, name, spec in self._sample_knob_subset(min_changes=1, max_changes=3):
                current = anchor.get(phase_idx, {}).get(name, self.baseline_params.get(phase_idx, {}).get(name))
                anchor.setdefault(phase_idx, {})
                anchor[phase_idx][name] = self._mutate_nearby(current=current, spec=spec, scale=0.18)
            candidates.append(
                ProposedCandidate(
                    params_by_phase=anchor,
                    source="hyperopt_like",
                    rationale=f"best_region_mutation_iter_{iter_idx}",
                )
            )
        return candidates

    def _optuna_like_candidates(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        anchors = self._top_anchors(history)
        candidates: List[ProposedCandidate] = []
        for _ in range(batch_size * 3):
            anchor = clone_phase_params(self.rng.choice(anchors))
            changes = self._sample_knob_subset(min_changes=1, max_changes=4)
            for phase_idx, name, spec in changes:
                current = anchor.get(phase_idx, {}).get(name, self.baseline_params.get(phase_idx, {}).get(name))
                anchor.setdefault(phase_idx, {})
                anchor[phase_idx][name] = self._mutate_nearby(current=current, spec=spec, scale=0.12)
            candidates.append(
                ProposedCandidate(
                    params_by_phase=anchor,
                    source="optuna_like",
                    rationale=f"guided_local_trial_iter_{iter_idx}",
                )
            )
        return candidates

    def _ax_like_candidates(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        anchors = self._top_anchors(history, limit=2)
        candidates: List[ProposedCandidate] = []
        for idx in range(batch_size * 3):
            if idx % 2 == 0 or not history:
                full_params = clone_phase_params(self.baseline_params)
                for phase_idx, name, spec in self._sample_knob_subset(min_changes=2, max_changes=4):
                    full_params.setdefault(phase_idx, {})
                    full_params[phase_idx][name] = self._latin_hypercube_like_value(spec)
                rationale = f"ax_like_explore_iter_{iter_idx}"
            else:
                full_params = clone_phase_params(self.rng.choice(anchors))
                for phase_idx, name, spec in self._sample_knob_subset(min_changes=1, max_changes=2):
                    current = full_params.get(phase_idx, {}).get(name, self.baseline_params.get(phase_idx, {}).get(name))
                    full_params.setdefault(phase_idx, {})
                    full_params[phase_idx][name] = self._mutate_nearby(current=current, spec=spec, scale=0.1)
                rationale = f"ax_like_exploit_iter_{iter_idx}"
            candidates.append(
                ProposedCandidate(
                    params_by_phase=full_params,
                    source="ax_like",
                    rationale=rationale,
                )
            )
        return candidates

    def _pbt_like_candidates(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        anchors = self._top_anchors(history, limit=max(2, batch_size))
        candidates: List[ProposedCandidate] = []
        for _ in range(batch_size * 3):
            parent = clone_phase_params(self.rng.choice(anchors))
            for phase_idx, name, spec in self._sample_knob_subset(min_changes=1, max_changes=3):
                current = parent.get(phase_idx, {}).get(name, self.baseline_params.get(phase_idx, {}).get(name))
                parent.setdefault(phase_idx, {})
                parent[phase_idx][name] = self._perturb_population_value(current=current, spec=spec)
            candidates.append(
                ProposedCandidate(
                    params_by_phase=parent,
                    source="pbt_like",
                    rationale=f"population_exploit_explore_iter_{iter_idx}",
                )
            )
        return candidates

    def _sample_knob_subset(self, *, min_changes: int, max_changes: int) -> List[Tuple[int, str, Dict[str, Any]]]:
        available: List[Tuple[int, str, Dict[str, Any]]] = []
        for phase_idx, phase_space in self.search_space.items():
            for name, spec in phase_space.items():
                available.append((phase_idx, name, spec))
        if not available:
            return []
        count = min(len(available), self.rng.randint(min_changes, max_changes))
        return self.rng.sample(available, count)

    def _sample_value(self, spec: Mapping[str, Any]) -> Any:
        kind = str(spec.get("type", "float"))
        if "values" in spec:
            values = list(spec.get("values") or [])
            if values:
                return self.rng.choice(values)
        if kind == "binary":
            return int(self.rng.choice([0, 1]))
        if kind == "int":
            return self.rng.randint(int(spec.get("min", 0)), int(spec.get("max", 0)))
        return round(self.rng.uniform(float(spec.get("min", 0.0)), float(spec.get("max", 0.0))), 4)

    def _latin_hypercube_like_value(self, spec: Mapping[str, Any]) -> Any:
        kind = str(spec.get("type", "float"))
        if kind in {"binary", "int"}:
            return self._sample_value(spec)
        low = float(spec.get("min", 0.0))
        high = float(spec.get("max", 0.0))
        bins = 8
        bin_idx = self.rng.randrange(bins)
        left = low + (high - low) * (bin_idx / bins)
        right = low + (high - low) * ((bin_idx + 1) / bins)
        return round(self.rng.uniform(left, right), 4)

    def _mutate_nearby(self, *, current: Any, spec: Mapping[str, Any], scale: float) -> Any:
        kind = str(spec.get("type", "float"))
        if current is None:
            return self._sample_value(spec)
        if kind == "binary":
            return int(self.rng.choice([0, 1]))
        if kind == "int":
            low = int(spec.get("min", 0))
            high = int(spec.get("max", low))
            radius = max(1, int((high - low) * scale))
            return max(low, min(high, int(current) + self.rng.randint(-radius, radius)))
        low = float(spec.get("min", 0.0))
        high = float(spec.get("max", low))
        span = max(1e-9, high - low)
        return round(max(low, min(high, float(current) + self.rng.uniform(-span * scale, span * scale))), 4)

    def _perturb_population_value(self, *, current: Any, spec: Mapping[str, Any]) -> Any:
        kind = str(spec.get("type", "float"))
        if kind == "binary":
            return int(1 - int(current))
        if kind == "int":
            low = int(spec.get("min", 0))
            high = int(spec.get("max", low))
            factor = self.rng.choice([0.8, 1.2])
            return max(low, min(high, int(round(int(current) * factor))))
        low = float(spec.get("min", 0.0))
        high = float(spec.get("max", low))
        factor = self.rng.choice([0.85, 1.15])
        return round(max(low, min(high, float(current) * factor)), 4)

    def _dedupe_candidates(self, candidates: Iterable[ProposedCandidate]) -> List[ProposedCandidate]:
        seen: set[str] = set()
        deduped: List[ProposedCandidate] = []
        for candidate in candidates:
            digest = hashlib.sha256(
                json.dumps(candidate.params_by_phase, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            deduped.append(candidate)
        return deduped
