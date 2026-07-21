from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from pathlib import Path

import yaml

from llm.client import BaseAgent
from llm import EDA_EXPERT_PROMPT, PromptContext, build_prompt_context, get_parameter_heuristic_hint
from search.objectives import ObjectiveProfile
from search.tree import FullConfig, PhaseParams, TreeNode, canonical_phase_params_key
from utils.config import (
    resolve_ablation_generator_mode,
    resolve_ablation_proposal_context_enabled,
    resolve_ablation_proposal_context_mode,
    resolve_ablation_retrieval_enabled,
)
from utils.events import ExperimentEventLogger
from utils.tracing import (
    drop_self,
    hash_payload,
    summarize_candidates,
    truncate,
    weave,
)

logger = logging.getLogger(__name__)

_VARIABLES_YAML_PATH = (
    Path(__file__).resolve().parents[2] / "OpenROAD-flow-scripts" / "flow" / "scripts" / "variables.yaml"
)
_VARIABLE_DESCRIPTION_ALIASES = {
    # ORFS documents synthesis clock period via ABC_CLOCK_PERIOD_IN_PS.
    "CLOCK_PERIOD": "ABC_CLOCK_PERIOD_IN_PS",
}
_VARIABLE_DESCRIPTION_OVERRIDES = {
    "CLOCK_PERIOD": (
        "Target clock period for the run. Lower values tighten timing and higher values relax timing."
    ),
}
_ORFS_VARIABLE_DESCRIPTIONS: Dict[str, str] | None = None


def _load_orfs_variable_descriptions() -> Dict[str, str]:
    global _ORFS_VARIABLE_DESCRIPTIONS
    if _ORFS_VARIABLE_DESCRIPTIONS is not None:
        return _ORFS_VARIABLE_DESCRIPTIONS

    descriptions: Dict[str, str] = {}
    if _VARIABLES_YAML_PATH.exists():
        try:
            data = yaml.safe_load(_VARIABLES_YAML_PATH.read_text()) or {}
        except Exception:
            data = {}
        if isinstance(data, Mapping):
            for key, value in data.items():
                if isinstance(key, str) and isinstance(value, Mapping):
                    description = value.get("description")
                    if isinstance(description, str) and description.strip():
                        descriptions[key] = description.strip()

    for key, alias in _VARIABLE_DESCRIPTION_ALIASES.items():
        if key not in descriptions and alias in descriptions:
            descriptions[key] = descriptions[alias]
    for key, description in _VARIABLE_DESCRIPTION_OVERRIDES.items():
        descriptions[key] = description

    _ORFS_VARIABLE_DESCRIPTIONS = descriptions
    return descriptions


def _summarize_variable_description(description: str, *, max_sentences: int = 2, max_chars: int = 220) -> str:
    compact = " ".join(str(description).split())
    if not compact:
        return ""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", compact) if part.strip()]
    if not sentences:
        return ""
    summary = " ".join(sentences[:max_sentences]).strip()
    if len(summary) <= max_chars:
        return summary
    clipped = summary[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{clipped}..." if clipped else summary[: max_chars - 3] + "..."


def _prompt_preview(prompt: str) -> Dict[str, Any]:
    return {"preview": truncate(prompt, 400), "hash": hash_payload(prompt)}


class GeneratorAgent(BaseAgent):
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        model: str = "deepseek-chat",
        temperature: float = 0.7,
        event_logger: ExperimentEventLogger | None = None,
    ) -> None:
        llm_cfg = (config or {}).get("llm", {}) or {}
        super().__init__(model, temperature, event_logger, llm_config=llm_cfg)
        self.config: dict[str, Any] = config or {}
        llm_cfg = self.config.get("llm", {}) or {}
        self.retry_attempts = max(1, int(llm_cfg.get("retry_attempts", 3)))
        timeout_raw = llm_cfg.get("timeout_seconds", 120)
        self.request_timeout_s = float(timeout_raw) if timeout_raw else None
        gen_cfg = self.config.get("generator", {})
        self._generation_mode: str = resolve_ablation_generator_mode(self.config)
        # Flat / CROP-style baselines: full-configuration context granularity and
        # optional nearest-neighbour (local) within-run retrieval.
        self._proposal_context_mode: str = resolve_ablation_proposal_context_mode(self.config)
        self._proposal_context_enabled: bool = resolve_ablation_proposal_context_enabled(self.config)
        self._retrieval_enabled: bool = resolve_ablation_retrieval_enabled(self.config)
        self._max_regen_attempts: int = int(gen_cfg.get("max_regen_attempts", 2))
        self._max_prompt_exclusions: int = int(gen_cfg.get("max_prompt_exclusions", 10))
        self._fallback_jitter_pct: float = float(gen_cfg.get("fallback_jitter_pct", 0.05))
        self._raw_candidate_multiplier: int = int(gen_cfg.get("raw_candidate_multiplier", 3))
        self._safe_candidate_fraction: float = float(gen_cfg.get("safe_candidate_fraction", 0.5))
        history_summary_mode = str(gen_cfg.get("history_parameter_summary_mode", "positive_only")).lower().strip()
        if history_summary_mode not in {"positive_only", "neutral", "none"}:
            logger.warning(
                "Unsupported generator.history_parameter_summary_mode=%s; falling back to positive_only",
                history_summary_mode,
            )
            history_summary_mode = "positive_only"
        self._history_parameter_summary_mode: str = history_summary_mode
        self._deterministic_fallback_steps: Tuple[float, ...] = tuple(
            float(step) for step in gen_cfg.get("deterministic_fallback_steps", [0.15, 0.30, 0.45])
        )
        self._similarity_round_digits: int = int(gen_cfg.get("similarity_round_digits", 3))
        self._min_param_delta: float = float(gen_cfg.get("min_param_delta", 0.02))
        self._min_param_changes: int = int(gen_cfg.get("min_param_changes", 2))
        self._similarity_filter_enabled: bool = bool(gen_cfg.get("similarity_filter_enabled", False))
        self._last_stats: dict[str, Any] = {}

    @property
    def canonical_round_digits(self) -> int:
        return self._similarity_round_digits

    def _get_phase_name(self, phase_idx: int) -> str:
        phase_map: dict[int, str] = {1: "synth", 2: "floorplan", 3: "place", 4: "cts", 5: "route"}
        return phase_map.get(phase_idx, f"phase_{phase_idx}")

    def _param_rules(self, phase_idx: int) -> dict[str, dict[str, Any]]:
        params_config: dict[str, Any] = self.config.get("parameters", {})
        phase_name = self._get_phase_name(phase_idx)
        return params_config.get(phase_name, {})

    def _param_description(self, key: str) -> str:
        parts: List[str] = []
        description = _load_orfs_variable_descriptions().get(key)
        if description:
            parts.append(_summarize_variable_description(description))
        heuristic_hint = get_parameter_heuristic_hint(key)
        if heuristic_hint:
            parts.append(f"Heuristic: {heuristic_hint}")
        return " ".join(part for part in parts if part)

    def _format_param_definitions_for_phase(self, phase_idx: int) -> str:
        rules = self._param_rules(phase_idx)
        phase_name = self._get_phase_name(phase_idx).capitalize()
        if not rules:
            fallback = {
                1: "CLOCK_PERIOD [0.5-2.0], SYNTH_HIERARCHICAL {0,1}",
                2: "CORE_UTILIZATION [20-99], CORE_ASPECT_RATIO [0.1-2.0], PLACE_DENSITY_LB_ADDON [0-0.99]",
                3: "CELL_PAD_IN_SITES_GLOBAL_PLACEMENT [0-4], CELL_PAD_IN_SITES_DETAIL_PLACEMENT [0-4]",
                4: "CTS_CLUSTER_SIZE [10-40], CTS_CLUSTER_DIAMETER [50-200]",
                5: "ROUTING_LAYER_ADJUSTMENT [0-0.99], TNS_END_PERCENT [0-100]",
            }
            return f"Phase {phase_idx} - {phase_name}: {fallback.get(phase_idx, 'See config')}"
        pieces: List[str] = [f"Phase {phase_idx} - {phase_name}:"]
        for key, spec in rules.items():
            spec_type = spec.get("type")
            if spec_type in {"int", "float"}:
                definition = f"{key} [{spec.get('min')}-{spec.get('max')}]"
            elif spec_type == "binary":
                definition = f"{key} {{0,1}}"
            else:
                definition = key
            description = self._param_description(key)
            if description:
                pieces.append(f"- {definition}: {description}")
            else:
                pieces.append(f"- {definition}")
        return "\n".join(pieces)

    def _format_all_param_definitions(self) -> str:
        phases = [self._format_param_definitions_for_phase(idx) for idx in range(1, 6)]
        return "\n\n".join(phases)

    def _format_param_definitions_for_remaining_phases(self, start_phase_idx: int) -> str:
        phases = [
            self._format_param_definitions_for_phase(idx)
            for idx in range(start_phase_idx + 1, 6)
            if self._param_rules(idx)
        ]
        return "\n\n".join(phases)

    def _get_ancestor_params(self, node: TreeNode) -> dict[str, PhaseParams]:
        ancestors: dict[str, PhaseParams] = {}
        curr: Optional[TreeNode] = node
        while curr and curr.phase_idx > 0:
            ancestors[str(curr.phase_idx)] = curr.params
            curr = curr.parent
        return ancestors

    def _baseline_params(self, phase_idx: int) -> dict[str, Any]:
        baseline = self.config.get("baseline_parameters", {})
        return baseline.get(phase_idx) or baseline.get(str(phase_idx)) or {}

    def _baseline_full_config(self) -> dict[str, Any]:
        full: dict[str, Any] = {}
        for phase_idx in range(1, 6):
            for key, value in (self._baseline_params(phase_idx) or {}).items():
                full[str(key)] = value
        return full

    def _retrieval_query_config(
        self,
        history: Sequence[Mapping[str, Any]] | None,
    ) -> dict[str, Any]:
        """Anchor for nearest-neighbour retrieval: the best clean-feasible
        full configuration observed so far, falling back to the baseline."""
        best_run: Optional[Mapping[str, Any]] = None
        best_score = float("-inf")
        for run in history or []:
            if not isinstance(run, Mapping) or not bool(run.get("clean_feasible")):
                continue
            score = run.get("score")
            if isinstance(score, (int, float)) and float(score) > best_score:
                best_score = float(score)
                best_run = run
        if best_run is not None:
            params = best_run.get("params") or best_run.get("parameters") or {}
            flat: dict[str, Any] = {}
            for value in params.values() if isinstance(params, Mapping) else []:
                if isinstance(value, Mapping):
                    for sub_key, sub_value in value.items():
                        flat[str(sub_key)] = sub_value
            if flat:
                return flat
            if isinstance(params, Mapping) and params:
                return {str(k): v for k, v in params.items()}
        return self._baseline_full_config()

    def _gather_exclusions(self, node: TreeNode, next_phase_idx: int) -> List[Dict[str, Any]]:
        exclusions: List[Dict[str, Any]] = []
        seen: set[str] = set()

        def _append(params: Mapping[str, Any] | None) -> None:
            if not isinstance(params, Mapping):
                return
            key = self._hash_params(params)
            if key in seen:
                return
            seen.add(key)
            exclusions.append(dict(params))

        for child in node.children:
            if child.phase_idx == next_phase_idx:
                _append(child.params)
        return exclusions[-self._max_prompt_exclusions :]

    def _hash_params(self, params: Mapping[str, Any]) -> str:
        return canonical_phase_params_key(params, round_digits=self._similarity_round_digits)

    def _bounded_exclusions(self, params_list: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        unique: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for params in params_list:
            key = self._hash_params(params)
            if key in seen:
                continue
            seen.add(key)
            unique.append(dict(params))
        return unique[-self._max_prompt_exclusions :]

    def _candidate_record(
        self,
        params: Mapping[str, Any],
        remaining_parameters: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        normalized_remaining: FullConfig = {}
        for phase_idx, phase_params in sorted((remaining_parameters or {}).items()):
            if not isinstance(phase_params, Mapping):
                continue
            normalized_remaining[int(phase_idx)] = dict(phase_params)
        return {
            "params": dict(params),
            "remaining_parameters": normalized_remaining,
        }

    def _sanitize_remaining_parameters(
        self,
        remaining_parameters: Mapping[str, Any] | Mapping[int, Any],
        *,
        after_phase_idx: int,
    ) -> FullConfig:
        cleaned: FullConfig = {}
        for raw_phase_idx, phase_params in remaining_parameters.items():
            try:
                phase_idx = int(raw_phase_idx)
            except (TypeError, ValueError):
                continue
            if phase_idx <= after_phase_idx or not isinstance(phase_params, Mapping):
                continue
            sanitized = self._sanitize_params(phase_params, self._param_rules(phase_idx))
            if sanitized:
                cleaned[phase_idx] = sanitized
        return cleaned

    def _history_parameter_summary(
        self,
        history: Sequence[Mapping[str, Any]] | None,
        next_phase_idx: int,
        rules: Mapping[str, Mapping[str, Any]],
    ) -> str:
        mode = self._history_parameter_summary_mode
        if mode == "none":
            return ""
        if not history:
            return (
                "No observed history summary is available for this phase yet. "
                "Use baseline as one anchor, but do not collapse the candidate set to a narrow band."
            )
        if mode == "positive_only":
            selected_runs = [
                run
                for run in history
                if bool(run.get("clean_feasible"))
                and isinstance(run.get("delta_hv"), (int, float))
                and float(run.get("delta_hv") or 0.0) > 0.0
            ]
            summary_prefix = "Frontier-positive clean-run parameter summary: "
            sparse_text = (
                "Frontier-positive clean-run history is sparse for this phase. "
                "Use baseline as one anchor, but do not collapse the candidate set to a narrow band."
            )
        else:
            selected_runs = list(history)
            summary_prefix = "Observed parameter summary across all recorded runs: "
            sparse_text = (
                "Recorded history is sparse for this phase. "
                "Use baseline as one anchor, but do not collapse the candidate set to a narrow band."
            )
        aggregated: dict[str, List[float]] = {}
        for run in selected_runs:
            params = run.get("params") or run.get("parameters") or {}
            phase_params: Mapping[str, Any] = params.get(str(next_phase_idx)) or params.get(next_phase_idx) or {}
            if not isinstance(phase_params, Mapping):
                continue
            for key, value in phase_params.items():
                spec = rules.get(key)
                if not spec or not isinstance(value, (int, float)):
                    continue
                if spec.get("type") == "binary":
                    continue
                aggregated.setdefault(key, []).append(float(value))
        hints: List[str] = []
        for key in rules:
            vals = aggregated.get(key)
            if not vals:
                continue
            vals.sort()
            if len(vals) == 1:
                hints.append(f"{key}: observed={vals[0]:.2f} (n=1)")
                continue
            observed_lo = vals[0]
            observed_hi = vals[-1]
            central_lo = vals[int(0.2 * (len(vals) - 1))]
            central_hi = vals[int(math.ceil(0.8 * (len(vals) - 1)))]
            hints.append(
                f"{key}: observed={observed_lo:.2f}-{observed_hi:.2f}, "
                f"central={central_lo:.2f}-{central_hi:.2f} (n={len(vals)})"
            )
        if hints:
            return summary_prefix + "; ".join(hints)
        return sparse_text

    def _numeric_span(self, spec: Mapping[str, Any], value: float | None = None) -> float:
        lo = spec.get("min")
        hi = spec.get("max")
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            span = float(hi) - float(lo)
            if span > 0.0:
                return span
        if value is not None:
            return max(abs(float(value)), 1.0)
        return 1.0

    def _candidate_distance(
        self,
        params: Mapping[str, Any],
        reference: Mapping[str, Any],
        rules: Mapping[str, Mapping[str, Any]],
    ) -> float:
        if not params:
            return 0.0
        deltas: List[float] = []
        for key, value in params.items():
            ref_value = reference.get(key)
            spec = rules.get(key, {})
            if isinstance(value, (int, float)) and isinstance(ref_value, (int, float)):
                span = self._numeric_span(spec, float(value))
                deltas.append(abs(float(value) - float(ref_value)) / max(span, 1.0e-9))
            else:
                deltas.append(0.0 if value == ref_value else 1.0)
        if not deltas:
            return 0.0
        return float(sum(deltas) / len(deltas))

    def _candidate_risk_score(
        self,
        params: Mapping[str, Any],
        baseline_params: Mapping[str, Any],
        rules: Mapping[str, Mapping[str, Any]],
    ) -> float:
        return self._candidate_distance(params, baseline_params, rules)

    def _candidate_novelty_score(
        self,
        params: Mapping[str, Any],
        reference_params: Sequence[Mapping[str, Any]],
        baseline_params: Mapping[str, Any],
        rules: Mapping[str, Mapping[str, Any]],
    ) -> float:
        references = list(reference_params) if reference_params else [baseline_params]
        distances = [self._candidate_distance(params, ref, rules) for ref in references]
        return min(distances) if distances else 0.0

    def _select_candidate_portfolio(
        self,
        candidates: Sequence[PhaseParams],
        *,
        k: int,
        baseline_params: Mapping[str, Any],
        rules: Mapping[str, Mapping[str, Any]],
        reference_params: Sequence[Mapping[str, Any]],
    ) -> List[PhaseParams]:
        if not candidates or k <= 0:
            return []
        unique_by_hash: Dict[str, PhaseParams] = {}
        for candidate in candidates:
            unique_by_hash.setdefault(self._hash_params(candidate), dict(candidate))
        unique = list(unique_by_hash.values())
        if len(unique) <= k:
            return unique

        safe_target = max(1, min(k, math.ceil(k * self._safe_candidate_fraction)))
        selected: List[PhaseParams] = []
        selected_hashes: set[str] = set()

        safe_ranked = sorted(
            unique,
            key=lambda cand: (
                self._candidate_risk_score(cand, baseline_params, rules),
                -self._candidate_novelty_score(cand, reference_params, baseline_params, rules),
                self._hash_params(cand),
            ),
        )
        for candidate in safe_ranked:
            candidate_hash = self._hash_params(candidate)
            if candidate_hash in selected_hashes:
                continue
            selected.append(candidate)
            selected_hashes.add(candidate_hash)
            if len(selected) >= safe_target:
                break

        remaining = [candidate for candidate in unique if self._hash_params(candidate) not in selected_hashes]
        explore_ranked = sorted(
            remaining,
            key=lambda cand: (
                self._candidate_novelty_score(
                    cand,
                    [*reference_params, *selected],
                    baseline_params,
                    rules,
                ),
                -self._candidate_risk_score(cand, baseline_params, rules),
                self._hash_params(cand),
            ),
            reverse=True,
        )
        for candidate in explore_ranked:
            candidate_hash = self._hash_params(candidate)
            if candidate_hash in selected_hashes:
                continue
            selected.append(candidate)
            selected_hashes.add(candidate_hash)
            if len(selected) >= k:
                return selected[:k]

        for candidate in safe_ranked:
            candidate_hash = self._hash_params(candidate)
            if candidate_hash in selected_hashes:
                continue
            selected.append(candidate)
            selected_hashes.add(candidate_hash)
            if len(selected) >= k:
                break
        return selected[:k]

    def _deterministic_fallback_candidates(
        self,
        baseline_params: Mapping[str, Any],
        param_rules: Mapping[str, Mapping[str, Any]],
        *,
        target_count: int,
        reference_params: Sequence[Mapping[str, Any]],
    ) -> List[PhaseParams]:
        if target_count <= 0:
            return []

        generated: List[PhaseParams] = []
        seen_hashes = {self._hash_params(params) for params in reference_params}
        ordered_keys = sorted(param_rules.keys())

        def _try_add(candidate: Mapping[str, Any]) -> None:
            if len(generated) >= target_count:
                return
            sanitized = self._sanitize_params(candidate, param_rules)
            if not sanitized:
                return
            candidate_hash = self._hash_params(sanitized)
            if candidate_hash in seen_hashes:
                return
            seen_hashes.add(candidate_hash)
            generated.append(sanitized)

        for key in ordered_keys:
            spec = param_rules.get(key, {})
            spec_type = spec.get("type")
            baseline_value = baseline_params.get(key)
            if spec_type == "binary":
                for value in spec.get("values", [0, 1]):
                    if value == baseline_value:
                        continue
                    candidate = dict(baseline_params)
                    candidate[key] = value
                    _try_add(candidate)
            elif spec_type in {"int", "float"}:
                lo = float(spec.get("min", baseline_value or 0.0))
                hi = float(spec.get("max", baseline_value or lo))
                base = float(baseline_value) if isinstance(baseline_value, (int, float)) else (lo + hi) / 2.0
                span = max(hi - lo, 1.0)
                for step in self._deterministic_fallback_steps:
                    for direction in (-1.0, 1.0):
                        candidate = dict(baseline_params)
                        candidate[key] = max(lo, min(hi, base + (direction * span * step)))
                        _try_add(candidate)
            if len(generated) >= target_count:
                return generated[:target_count]

        for idx, first_key in enumerate(ordered_keys):
            first_spec = param_rules.get(first_key, {})
            second_keys = ordered_keys[idx + 1 :]
            if first_spec.get("type") not in {"int", "float"}:
                continue
            first_lo = float(first_spec.get("min", baseline_params.get(first_key, 0.0) or 0.0))
            first_hi = float(first_spec.get("max", baseline_params.get(first_key, first_lo) or first_lo))
            first_base = float(baseline_params.get(first_key, (first_lo + first_hi) / 2.0))
            first_span = max(first_hi - first_lo, 1.0)
            for second_key in second_keys:
                second_spec = param_rules.get(second_key, {})
                if second_spec.get("type") not in {"int", "float"}:
                    continue
                second_lo = float(second_spec.get("min", baseline_params.get(second_key, 0.0) or 0.0))
                second_hi = float(second_spec.get("max", baseline_params.get(second_key, second_lo) or second_lo))
                second_base = float(baseline_params.get(second_key, (second_lo + second_hi) / 2.0))
                second_span = max(second_hi - second_lo, 1.0)
                for step in self._deterministic_fallback_steps[:2]:
                    candidate = dict(baseline_params)
                    candidate[first_key] = max(first_lo, min(first_hi, first_base + (first_span * step)))
                    candidate[second_key] = max(second_lo, min(second_hi, second_base - (second_span * step)))
                    _try_add(candidate)
                    if len(generated) >= target_count:
                        return generated[:target_count]

        return generated[:target_count]

    def _sanitize_params(self, params: Mapping[str, Any], rules: Mapping[str, Mapping[str, Any]]) -> PhaseParams:
        cleaned: PhaseParams = {}
        for key, value in params.items():
            spec = rules.get(key)
            if not spec:
                continue
            spec_type = spec.get("type")
            try:
                if spec_type == "int":
                    num = int(round(float(value)))
                    num = max(spec.get("min", num), min(spec.get("max", num), num))
                    cleaned[key] = num
                elif spec_type == "float":
                    num_f = float(value)
                    num_f = max(spec.get("min", num_f), min(spec.get("max", num_f), num_f))
                    cleaned[key] = num_f
                elif spec_type == "binary":
                    accepted = spec.get("values", [0, 1])
                    num_b = int(value)
                    cleaned[key] = num_b if num_b in accepted else accepted[0]
                else:
                    cleaned[key] = value
            except (TypeError, ValueError):
                continue
        return cleaned

    @weave.op(
        name="generator.build_prompt",
        postprocess_inputs=drop_self,
        postprocess_output=_prompt_preview,
    )
    def _build_candidate_prompt(
        self,
        context: PromptContext,
        objective_desc: str,
        objective_weights: Mapping[str, float] | None,
        objective_references: Mapping[str, float] | None = None,
        ancestor_params: Mapping[str, Any] | None = None,
        next_phase_idx: int = 0,
        param_defs: str = "",
        baseline_params: Mapping[str, Any] | None = None,
        history_parameter_summary: str = "No observed history summary is available for this phase yet.",
        k: int = 1,
        include_remaining_parameters: bool = False,
        remaining_param_defs: str = "",
        remaining_baselines: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> str:
        exclusions_text = json.dumps(context.excluded_params, indent=2) if context.excluded_params else "[]"
        ancestor_payload = ancestor_params or {}
        baseline_payload = baseline_params or {}
        weights_text = json.dumps(objective_weights or {}, sort_keys=True)
        refs_text = json.dumps(objective_references or {}, sort_keys=True)
        include_suffix = bool(include_remaining_parameters and remaining_param_defs.strip())
        baseline_block = (
            json.dumps(remaining_baselines or {}, indent=2)
            if include_suffix
            else json.dumps(baseline_payload, indent=2)
        )
        additional_param_defs = (
            f"\nAdditional remaining-phase parameter definitions:\n{remaining_param_defs}"
            if include_suffix
            else ""
        )
        history_summary_block = (
            f"""
Observed history parameter summary for this phase:
{history_parameter_summary}

Use observed history as context, not as a hard trust region.
"""
            if history_parameter_summary.strip()
            else ""
        )
        retrieval_block = (
            f"""
[Retrieved nearest within-run measurements (local, parameter-nearest)]
The following previously executed full configurations are closest to the
current best configuration. Each line shows the complete parameter set and its
measured outcome. Use them as concrete local evidence of how nearby settings
behaved, including nearby failures.
{context.nearest_neighbor_summary}
"""
            if context.nearest_neighbor_summary.strip()
            else ""
        )
        requirements_block = (
            f"""
Requirements:
- Return Phase {next_phase_idx} parameters in `params`.
- Also return `remaining_parameters` for every later phase that still needs values.
- Use string phase indices as keys inside `remaining_parameters`.
- Use only allowed keys and stay within bounds for every phase.
- Do not return candidates that canonicalize to excluded or recently rejected settings.
- Produce strategically distinct candidates with different trade-off intents when feasible.
"""
            if include_suffix
            else f"""
Requirements:
- Return Phase {next_phase_idx} parameters only.
- Use only allowed keys and stay within bounds.
- Do not return candidates that canonicalize to excluded or recently rejected settings.
- Produce strategically distinct candidates with different trade-off intents when feasible.
"""
        )
        output_block = (
            """
{
  "candidates": [
    {
      "rationale": "short rationale",
      "params": {...},
      "remaining_parameters": {
        "PHASE_INDEX": { "PARAM": value, ... },
        ...
      }
    },
    ...
  ]
}
"""
            if include_suffix
            else """
{
  "candidates": [
    {
      "rationale": "short rationale",
      "params": {...}
    },
    ...
  ]
}
"""
        )
        task_line = (
            f"Task: generate exactly {k} candidate full-run suffixes starting at Phase {next_phase_idx}."
            if include_suffix
            else f"Task: generate exactly {k} candidate parameter sets for Phase {next_phase_idx} only."
        )
        return f"""
{EDA_EXPERT_PROMPT}

{task_line}
Optimize for the eventual full-run result, not for local phase conservatism alone.

Context:
- Platform: {context.platform}
- PDK: {context.pdk_description}
- Design: {context.design}
- Objective: {objective_desc}
- Normalized objective weights: {weights_text}
- Baseline metric references: {refs_text}
- Failure Hotspots: {context.failure_hotspots}

[Decision Principle]
Construct a candidate set using three principles:
1) objective alignment,
2) feasibility gating,
3) candidate-set coverage.

[Objective Alignment]
Use the weighted improvement target as a coarse alignment prior:
score =
  w_power  * (ref_power  - power)  / ref_power +
  w_timing * (ref_timing - timing) / ref_timing +
  w_area   * (ref_area   - area)   / ref_area

Current fixed prefix is context, not the goal. Judge each proposal by its likely effect on the final full run.
Do not maximize this scalar blindly if archive evidence suggests the proposal is redundant or brittle.

[Feasibility Gating]
- Do not propose candidates with clear evidence of invalidity or severe late-stage failure risk.
- Do not collapse the entire candidate set to only the most conservative region.
- Reject candidates that predictably improve one raw metric while clearly damaging the weighted objective.

Current fixed prefix:
{json.dumps(ancestor_payload, indent=2)}

Baseline for pending phases:
{baseline_block}

Allowed parameters:
{param_defs}
{additional_param_defs}

{history_summary_block}

[Candidate-Set Coverage]
The returned set should collectively:
- avoid collapsing to a single previously observed parameter band,
- include candidates aimed at sparse archive/frontier neighborhoods,
- preserve useful downstream options for later phases,
- avoid no-op perturbations around the baseline,
- avoid strategically identical or near-duplicate variants.

Recent frontier-expanding runs:
{context.frontier_runs_summary}
{retrieval_block}
Recently redundant low-HV regions:
{context.redundant_region_summary}

Exploration gaps:
{context.exploration_gap_summary}

Canonicalization and dedup rules:
{context.canonicalization_summary}

Recent duplicate rejects after canonicalization:
{context.duplicate_rejects_summary}

{requirements_block}

Excluded existing candidates:
{exclusions_text}

Strict output format:
Respond in json only. Return ONLY:
{output_block}
"""

    @weave.op(
        name="generator.generate_candidates",
        postprocess_inputs=drop_self,
        postprocess_output=summarize_candidates,
    )
    def generate_next_phase_candidates(
        self,
        expansion_node: TreeNode,
        objective_profile: ObjectiveProfile,
        next_phase_idx: int,
        k: int,
        *,
        platform: str | None = None,
        design: str | None = None,
        objective: str | None = None,
        history: Sequence[Mapping[str, Any]] | None = None,
        fail_counts: Mapping[str, int] | None = None,
        diversity_boost: bool = False,
    ) -> list[PhaseParams]:
        records = self._generate_next_phase_candidate_records(
            expansion_node,
            objective_profile,
            next_phase_idx,
            k,
            platform=platform,
            design=design,
            objective=objective,
            history=history,
            fail_counts=fail_counts,
            diversity_boost=diversity_boost,
            include_remaining_parameters=False,
        )
        return [dict(record["params"]) for record in records]

    def generate_next_phase_candidates_with_suffix(
        self,
        expansion_node: TreeNode,
        objective_profile: ObjectiveProfile,
        next_phase_idx: int,
        k: int,
        *,
        platform: str | None = None,
        design: str | None = None,
        objective: str | None = None,
        history: Sequence[Mapping[str, Any]] | None = None,
        fail_counts: Mapping[str, int] | None = None,
        diversity_boost: bool = False,
    ) -> list[Dict[str, Any]]:
        return self._generate_next_phase_candidate_records(
            expansion_node,
            objective_profile,
            next_phase_idx,
            k,
            platform=platform,
            design=design,
            objective=objective,
            history=history,
            fail_counts=fail_counts,
            diversity_boost=diversity_boost,
            include_remaining_parameters=True,
        )

    def _generate_next_phase_candidate_records(
        self,
        expansion_node: TreeNode,
        objective_profile: ObjectiveProfile,
        next_phase_idx: int,
        k: int,
        *,
        platform: str | None = None,
        design: str | None = None,
        objective: str | None = None,
        history: Sequence[Mapping[str, Any]] | None = None,
        fail_counts: Mapping[str, int] | None = None,
        diversity_boost: bool = False,
        include_remaining_parameters: bool = False,
    ) -> list[Dict[str, Any]]:
        if not self._proposal_context_enabled:
            # no_context ablation: prompts keep their scaffolding but every
            # measured-context block renders its cold-start placeholder.
            history, fail_counts = None, None
        ancestor_params = self._get_ancestor_params(expansion_node)
        param_rules = self._param_rules(next_phase_idx)
        param_defs = self._format_param_definitions_for_phase(next_phase_idx)
        baseline_params = self._baseline_params(next_phase_idx)
        history_parameter_summary = self._history_parameter_summary(history, next_phase_idx, param_rules)
        remaining_baselines = {
            phase_idx: self._baseline_params(phase_idx)
            for phase_idx in range(next_phase_idx, 6)
        }
        remaining_param_defs = self._format_param_definitions_for_remaining_phases(next_phase_idx)
        platform_name = platform or self.config.get("platform", "unknown")
        design_name = design or self.config.get("design", "unknown")
        objective_name = (
            objective
            or getattr(objective_profile, "raw_goal", None)
            or getattr(objective_profile, "tradeoff_description", None)
            or "balanced"
        )
        base_exclusions = self._gather_exclusions(expansion_node, next_phase_idx)
        if self._generation_mode == "random":
            generated = self._generate_non_llm_candidates(
                expansion_node,
                next_phase_idx=next_phase_idx,
                k=k,
                baseline_params=baseline_params,
                param_rules=param_rules,
                base_exclusions=base_exclusions,
                full_range_random=True,
            )
            return [self._candidate_record(params) for params in generated]
        if self._generation_mode == "heuristic":
            generated = self._generate_non_llm_candidates(
                expansion_node,
                next_phase_idx=next_phase_idx,
                k=k,
                baseline_params=baseline_params,
                param_rules=param_rules,
                base_exclusions=base_exclusions,
                full_range_random=False,
            )
            return [self._candidate_record(params) for params in generated]

        dynamic_exclusions: List[Dict[str, Any]] = list(base_exclusions)
        raw_request_k = max(k, k * max(1, self._raw_candidate_multiplier))
        if diversity_boost:
            raw_request_k += k

        raw_pool: List[Dict[str, Any]] = []
        seen_hashes: set[str] = set()
        recent_duplicate_rejects: List[Dict[str, Any]] = []
        total_raw = 0
        total_canonical = 0
        duplicates_filtered = 0
        attempt = 0
        deterministic_fallback_used = 0
        expansion_stop_reason = "retry_budget_exhausted"

        full_config_context = self._proposal_context_mode == "full_config"
        retrieval_query_config = (
            self._retrieval_query_config(history) if self._retrieval_enabled else None
        )
        while attempt <= self._max_regen_attempts:
            context = build_prompt_context(
                platform=platform_name,
                design=design_name,
                objective=objective_name,
                phase_label=str(next_phase_idx),
                history=history,
                fail_counts=fail_counts,
                exclusions=self._bounded_exclusions(dynamic_exclusions),
                duplicate_rejects=recent_duplicate_rejects,
                canonical_round_digits=self._similarity_round_digits,
                full_config=full_config_context,
                retrieval_enabled=self._retrieval_enabled,
                query_config=retrieval_query_config,
            )
            prompt = self._build_candidate_prompt(
                context=context,
                objective_desc=objective_profile.tradeoff_description or objective_name,
                objective_weights=getattr(objective_profile, "priorities", None),
                objective_references=getattr(objective_profile, "references", None),
                ancestor_params=ancestor_params,
                next_phase_idx=next_phase_idx,
                param_defs=param_defs,
                baseline_params=baseline_params,
                history_parameter_summary=history_parameter_summary,
                k=raw_request_k,
                include_remaining_parameters=include_remaining_parameters,
                remaining_param_defs=remaining_param_defs,
                remaining_baselines=remaining_baselines,
            )
            messages: List[dict[str, str]] = [{"role": "user", "content": prompt}]
            try:
                response = self.call_llm(messages)
            except Exception as exc:
                logger.error(f"Candidate generation failed: {exc}")
                response = None
            if (
                response is None
                and self.last_call_failure_kind in {"transport", "timeout"}
            ):
                expansion_stop_reason = "llm_transport_failure"
                logger.warning(
                    "Stopping candidate regeneration after transport failure: %s",
                    self.last_call_failure_detail,
                )
                break

            sanitized_batch, batch_total = self._extract_candidate_record_batch(
                response,
                next_phase_idx=next_phase_idx,
                param_rules=param_rules,
                include_remaining_parameters=include_remaining_parameters,
            )
            total_raw += batch_total
            total_canonical += len(sanitized_batch)

            new_cands = self._merge_unique_candidate_records(
                sanitized_batch,
                seen_hashes,
                list(dynamic_exclusions),
                param_rules,
                duplicate_rejects=recent_duplicate_rejects,
            )
            duplicates_filtered += max(0, len(sanitized_batch) - len(new_cands))
            raw_pool.extend(new_cands)
            if len(
                self._select_candidate_portfolio(
                    [dict(record["params"]) for record in raw_pool],
                    k=k,
                    baseline_params=baseline_params,
                    rules=param_rules,
                    reference_params=base_exclusions,
                )
            ) >= k:
                expansion_stop_reason = "requested_k_reached"
                break

            dynamic_exclusions.extend(dict(record["params"]) for record in new_cands)
            attempt += 1

        record_by_hash = {
            self._hash_params(record["params"]): record
            for record in raw_pool
        }
        selected = self._select_candidate_portfolio(
            [dict(record["params"]) for record in raw_pool],
            k=k,
            baseline_params=baseline_params,
            rules=param_rules,
            reference_params=base_exclusions,
        )
        if len(selected) < k:
            fallback_candidates = self._deterministic_fallback_candidates(
                baseline_params,
                param_rules,
                target_count=k - len(selected),
                reference_params=[*base_exclusions, *[record["params"] for record in raw_pool]],
            )
            deterministic_fallback_used = len(fallback_candidates)
            for params in fallback_candidates:
                record = self._candidate_record(params)
                raw_pool.append(record)
                record_by_hash[self._hash_params(record["params"])] = record
            selected = self._select_candidate_portfolio(
                [dict(record["params"]) for record in raw_pool],
                k=k,
                baseline_params=baseline_params,
                rules=param_rules,
                reference_params=base_exclusions,
            )

        fillers_added = 0
        refill_attempts = 0
        while len(selected) < k:
            fallback = self._fallback_candidate(baseline_params, param_rules)
            refill_attempts += 1
            if not fallback:
                break
            cand_hash = self._hash_params(fallback)
            if cand_hash in seen_hashes:
                if refill_attempts > k * 3:
                    break
                continue
            seen_hashes.add(cand_hash)
            record = self._candidate_record(fallback)
            raw_pool.append(record)
            record_by_hash[self._hash_params(record["params"])] = record
            fillers_added += 1
            selected = self._select_candidate_portfolio(
                [dict(record["params"]) for record in raw_pool],
                k=k,
                baseline_params=baseline_params,
                rules=param_rules,
                reference_params=base_exclusions,
            )

        collected = [
            record_by_hash[self._hash_params(params)]
            for params in selected[:k]
            if self._hash_params(params) in record_by_hash
        ]
        logger.debug(f"Generated {len(collected)} candidates for phase {next_phase_idx}")
        self._last_stats = {
            "mode": "llm",
            "requested_k": k,
            "raw_request_k": raw_request_k,
            "raw_children_returned": total_raw,
            "returned_total": total_raw,
            "canonical_children_count": total_canonical,
            "unique_candidate_pool_count": len(raw_pool),
            "unique_count": len(collected),
            "selected_count": len(collected),
            "attempts": attempt + 1,
            "retry_count": attempt,
            "fallback_used": fillers_added,
            "deterministic_fallback_used": deterministic_fallback_used,
            "duplicates_filtered": duplicates_filtered,
            "duplicate_reject_feedback_count": len(recent_duplicate_rejects),
            "diversity_boost": diversity_boost,
            "expansion_stop_reason": expansion_stop_reason,
            "suffix_candidates_count": sum(
                1 for record in collected if record.get("remaining_parameters")
            ),
        }
        if not collected:
            logger.warning("Falling back to empty candidate list after retries.")
        return collected

    def _extract_candidate_record_batch(
        self,
        response: Optional[Mapping[str, Any]],
        *,
        next_phase_idx: int,
        param_rules: Mapping[str, Mapping[str, Any]],
        include_remaining_parameters: bool,
    ) -> Tuple[List[Dict[str, Any]], int]:
        if not response:
            return ([], 0)
        candidates_raw = response.get("candidates") if isinstance(response, Mapping) else None
        if not isinstance(candidates_raw, list):
            logger.warning("Generator response missing 'candidates' list.")
            return ([], 0)
        cleaned: List[Dict[str, Any]] = []
        for cand in candidates_raw:
            params = cand.get("params") if isinstance(cand, Mapping) else None
            if not isinstance(params, Mapping):
                continue
            sanitized = self._sanitize_params(params, param_rules)
            if not sanitized:
                continue
            remaining_parameters: FullConfig = {}
            if include_remaining_parameters and isinstance(cand, Mapping):
                remaining_raw = cand.get("remaining_parameters")
                if isinstance(remaining_raw, Mapping):
                    remaining_parameters = self._sanitize_remaining_parameters(
                        remaining_raw,
                        after_phase_idx=next_phase_idx,
                    )
            cleaned.append(self._candidate_record(sanitized, remaining_parameters))
        return cleaned, len(candidates_raw)

    def _merge_unique_candidate_records(
        self,
        candidates: Sequence[Dict[str, Any]],
        seen_hashes: set[str],
        reference_params: List[Mapping[str, Any]],
        rules: Mapping[str, Mapping[str, Any]],
        *,
        duplicate_rejects: List[Dict[str, Any]] | None = None,
    ) -> List[Dict[str, Any]]:
        unique: List[Dict[str, Any]] = []
        reference_hashes = {self._hash_params(params) for params in reference_params}
        for cand in candidates:
            params = cand.get("params")
            if not isinstance(params, Mapping):
                continue
            key = self._hash_params(params)
            if key in seen_hashes or key in reference_hashes:
                self._record_duplicate_reject(
                    duplicate_rejects,
                    params=params,
                    reason="canonical_duplicate",
                )
                continue
            if not self._is_meaningful_against_existing(params, reference_params, rules):
                self._record_duplicate_reject(
                    duplicate_rejects,
                    params=params,
                    reason="too_similar_to_existing",
                )
                continue
            seen_hashes.add(key)
            reference_hashes.add(key)
            unique.append(
                self._candidate_record(
                    params,
                    cand.get("remaining_parameters") if isinstance(cand.get("remaining_parameters"), Mapping) else None,
                )
            )
            reference_params.append(dict(params))
        return unique

    def _record_duplicate_reject(
        self,
        duplicate_rejects: List[Dict[str, Any]] | None,
        *,
        params: Mapping[str, Any],
        reason: str,
    ) -> None:
        if duplicate_rejects is None:
            return
        entry = {"reason": reason, "params": dict(params)}
        duplicate_rejects.append(entry)
        if len(duplicate_rejects) > self._max_prompt_exclusions:
            del duplicate_rejects[:-self._max_prompt_exclusions]

    def _is_meaningful_against_existing(
        self,
        params: Mapping[str, Any],
        reference_params: Sequence[Mapping[str, Any]],
        rules: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        if not self._similarity_filter_enabled:
            return True
        if not reference_params:
            return True
        required_changes = max(1, min(self._min_param_changes, len(params)))
        for ref in reference_params:
            changed = 0
            for key, value in params.items():
                if key not in ref:
                    continue
                ref_value = ref[key]
                if isinstance(value, (int, float)) and isinstance(ref_value, (int, float)):
                    spec = rules.get(key, {})
                    span = float(spec.get("max", 0)) - float(spec.get("min", 0))
                    span = span if span > 0 else max(abs(float(value)), 1.0)
                    delta = abs(float(value) - float(ref_value)) / span
                    if delta >= self._min_param_delta:
                        changed += 1
                else:
                    if value != ref_value:
                        changed += 1
                if changed >= self._min_param_changes:
                    break
            if changed < required_changes:
                return False
        return True

    def _fallback_candidate(
        self,
        baseline_params: Mapping[str, Any],
        param_rules: Mapping[str, Mapping[str, Any]],
    ) -> PhaseParams | None:
        if not param_rules:
            return dict(baseline_params)
        candidate: Dict[str, Any] = dict(baseline_params)
        for key, spec in param_rules.items():
            spec_type = spec.get("type")
            if spec_type in {"int", "float"}:
                lo = float(spec.get("min", 0.0))
                hi = float(spec.get("max", lo))
                if hi < lo:
                    lo, hi = hi, lo
                mid = (lo + hi) / 2.0
                jitter = (hi - lo) * self._fallback_jitter_pct
                candidate.setdefault(key, mid)
                candidate[key] = max(lo, min(hi, float(candidate[key]) + random.uniform(-jitter, jitter)))
            elif spec_type == "binary":
                values = spec.get("values", [0, 1])
                candidate.setdefault(key, values[0])
            else:
                candidate.setdefault(key, spec.get("default", baseline_params.get(key, 0)))
        sanitized = self._sanitize_params(candidate, param_rules)
        return sanitized or None

    def _context_seed(self, expansion_node: TreeNode, next_phase_idx: int) -> int:
        payload = json.dumps(
            {
                "phase_idx": next_phase_idx,
                "ancestor_params": self._get_ancestor_params(expansion_node),
                "node_phase_idx": expansion_node.phase_idx,
            },
            sort_keys=True,
        )
        return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)

    def _rotate_candidates_by_context(
        self,
        candidates: Sequence[PhaseParams],
        expansion_node: TreeNode,
        next_phase_idx: int,
    ) -> List[PhaseParams]:
        rotated = [dict(candidate) for candidate in candidates]
        if len(rotated) <= 1:
            return rotated
        shift = self._context_seed(expansion_node, next_phase_idx) % len(rotated)
        if shift == 0:
            return rotated
        return rotated[shift:] + rotated[:shift]

    def _structured_random_candidates(
        self,
        baseline_params: Mapping[str, Any],
        param_rules: Mapping[str, Mapping[str, Any]],
        *,
        target_count: int,
        reference_params: Sequence[Mapping[str, Any]],
        rng: random.Random,
        full_range: bool,
    ) -> List[PhaseParams]:
        if target_count <= 0 or not param_rules:
            return []

        ordered_keys = sorted(param_rules.keys())
        generated: List[PhaseParams] = []
        seen_hashes = {self._hash_params(params) for params in reference_params}
        max_attempts = max(target_count * 12, len(ordered_keys) * 6, 12)
        attempts = 0

        while len(generated) < target_count and attempts < max_attempts:
            attempts += 1
            candidate: Dict[str, Any] = dict(baseline_params)
            change_count = 1 if len(ordered_keys) == 1 else rng.randint(1, min(2, len(ordered_keys)))
            chosen_keys = rng.sample(ordered_keys, k=change_count)
            for key in chosen_keys:
                spec = param_rules.get(key, {})
                spec_type = spec.get("type")
                baseline_value = baseline_params.get(key)
                if spec_type == "binary":
                    values = list(spec.get("values", [0, 1]))
                    alternatives = [value for value in values if value != baseline_value]
                    candidate[key] = rng.choice(alternatives or values)
                    continue
                if spec_type not in {"int", "float"}:
                    candidate[key] = spec.get("default", baseline_params.get(key, 0))
                    continue
                lo = float(spec.get("min", baseline_value or 0.0))
                hi = float(spec.get("max", baseline_value or lo))
                if hi < lo:
                    lo, hi = hi, lo
                if full_range:
                    sampled = rng.uniform(lo, hi)
                else:
                    base = float(baseline_value) if isinstance(baseline_value, (int, float)) else (lo + hi) / 2.0
                    span = max(hi - lo, 1.0)
                    step = rng.choice(self._deterministic_fallback_steps or (0.15, 0.30, 0.45))
                    direction = rng.choice((-1.0, 1.0))
                    sampled = max(lo, min(hi, base + (direction * span * step)))
                candidate[key] = int(round(sampled)) if spec_type == "int" else sampled

            sanitized = self._sanitize_params(candidate, param_rules)
            if not sanitized:
                continue
            candidate_hash = self._hash_params(sanitized)
            if candidate_hash in seen_hashes:
                continue
            if not self._is_meaningful_against_existing(
                sanitized,
                [*reference_params, *generated],
                param_rules,
            ):
                continue
            seen_hashes.add(candidate_hash)
            generated.append(sanitized)
        return generated

    def _generate_non_llm_candidates(
        self,
        expansion_node: TreeNode,
        *,
        next_phase_idx: int,
        k: int,
        baseline_params: Mapping[str, Any],
        param_rules: Mapping[str, Mapping[str, Any]],
        base_exclusions: Sequence[Mapping[str, Any]],
        full_range_random: bool,
    ) -> List[PhaseParams]:
        raw_request_k = max(k, k * max(1, self._raw_candidate_multiplier))
        rng = random.Random(self._context_seed(expansion_node, next_phase_idx))
        raw_pool: List[PhaseParams] = []

        deterministic_fallback_used = 0
        if not full_range_random:
            deterministic_candidates = self._deterministic_fallback_candidates(
                baseline_params,
                param_rules,
                target_count=raw_request_k,
                reference_params=base_exclusions,
            )
            deterministic_fallback_used = len(deterministic_candidates)
            raw_pool.extend(deterministic_candidates)

        remaining = max(0, raw_request_k - len(raw_pool))
        random_candidates = self._structured_random_candidates(
            baseline_params,
            param_rules,
            target_count=remaining,
            reference_params=[*base_exclusions, *raw_pool],
            rng=rng,
            full_range=full_range_random,
        )
        raw_pool.extend(random_candidates)

        selected = self._select_candidate_portfolio(
            raw_pool,
            k=k,
            baseline_params=baseline_params,
            rules=param_rules,
            reference_params=base_exclusions,
        )
        selected = self._rotate_candidates_by_context(selected, expansion_node, next_phase_idx)

        fillers_added = 0
        refill_attempts = 0
        while len(selected) < k:
            fallback = self._fallback_candidate(baseline_params, param_rules)
            refill_attempts += 1
            if not fallback:
                break
            candidate_hash = self._hash_params(fallback)
            if candidate_hash in {self._hash_params(params) for params in [*base_exclusions, *raw_pool]}:
                if refill_attempts > k * 3:
                    break
                continue
            raw_pool.append(fallback)
            fillers_added += 1
            selected = self._select_candidate_portfolio(
                raw_pool,
                k=k,
                baseline_params=baseline_params,
                rules=param_rules,
                reference_params=base_exclusions,
            )
            selected = self._rotate_candidates_by_context(selected, expansion_node, next_phase_idx)

        collected = selected[:k]
        self._last_stats = {
            "mode": "random" if full_range_random else "heuristic",
            "requested_k": k,
            "raw_request_k": raw_request_k,
            "raw_children_returned": len(raw_pool),
            "returned_total": len(raw_pool),
            "canonical_children_count": len(raw_pool),
            "unique_candidate_pool_count": len(raw_pool),
            "unique_count": len(collected),
            "selected_count": len(collected),
            "attempts": 1,
            "retry_count": 0,
            "fallback_used": fillers_added,
            "deterministic_fallback_used": deterministic_fallback_used,
            "duplicates_filtered": 0,
            "diversity_boost": False,
            "expansion_stop_reason": (
                "requested_k_reached" if len(collected) >= k else "candidate_pool_exhausted"
            ),
        }
        return collected

    def get_last_generation_stats(self) -> dict[str, Any]:
        return dict(self._last_stats)

    def fallback_phase_params(self, phase_idx: int) -> PhaseParams:
        """
        Deterministic safety fallback for a phase when LLM output is missing/invalid.
        """
        baseline = self._baseline_params(phase_idx)
        rules = self._param_rules(phase_idx)
        fallback = self._fallback_candidate(baseline, rules)
        if fallback is not None:
            return fallback
        return dict(baseline)

    def generate_parameters(
        self,
        expansion_node: TreeNode,
        objective_profile: ObjectiveProfile,
        target_phase: int | None = None,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
        fail_counts: Mapping[str, int] | None = None,
    ) -> dict[int, PhaseParams]:
        """
        Legacy compatibility: generates parameters for remaining phases or a specific target phase.
        """
        if not self._proposal_context_enabled:
            history, fail_counts = None, None
        current_phase = expansion_node.phase_idx
        if target_phase is not None:
            phases_to_generate = [target_phase]
            task_desc = f"Generate parameters for Phase {target_phase} ONLY."
        else:
            phases_to_generate = list(range(current_phase + 1, 6))
            task_desc = "Generate parameters for all remaining phases."

        if not phases_to_generate:
            return {}

        if self._generation_mode in {"random", "heuristic"}:
            generated_remaining: dict[int, PhaseParams] = {}
            cursor = expansion_node
            full_range_random = self._generation_mode == "random"
            for phase_idx in phases_to_generate:
                generated = self._generate_non_llm_candidates(
                    cursor,
                    next_phase_idx=phase_idx,
                    k=1,
                    baseline_params=self._baseline_params(phase_idx),
                    param_rules=self._param_rules(phase_idx),
                    base_exclusions=self._gather_exclusions(cursor, phase_idx),
                    full_range_random=full_range_random,
                )
                phase_params = dict(generated[0]) if generated else self.fallback_phase_params(phase_idx)
                generated_remaining[phase_idx] = phase_params
                cursor = TreeNode(parent=cursor, phase_idx=phase_idx, params=phase_params, prior=1.0)
            return generated_remaining

        ancestor_params = self._get_ancestor_params(expansion_node)
        param_defs = self._format_all_param_definitions()
        platform_name = self.config.get("platform", "unknown")
        design_name = self.config.get("design", "unknown")
        objective_name = (
            getattr(objective_profile, "raw_goal", None)
            or getattr(objective_profile, "tradeoff_description", None)
            or "balanced"
        )
        weights_text = json.dumps(getattr(objective_profile, "priorities", {}) or {}, sort_keys=True)
        refs_text = json.dumps(getattr(objective_profile, "references", {}) or {}, sort_keys=True)
        baseline_payload = {
            phase_idx: self._baseline_params(phase_idx)
            for phase_idx in phases_to_generate
        }
        context = build_prompt_context(
            platform=platform_name,
            design=design_name,
            objective=objective_name,
            phase_label=str(phases_to_generate[0]),
            history=history,
            fail_counts=fail_counts,
            exclusions=None,
        )

        prompt = f"""
{EDA_EXPERT_PROMPT}

[Mission]
Complete the remaining phase parameters so the flow can run end-to-end and preserve strong archive-expansion potential. Feasibility is required, but among plausibly clean suffixes prefer ones that support better final Pareto outcomes. Respond in json only.

[Decision Principle]
Construct the rollout suffix using three principles:
1) objective alignment,
2) feasibility gating,
3) suffix quality and optionality.

[Objective Alignment]
Use weighted improvement relative to baseline references as a coarse alignment prior:
score =
  w_power  * (ref_power  - power)  / ref_power +
  w_timing * (ref_timing - timing) / ref_timing +
  w_area   * (ref_area   - area)   / ref_area

Normalized objective weights: {weights_text}
Baseline metric references: {refs_text}
Do not maximize this scalar blindly if the suffix looks redundant with recent low-HV regions or closes off better later-phase options.

[Feasibility Gating]
- Reject suffixes with clear evidence of invalidity or severe late-stage failure risk.
- Use failure hotspots as cautionary evidence, not as automatic vetoes.
- Among plausibly clean suffixes, do not default to the most conservative setting.

[Suffix Quality]
- Prefer suffixes consistent with recent frontier-expanding regions.
- Avoid suffixes that merely replay recently redundant low-HV regions.
- Preserve useful later-phase optionality instead of overcommitting too early.

== Global Context ==
- Platform: {context.platform}
- PDK: {context.pdk_description}
- Design: {context.design}
- Objective: {objective_profile.tradeoff_description or objective_name}
- Failure Hotspots: {context.failure_hotspots}

== Current State ==
Completed phases: {sorted(int(x) for x in ancestor_params.keys())}
Fixed params: {json.dumps(ancestor_params, indent=2)}

== Task ==
{task_desc}

== Baseline for Remaining Phases ==
{json.dumps(baseline_payload, indent=2)}

== Parameter Definitions ==
{param_defs}

== Next-Open-Phase Frontier Calibration ==
Recent frontier-expanding runs:
{context.frontier_runs_summary}

Recently redundant low-HV regions:
{context.redundant_region_summary}

Exploration gaps:
{context.exploration_gap_summary}

== Output Format ==
Respond in json only. Return:
{{
  "remaining_parameters": {{
    "PHASE_INDEX": {{ "PARAM": value, ... }},
    ...
  }}
}}
"""

        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        max_retries = 2
        for _ in range(max_retries + 1):
            try:
                response = self.call_llm(messages)
                if not response:
                    continue
                remaining = response.get("remaining_parameters")
                if not isinstance(remaining, Mapping):
                    messages.append({"role": "assistant", "content": json.dumps(response)})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Error: missing 'remaining_parameters' object. Please return valid json.",
                        }
                    )
                    continue
                result: dict[int, PhaseParams] = {}
                for key, value in remaining.items():
                    try:
                        phase_idx = int(key)
                    except (TypeError, ValueError):
                        continue
                    if phase_idx in phases_to_generate and isinstance(value, Mapping):
                        result[phase_idx] = dict(value)
                if result:
                    return result
            except Exception as exc:
                logger.error(f"generate_parameters failed: {exc}")
        return {}
