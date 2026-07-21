from __future__ import annotations

import os
import re
import yaml
from typing import Any, Dict, Mapping, Optional, Sequence


def _read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle) or {}


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
            continue
        merged[key] = value
    return merged


def _normalize_selection_eval_aliases(config: Dict[str, Any]) -> Dict[str, Any]:
    legacy = dict(config.get("triage", {}) or {})
    modern = dict(config.get("selection_eval", {}) or {})
    if not legacy and not modern:
        return config

    merged_section = _deep_merge_dicts(legacy, modern)
    normalized = dict(config)
    normalized["selection_eval"] = dict(merged_section)
    # Preserve the legacy alias so older callers keep working.
    normalized["triage"] = dict(merged_section)
    return normalized


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return None


def resolve_ablation_generator_mode(config: Mapping[str, Any]) -> str:
    ablation_cfg = dict(config.get("ablation", {}) or {})
    explicit_enabled = _coerce_optional_bool(ablation_cfg.get("generator_agent_enabled"))
    if explicit_enabled is not None:
        return "llm" if explicit_enabled else "random"
    return str(ablation_cfg.get("generator_mode", "llm")).lower()


def resolve_ablation_generator_enabled(config: Mapping[str, Any]) -> bool:
    return resolve_ablation_generator_mode(config) == "llm"


def resolve_ablation_search_mode(config: Mapping[str, Any]) -> str:
    ablation_cfg = dict(config.get("ablation", {}) or {})
    mode = str(ablation_cfg.get("search_mode", "mcts")).strip().lower()
    return mode if mode in {"mcts", "flat"} else "mcts"


def resolve_ablation_proposal_context_mode(config: Mapping[str, Any]) -> str:
    """Granularity of the in-context proposal examples.

    "prefix"      -> per-phase slices conditioned on the tree prefix (default
                     for MCTS; matches PILOT-Agent's per-phase proposal agent).
    "full_config" -> complete 11-parameter configurations (the fair condition
                     for a flat baseline that proposes the whole config at once).

    Flat search defaults to "full_config" so the flat baseline is never starved
    of full-configuration context relative to what it is asked to produce.
    """
    ablation_cfg = dict(config.get("ablation", {}) or {})
    raw = ablation_cfg.get("proposal_context_mode")
    if raw is not None:
        mode = str(raw).strip().lower()
        if mode in {"prefix", "full_config"}:
            return mode
    return "full_config" if resolve_ablation_search_mode(config) == "flat" else "prefix"


def resolve_ablation_retrieval_enabled(config: Mapping[str, Any]) -> bool:
    """Whether to inject nearest-neighbour (local) retrieval examples.

    Off by default; the CROP-style retrieval baseline turns it on so the prompt
    carries both global (frontier/failure) and local (parameter-nearest) within
    -run measurements.
    """
    ablation_cfg = dict(config.get("ablation", {}) or {})
    explicit = _coerce_optional_bool(ablation_cfg.get("retrieval_enabled"))
    return bool(explicit) if explicit is not None else False


def resolve_ablation_surrogate_candidate_selection(config: Mapping[str, Any]) -> bool:
    """Whether the surrogate ranks/filters the LLM candidate set.

    True (default) keeps the surrogate argmax selection; False runs the LLM's
    proposed order directly (retrieval-only baseline). The surrogate models and
    archive are still maintained either way -- only candidate ranking changes.
    """
    ablation_cfg = dict(config.get("ablation", {}) or {})
    explicit = _coerce_optional_bool(ablation_cfg.get("surrogate_candidate_selection"))
    return True if explicit is None else bool(explicit)


def resolve_ablation_proposal_context_enabled(config: Mapping[str, Any]) -> bool:
    """Whether the generator prompt carries measured search-state context.

    True (default) injects history, frontier runs, failure hotspots, exploration
    gaps, and redundant-region summaries. False keeps the prompt scaffolding but
    permanently renders the cold-start placeholders (parameter definitions and
    baselines only) — the no_context ablation.
    """
    ablation_cfg = dict(config.get("ablation", {}) or {})
    explicit = _coerce_optional_bool(ablation_cfg.get("proposal_context_enabled"))
    return True if explicit is None else bool(explicit)


def resolve_ablation_surrogate_screening_enabled(config: Mapping[str, Any]) -> bool:
    """Whether the surrogate screens candidates during tree selection.

    True (default) sets the surrogate-backed selection evaluator on the search
    and retrains the surrogate each batch. False runs proposals in LLM order
    (PUCT only, no surrogate selection terms) and skips retraining —
    the no_surrogate ablation. Dedup and archive maintenance are unaffected.
    """
    ablation_cfg = dict(config.get("ablation", {}) or {})
    explicit = _coerce_optional_bool(ablation_cfg.get("surrogate_screening_enabled"))
    return True if explicit is None else bool(explicit)


def resolve_ablation_feasibility_gate_enabled(config: Mapping[str, Any]) -> bool:
    """Whether the surrogate's predicted feasibility gates ORFS execution.

    When enabled: during batch filling, a candidate whose predicted p_feas is
    below the threshold is skipped (its reservation released) and the slot is
    refilled by a fresh proposal, so budget is not spent on likely-infeasible
    ORFS runs. Off by default (legacy behavior: every filled candidate executes);
    set `ablation.feasibility_gate_enabled: true` in a runtime config to enable it.
    """
    ablation_cfg = dict(config.get("ablation", {}) or {})
    explicit = _coerce_optional_bool(ablation_cfg.get("feasibility_gate_enabled"))
    return False if explicit is None else bool(explicit)


def resolve_ablation_feasibility_gate_min_p_feas(config: Mapping[str, Any]) -> float:
    """Skip a candidate whose predicted p_feas is below this value. Default 0.20
    (p_feas is monotone but pessimistically calibrated in the low range, so a cut
    at 0.30 over-skips genuinely-feasible candidates; 0.20 maximizes net budget
    recovery on high-failure benchmarks while staying inert on easy ones)."""
    ablation_cfg = dict(config.get("ablation", {}) or {})
    try:
        return float(ablation_cfg.get("feasibility_gate_min_p_feas", 0.20))
    except (TypeError, ValueError):
        return 0.20


def resolve_ablation_feasibility_gate_warmup_runs(config: Mapping[str, Any]) -> int:
    """Keep the gate off until this many runs have been submitted, so it does not
    act on an untrained surrogate. Default 8 (~2 batches at parallel=4)."""
    ablation_cfg = dict(config.get("ablation", {}) or {})
    try:
        return max(0, int(ablation_cfg.get("feasibility_gate_warmup_runs", 8)))
    except (TypeError, ValueError):
        return 8


def resolve_ablation_tree_policy_mode(config: Mapping[str, Any]) -> str:
    """Child-selection policy used during tree descent.

    "puct"   -> the full archive-aware PUCT tree policy (default): descend by the
                traversal score that blends the archive-aware value, frontier
                memory, occupancy bonus, and PUCT exploration term.
    "greedy" -> retain the phase-prefix tree, rollouts, proposal, and
                surrogate, but descend greedily in proposal order. No PUCT
                exploration, Q-values, archive-aware value, or frontier memory
                steer selection. Isolates the *search policy* from the tree
                *structure* (the missing midpoint between flat search and Full).
    "random" -> weakest floor: descend by a uniform random child (pure tree walk).

    Only applies when search_mode == "mcts"; flat search has no tree to descend.
    """
    ablation_cfg = dict(config.get("ablation", {}) or {})
    mode = str(ablation_cfg.get("tree_policy_mode", "puct")).strip().lower()
    return mode if mode in {"puct", "greedy", "random"} else "puct"


def resolve_ablation_archive_aware_selection_enabled(config: Mapping[str, Any]) -> bool:
    ablation_cfg = dict(config.get("ablation", {}) or {})
    explicit_enabled = _coerce_optional_bool(ablation_cfg.get("archive_aware_selection_enabled"))
    return True if explicit_enabled is None else explicit_enabled


def resolve_ablation_frontier_memory_enabled(config: Mapping[str, Any]) -> bool:
    ablation_cfg = dict(config.get("ablation", {}) or {})
    if not resolve_ablation_archive_aware_selection_enabled(config):
        return False
    explicit_enabled = _coerce_optional_bool(ablation_cfg.get("frontier_memory_enabled"))
    return True if explicit_enabled is None else explicit_enabled


def resolve_ablation_logging_context(config: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "ablation_generator_agent_enabled": resolve_ablation_generator_enabled(config),
        "ablation_archive_aware_selection_enabled": resolve_ablation_archive_aware_selection_enabled(config),
        "ablation_frontier_memory_enabled": resolve_ablation_frontier_memory_enabled(config),
        "ablation_generator_mode": resolve_ablation_generator_mode(config),
        "ablation_search_mode": resolve_ablation_search_mode(config),
        "ablation_tree_policy_mode": resolve_ablation_tree_policy_mode(config),
        "ablation_proposal_context_mode": resolve_ablation_proposal_context_mode(config),
        "ablation_retrieval_enabled": resolve_ablation_retrieval_enabled(config),
        "ablation_surrogate_candidate_selection": resolve_ablation_surrogate_candidate_selection(config),
        "ablation_proposal_context_enabled": resolve_ablation_proposal_context_enabled(config),
        "ablation_surrogate_screening_enabled": resolve_ablation_surrogate_screening_enabled(config),
        "ablation_feasibility_gate_enabled": resolve_ablation_feasibility_gate_enabled(config),
    }


def _normalize_ablation_aliases(config: Dict[str, Any]) -> Dict[str, Any]:
    ablation_cfg = dict(config.get("ablation", {}) or {})
    if not ablation_cfg:
        return config

    normalized = dict(config)
    normalized_ablation = dict(ablation_cfg)
    normalized_ablation["archive_aware_selection_enabled"] = resolve_ablation_archive_aware_selection_enabled(config)
    normalized_ablation["frontier_memory_enabled"] = resolve_ablation_frontier_memory_enabled(config)
    normalized_ablation["generator_mode"] = resolve_ablation_generator_mode(config)
    normalized_ablation["search_mode"] = resolve_ablation_search_mode(config)
    normalized_ablation["tree_policy_mode"] = resolve_ablation_tree_policy_mode(config)
    normalized_ablation["proposal_context_mode"] = resolve_ablation_proposal_context_mode(config)
    normalized_ablation["retrieval_enabled"] = resolve_ablation_retrieval_enabled(config)
    normalized_ablation["surrogate_candidate_selection"] = resolve_ablation_surrogate_candidate_selection(config)
    normalized_ablation["proposal_context_enabled"] = resolve_ablation_proposal_context_enabled(config)
    normalized_ablation["surrogate_screening_enabled"] = resolve_ablation_surrogate_screening_enabled(config)
    normalized["ablation"] = normalized_ablation
    return normalized


def default_config_path() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml"))


def load_config_layers(
    config_paths: Sequence[str],
    *,
    defaults_path: Optional[str] = None,
    include_defaults: bool = False,
) -> Dict[str, Any]:
    resolved_paths = [os.path.abspath(path) for path in config_paths if path]
    if not resolved_paths:
        raise ValueError("At least one config path is required")

    merged: Dict[str, Any] = {}
    resolved_defaults_path = os.path.abspath(defaults_path or default_config_path())

    if include_defaults:
        merged = _normalize_ablation_aliases(_normalize_selection_eval_aliases(_read_yaml(resolved_defaults_path)))

    for path in resolved_paths:
        if include_defaults and path == resolved_defaults_path:
            continue
        merged = _deep_merge_dicts(
            merged,
            _normalize_ablation_aliases(_normalize_selection_eval_aliases(_read_yaml(path))),
        )

    return _normalize_ablation_aliases(_normalize_selection_eval_aliases(merged))


def load_config(config_path: str, defaults_path: Optional[str] = None) -> Dict[str, Any]:
    resolved_config_path = os.path.abspath(config_path)
    resolved_defaults_path = os.path.abspath(defaults_path or default_config_path())
    include_defaults = resolved_config_path != resolved_defaults_path
    return load_config_layers(
        [resolved_config_path],
        defaults_path=resolved_defaults_path,
        include_defaults=include_defaults,
    )


def describe_config_stack(config_paths: Sequence[str]) -> str:
    resolved_paths = [os.path.abspath(path) for path in config_paths if path]
    return " + ".join(resolved_paths)


def resolve_config_path(requested_path: str, script_dir: str) -> str:
    if os.path.exists(requested_path):
        return requested_path
    candidate = os.path.join(script_dir, requested_path)
    if os.path.exists(candidate):
        return candidate
    fallback = os.path.join(script_dir, "..", requested_path)
    return fallback


def normalize_baseline_params(
    flow_phases: Dict[int, str],
    raw_params: Optional[Dict[Any, Any]],
) -> Dict[int, Dict[str, Any]]:
    normalized: Dict[int, Dict[str, Any]] = {idx: {} for idx in flow_phases.keys()}
    if not raw_params:
        return normalized
    for key, value in raw_params.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            continue
        if idx in normalized:
            normalized[idx] = dict(value or {})
    return normalized


def clone_phase_params(phase_params: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    return {idx: dict(params) for idx, params in phase_params.items()}


def sanitize_segment(value: Optional[str], fallback: str = "default") -> str:
    if not value:
        return fallback
    cleaned = re.sub(r"[^A-Za-z0-9_\-/]+", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.strip("/_")
    cleaned = cleaned.replace("..", "")
    return cleaned or fallback


