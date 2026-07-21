from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .prompt_templates import get_pdk_description


@dataclass(frozen=True)
class PromptContext:
    platform: str
    design: str
    objective: str
    pdk_description: str
    failure_hotspots: str
    top_runs_summary: str
    worst_runs_summary: str
    frontier_runs_summary: str
    redundant_region_summary: str
    exploration_gap_summary: str
    duplicate_rejects_summary: str
    canonicalization_summary: str
    nearest_neighbor_summary: str = ""
    excluded_params: List[Dict[str, Any]] = field(default_factory=list)


def summarize_failures(fail_counts: Mapping[str, int] | None) -> str:
    if not fail_counts:
        return "No recent failure stats available."
    sorted_counts = sorted(fail_counts.items(), key=lambda kv: kv[1], reverse=True)
    pieces = [f"{name}={count}" for name, count in sorted_counts if count > 0]
    return ", ".join(pieces) if pieces else "No failures recorded recently."


def _format_run_summary(run: Mapping[str, Any], phase_label: str, full_config: bool = False) -> str:
    score = run.get("score", "n/a")
    params = run.get("params") or run.get("parameters") or {}
    metrics = run.get("metrics", {})
    drv = metrics.get("drc", metrics.get("drv", "n/a"))
    slack = metrics.get("setup_worst_slack", metrics.get("worst_slack", "n/a"))
    view, label = _params_view(params, phase_label, full_config)
    return (
        f"score={score} | {label} params="
        f"{json.dumps(view, ensure_ascii=False)}"
        f" | DRV={drv} | slack={slack}"
    )


def _collect_full_config(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Flatten a phase-keyed config ({1: {...}, 2: {...}}) into a single
    parameter dict. Parameter names are unique across phases, so the flattened
    view is the complete 11-parameter configuration. Already-flat dicts are
    returned (string-keyed) unchanged."""
    if not isinstance(params, Mapping):
        return {}
    flat: Dict[str, Any] = {}
    nested = False
    for value in params.values():
        if isinstance(value, Mapping):
            nested = True
            break
    if not nested:
        return {str(key): value for key, value in params.items()}
    for value in params.values():
        if isinstance(value, Mapping):
            for sub_key, sub_value in value.items():
                flat[str(sub_key)] = sub_value
    return flat


def _params_view(
    params: Mapping[str, Any],
    phase_label: str,
    full_config: bool,
) -> Tuple[Mapping[str, Any], str]:
    if full_config:
        return _collect_full_config(params), "full config"
    return _phase_params_for_label(params, phase_label), f"phase {phase_label}"


def _phase_params_for_label(params: Mapping[str, Any], phase_label: str) -> Mapping[str, Any]:
    if phase_label in params and isinstance(params[phase_label], Mapping):
        return params[phase_label]
    try:
        phase_idx = int(phase_label)
    except (TypeError, ValueError):
        phase_idx = None
    if phase_idx is not None:
        if phase_idx in params and isinstance(params[phase_idx], Mapping):
            return params[phase_idx]
        phase_idx_str = str(phase_idx)
        if phase_idx_str in params and isinstance(params[phase_idx_str], Mapping):
            return params[phase_idx_str]
    return params


def _metric_excerpt(metrics: Mapping[str, Any]) -> str:
    pieces: List[str] = []
    for key in ("power", "effective_clock_period", "area"):
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            pieces.append(f"{key}={float(value):.4f}")
    return ", ".join(pieces) if pieces else "metrics=n/a"


def _delta_hv_value(run: Mapping[str, Any]) -> Optional[float]:
    value = run.get("delta_hv")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def summarize_history(
    history: Sequence[Mapping[str, Any]] | None,
    phase_label: str,
    top_n: int = 3,
    bottom_n: int = 3,
    full_config: bool = False,
) -> Tuple[str, str]:
    if not history:
        return ("None yet.", "None yet.")
    scored = [h for h in history if isinstance(h.get("score"), (int, float))]
    if not scored:
        return ("None yet.", "None yet.")
    scored.sort(key=lambda r: r.get("score", -9999), reverse=True)
    top_runs = scored[:top_n]
    worst_runs = scored[-bottom_n:] if len(scored) >= bottom_n else scored[:bottom_n]

    def fmt(runs: Sequence[Mapping[str, Any]]) -> str:
        return "\n".join(_format_run_summary(run, phase_label, full_config) for run in runs) or "None."

    return fmt(top_runs), fmt(worst_runs)


def summarize_frontier_history(
    history: Sequence[Mapping[str, Any]] | None,
    phase_label: str,
    top_n: int = 3,
    full_config: bool = False,
) -> str:
    if not history:
        return "No frontier-expanding runs yet."
    frontier = [
        run
        for run in history
        if bool(run.get("clean_feasible")) and (_delta_hv_value(run) or 0.0) > 0.0
    ]
    if not frontier:
        return "No frontier-expanding runs yet."
    frontier.sort(
        key=lambda run: (
            float(_delta_hv_value(run) or 0.0),
            float(run.get("score", float("-inf")) or float("-inf")),
        ),
        reverse=True,
    )
    lines: List[str] = []
    for run in frontier[:top_n]:
        params = run.get("params") or run.get("parameters") or {}
        view, view_label = _params_view(params, phase_label, full_config)
        metrics = run.get("metrics") if isinstance(run.get("metrics"), Mapping) else {}
        lines.append(
            " | ".join(
                [
                    f"score={run.get('score', 'n/a')}",
                    f"delta_hv={float(_delta_hv_value(run) or 0.0):.4f}",
                    f"{view_label} params={json.dumps(view, ensure_ascii=False)}",
                    _metric_excerpt(metrics),
                ]
            )
        )
    return "\n".join(lines) if lines else "No frontier-expanding runs yet."


def summarize_redundant_regions(
    history: Sequence[Mapping[str, Any]] | None,
    phase_label: str,
    limit: int = 3,
    full_config: bool = False,
) -> str:
    if not history:
        return "No repeated low-HV regions identified."
    redundant = [
        run
        for run in history
        if bool(run.get("clean_feasible"))
        and isinstance(run.get("score"), (int, float))
        and float(run.get("score") or 0.0) >= 0.0
        and (_delta_hv_value(run) or 0.0) <= 0.0
    ]
    if not redundant:
        return "No repeated low-HV regions identified."
    selected = list(reversed(redundant[-limit:]))
    lines: List[str] = []
    for run in selected:
        params = run.get("params") or run.get("parameters") or {}
        view, view_label = _params_view(params, phase_label, full_config)
        lines.append(
            " | ".join(
                [
                    f"score={run.get('score', 'n/a')}",
                    f"delta_hv={float(_delta_hv_value(run) or 0.0):.4f}",
                    f"{view_label} params={json.dumps(view, ensure_ascii=False)}",
                ]
            )
        )
    return "\n".join(lines) if lines else "No repeated low-HV regions identified."


def _config_distance(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    ranges: Mapping[str, Tuple[float, float]],
) -> float:
    """Range-normalized RMS distance over shared numeric parameters."""
    total = 0.0
    count = 0
    for key, (lo, hi) in ranges.items():
        a = left.get(key)
        b = right.get(key)
        if not isinstance(a, (int, float)) or isinstance(a, bool):
            continue
        if not isinstance(b, (int, float)) or isinstance(b, bool):
            continue
        span = max(float(hi) - float(lo), 1.0e-9)
        total += ((float(a) - float(b)) / span) ** 2
        count += 1
    if count == 0:
        return float("inf")
    return (total / count) ** 0.5


def _format_retrieval_line(run: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    config_text = json.dumps(config, ensure_ascii=False, sort_keys=True)
    clean = bool(run.get("clean_feasible"))
    metrics = run.get("metrics") if isinstance(run.get("metrics"), Mapping) else {}
    has_ppa = all(isinstance(metrics.get(k), (int, float)) for k in ("power", "effective_clock_period", "area"))
    if clean and has_ppa:
        return f"- config={config_text} -> {_metric_excerpt(metrics)} | clean-feasible"
    faulty = run.get("faulty_phase")
    if faulty is not None:
        return f"- config={config_text} -> FAILED at phase {faulty}"
    if not has_ppa:
        return f"- config={config_text} -> infeasible/incomplete (no clean PPA)"
    return f"- config={config_text} -> {_metric_excerpt(metrics)} | not clean-feasible"


def summarize_nearest_neighbors(
    history: Sequence[Mapping[str, Any]] | None,
    query_config: Mapping[str, Any] | None,
    top_n: int = 4,
    failure_n: int = 2,
) -> str:
    """Local (parameter-nearest) within-run retrieval.

    Selects the configurations closest to ``query_config`` in range-normalized
    parameter space and renders them as "config -> measured PPA / failure"
    in-context examples. A few failure cases are appended so the LLM also sees
    nearby invalid regions. Distances are normalized by the observed spread of
    each parameter across the retrieval pool, so no external bounds are needed.
    """
    if not history:
        return "No within-run measurements retrieved yet."
    query = _collect_full_config(query_config or {})
    pool: List[Tuple[Mapping[str, Any], Dict[str, Any]]] = []
    for run in history:
        config = _collect_full_config(run.get("params") or run.get("parameters") or {})
        if config:
            pool.append((run, config))
    if not pool:
        return "No within-run measurements retrieved yet."

    numeric_keys = set()
    for _, config in pool:
        for key, value in config.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric_keys.add(key)
    ranges: Dict[str, Tuple[float, float]] = {}
    for key in numeric_keys:
        values = [
            float(config[key])
            for _, config in pool
            if isinstance(config.get(key), (int, float)) and not isinstance(config.get(key), bool)
        ]
        if isinstance(query.get(key), (int, float)) and not isinstance(query.get(key), bool):
            values.append(float(query[key]))
        if values:
            ranges[key] = (min(values), max(values))

    if query:
        ordered = sorted(pool, key=lambda item: _config_distance(item[1], query, ranges))
    else:
        # No anchor yet (cold start): fall back to most recent measurements.
        ordered = list(reversed(pool))

    lines: List[str] = []
    shown_ids: set[int] = set()
    for run, config in ordered[:top_n]:
        lines.append(_format_retrieval_line(run, config))
        shown_ids.add(id(run))
    appended_failures = 0
    for run, config in ordered:
        if appended_failures >= failure_n:
            break
        if id(run) in shown_ids:
            continue
        is_failure = (run.get("faulty_phase") is not None) or not bool(run.get("clean_feasible"))
        if is_failure:
            lines.append(_format_retrieval_line(run, config))
            shown_ids.add(id(run))
            appended_failures += 1
    return "\n".join(lines) if lines else "No within-run measurements retrieved yet."


def summarize_exploration_gaps(
    history: Sequence[Mapping[str, Any]] | None,
    phase_label: str,
    full_config: bool = False,
) -> str:
    if not history:
        return "Frontier history sparse; include at least one candidate aimed at a plausible Pareto gap, not raw metric spread."
    frontier = [
        run
        for run in history
        if bool(run.get("clean_feasible")) and (_delta_hv_value(run) or 0.0) > 0.0
    ]
    if len(frontier) < 2:
        return "Frontier history sparse; include at least one candidate aimed at a plausible Pareto gap, not raw metric spread."
    points: List[Tuple[Mapping[str, Any], Dict[str, float]]] = []
    for run in frontier:
        metrics = run.get("metrics") if isinstance(run.get("metrics"), Mapping) else {}
        if all(isinstance(metrics.get(key), (int, float)) for key in ("power", "effective_clock_period", "area")):
            points.append(
                (
                    run,
                    {
                        "power": float(metrics["power"]),
                        "effective_clock_period": float(metrics["effective_clock_period"]),
                        "area": float(metrics["area"]),
                    },
                )
            )
    if len(points) < 2:
        return "Frontier history sparse; include at least one candidate aimed at a plausible Pareto gap, not raw metric spread."

    mins = {
        key: min(point[key] for _, point in points)
        for key in ("power", "effective_clock_period", "area")
    }
    maxs = {
        key: max(point[key] for _, point in points)
        for key in ("power", "effective_clock_period", "area")
    }

    def normalize(point: Mapping[str, float]) -> Dict[str, float]:
        normalized: Dict[str, float] = {}
        for key in ("power", "effective_clock_period", "area"):
            span = max(maxs[key] - mins[key], 1.0e-9)
            normalized[key] = (float(point[key]) - mins[key]) / span
        return normalized

    normalized_points = [(run, point, normalize(point)) for run, point in points]
    sparse_regions: List[Tuple[float, Dict[str, float], Mapping[str, Any]]] = []
    for idx, (run, raw_point, norm_point) in enumerate(normalized_points):
        nearest = min(
            (
                sum(
                    (float(norm_point[key]) - float(other_norm[key])) ** 2
                    for key in ("power", "effective_clock_period", "area")
                )
            ) ** 0.5
            for jdx, (_, _, other_norm) in enumerate(normalized_points)
            if jdx != idx
        )
        sparse_regions.append((nearest, raw_point, run))
    sparse_regions.sort(key=lambda item: item[0], reverse=True)

    highlighted = []
    for _, raw_point, run in sparse_regions[:2]:
        view, view_label = _params_view(
            run.get("params") or run.get("parameters") or {}, phase_label, full_config
        )
        highlighted.append(
            (
                f"near {_metric_excerpt(raw_point)}"
                f" with {view_label} params={json.dumps(view, ensure_ascii=False)}"
            )
        )
    return (
        "Prefer candidates that fill sparse Pareto neighborhoods in normalized objective space, "
        "rather than widening any single metric for its own sake. "
        f"Current sparse frontier neighborhoods: {'; '.join(highlighted)}."
    )


def summarize_duplicate_rejects(
    duplicate_rejects: Sequence[Mapping[str, Any]] | None,
    limit: int = 6,
) -> str:
    if not duplicate_rejects:
        return "No recent duplicate rejects recorded."
    lines: List[str] = []
    for item in list(duplicate_rejects)[-limit:]:
        params = item.get("params") if isinstance(item.get("params"), Mapping) else {}
        reason = str(item.get("reason", "duplicate"))
        lines.append(f"- {reason}: {json.dumps(params, ensure_ascii=False, sort_keys=True)}")
    return "\n".join(lines) if lines else "No recent duplicate rejects recorded."


def summarize_canonicalization_rules(round_digits: int) -> str:
    return (
        "Integers are rounded to the nearest valid integer and clamped to bounds. "
        f"Floats are clamped to bounds and compared after rounding to {round_digits} decimal places. "
        "Binary parameters are coerced to allowed values. "
        "Any candidate that canonicalizes to an excluded or recently rejected setting will be discarded."
    )


def build_prompt_context(
    platform: str,
    design: str,
    objective: str,
    phase_label: str,
    history: Sequence[Mapping[str, Any]] | None = None,
    fail_counts: Mapping[str, int] | None = None,
    exclusions: Sequence[Dict[str, Any]] | None = None,
    duplicate_rejects: Sequence[Mapping[str, Any]] | None = None,
    canonical_round_digits: int = 3,
    full_config: bool = False,
    retrieval_enabled: bool = False,
    query_config: Mapping[str, Any] | None = None,
) -> PromptContext:
    top_summary, worst_summary = summarize_history(history, phase_label, full_config=full_config)
    frontier_summary = summarize_frontier_history(history, phase_label, full_config=full_config)
    redundant_summary = summarize_redundant_regions(history, phase_label, full_config=full_config)
    gap_summary = summarize_exploration_gaps(history, phase_label, full_config=full_config)
    failure_text = summarize_failures(fail_counts)
    nearest_neighbor_summary = (
        summarize_nearest_neighbors(history, query_config) if retrieval_enabled else ""
    )
    return PromptContext(
        platform=platform,
        design=design,
        objective=objective,
        pdk_description=get_pdk_description(platform),
        failure_hotspots=failure_text,
        top_runs_summary=top_summary,
        worst_runs_summary=worst_summary,
        frontier_runs_summary=frontier_summary,
        redundant_region_summary=redundant_summary,
        exploration_gap_summary=gap_summary,
        duplicate_rejects_summary=summarize_duplicate_rejects(duplicate_rejects),
        canonicalization_summary=summarize_canonicalization_rules(canonical_round_digits),
        nearest_neighbor_summary=nearest_neighbor_summary,
        excluded_params=list(exclusions or [])[:10],
    )
