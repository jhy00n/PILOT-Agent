from __future__ import annotations

import os
import re
import yaml
from typing import Any, Dict, Optional


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as handle:
        return yaml.safe_load(handle)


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


def slugify_objective(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "objective"
