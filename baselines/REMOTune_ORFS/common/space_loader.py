"""Shared search-space loader.

Reads a PILOT-Agent benchmark config (layered over ``default.yaml``) and exposes
the *exact same* 11-parameter search space that PILOT-Agent tunes, so that the
REMOTune / MOTPE / PTPT baselines search over an identical space.

This module deliberately depends on nothing from PILOT's ``src`` package: it is
imported inside the REMOTune process, whose ``utils`` package (``opt/utils``)
collides by name with PILOT's ``src/utils``. We therefore parse YAML directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import yaml


def _read_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as handle:
        return yaml.safe_load(handle) or {}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass
class SearchSpace:
    platform: str
    design: str
    flow_dir: str
    base_sdc_file: str
    # Flat, ordered parameter description (matches PILOT tunable set)
    names: List[str] = field(default_factory=list)
    types: List[str] = field(default_factory=list)          # "int" | "float" (binary -> int)
    ranges: List[List[float]] = field(default_factory=list)  # [min, max]
    name_to_phase: Dict[str, int] = field(default_factory=dict)
    flow_phases: Dict[int, str] = field(default_factory=dict)
    baseline_by_phase: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    baseline_flat: Dict[str, Any] = field(default_factory=dict)
    config_path: str = ""
    default_path: str = ""

    @property
    def n_dims(self) -> int:
        return len(self.names)


def load_search_space(
    benchmark_config_path: str,
    default_config_path: str,
    *,
    flow_dir_override: str | None = None,
) -> SearchSpace:
    """Load and merge benchmark config over default.yaml, extract the space."""
    default_cfg = _read_yaml(default_config_path)
    bench_cfg = _read_yaml(benchmark_config_path)
    cfg = _deep_merge(default_cfg, bench_cfg)

    platform = str(cfg.get("platform", ""))
    design = str(cfg.get("design", ""))
    flow_dir = str(flow_dir_override or cfg.get("flow_dir", ""))
    base_sdc_file = str(cfg.get("base_sdc_file", "") or "")

    # flow_phases: {idx: name}
    raw_phases = cfg.get("flow_phases", {}) or {}
    flow_phases: Dict[int, str] = {}
    for k, v in raw_phases.items():
        try:
            flow_phases[int(k)] = str(v)
        except (TypeError, ValueError):
            continue
    name_to_idx_phase = {name: idx for idx, name in flow_phases.items()}

    # parameters: keyed by phase NAME -> {PARAM: {type,min,max|values}}
    params_block = cfg.get("parameters", {}) or {}
    names: List[str] = []
    types: List[str] = []
    ranges: List[List[float]] = []
    name_to_phase: Dict[str, int] = {}

    # Preserve phase order (synth, floorplan, ...) then declaration order.
    ordered_phase_names = [flow_phases[i] for i in sorted(flow_phases)] if flow_phases else list(params_block.keys())
    for phase_name in ordered_phase_names:
        phase_params = params_block.get(phase_name, {}) or {}
        phase_idx = name_to_idx_phase.get(phase_name)
        for pname, spec in phase_params.items():
            spec = spec or {}
            ptype = str(spec.get("type", "float")).lower()
            if ptype == "binary":
                values = spec.get("values", [0, 1])
                lo, hi = float(min(values)), float(max(values))
                enc_type = "int"
            elif ptype == "int":
                lo, hi = float(spec["min"]), float(spec["max"])
                enc_type = "int"
            elif ptype == "float":
                lo, hi = float(spec["min"]), float(spec["max"])
                enc_type = "float"
            else:
                raise ValueError(f"Unsupported param type '{ptype}' for {pname}")
            names.append(pname)
            types.append(enc_type)
            ranges.append([lo, hi])
            if phase_idx is not None:
                name_to_phase[pname] = phase_idx

    # baseline_parameters: keyed by phase INDEX
    raw_baseline = cfg.get("baseline_parameters", {}) or {}
    baseline_by_phase: Dict[int, Dict[str, Any]] = {idx: {} for idx in flow_phases}
    baseline_flat: Dict[str, Any] = {}
    for k, v in raw_baseline.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        phase_map = dict(v or {})
        baseline_by_phase[idx] = phase_map
        baseline_flat.update(phase_map)

    return SearchSpace(
        platform=platform,
        design=design,
        flow_dir=flow_dir,
        base_sdc_file=base_sdc_file,
        names=names,
        types=types,
        ranges=ranges,
        name_to_phase=name_to_phase,
        flow_phases=flow_phases,
        baseline_by_phase=baseline_by_phase,
        baseline_flat=baseline_flat,
        config_path=os.path.abspath(benchmark_config_path),
        default_path=os.path.abspath(default_config_path),
    )


def flat_to_params_by_phase(space: SearchSpace, flat_config: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Map a flat {NAME: value} config to {phase_idx: {NAME: value}}, starting
    from the benchmark baseline so any non-tuned parameter keeps its baseline
    value (mirrors PILOT's ``_assemble_full_params_from_overrides``)."""
    by_phase: Dict[int, Dict[str, Any]] = {idx: dict(p) for idx, p in space.baseline_by_phase.items()}
    for name, value in flat_config.items():
        idx = space.name_to_phase.get(name)
        if idx is None:
            continue
        by_phase.setdefault(idx, {})[name] = value
    return by_phase
