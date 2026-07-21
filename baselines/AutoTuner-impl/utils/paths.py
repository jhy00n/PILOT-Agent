from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Set

from utils.config import sanitize_segment

BASELINE_VARIANT = "baseline"


@dataclass(frozen=True)
class ExperimentPaths:
    """Resolved paths for a single experiment trial."""

    experiment_dir: str
    local_dir: Path
    cache_db_path: Path
    trial_num: int


def _as_path(path_like: str | Path) -> Path:
    return path_like if isinstance(path_like, Path) else Path(path_like)


def _collect_trial_numbers(prefix: str, directories: Iterable[Path]) -> Set[int]:
    """Return the set of discovered trial numbers across candidate directories."""
    pattern = re.compile(rf"^{re.escape(prefix)}_trial_(\d+)$")
    trials: Set[int] = set()
    for base_dir in directories:
        if not base_dir or not base_dir.exists():
            continue
        for child in base_dir.iterdir():
            if not child.is_dir():
                continue
            match = pattern.match(child.name)
            if match:
                trials.add(int(match.group(1)))
    return trials


def allocate_trial_paths(
    experiment_name: str,
    platform: str,
    design: str,
    flow_dir: str | Path,
    *,
    local_root: str | Path = "results",
) -> ExperimentPaths:
    """
    Allocate a new trial directory for the given experiment.

    Ensures uniqueness by scanning both the local results tree and the ORFS results
    directory under ``flow_dir`` for existing ``{experiment_name}_trial_{n}`` folders.
    """
    sanitized_name = sanitize_segment(experiment_name, "experiment")
    local_root_path = _as_path(local_root)
    flow_dir_path = _as_path(flow_dir)

    local_base = local_root_path / platform / design
    orfs_results_base = flow_dir_path / "results" / platform / design

    existing_trials = _collect_trial_numbers(sanitized_name, [local_base, orfs_results_base])
    trial_num = max(existing_trials, default=0) + 1
    experiment_dir = f"{sanitized_name}_trial_{trial_num}"

    local_dir = local_base / experiment_dir
    cache_db_path = local_dir / "phase_cache.json"

    return ExperimentPaths(
        experiment_dir=experiment_dir,
        local_dir=local_dir,
        cache_db_path=cache_db_path,
        trial_num=trial_num,
    )


def ensure_local_dirs(paths: ExperimentPaths) -> None:
    """Create the local directories needed for the provided experiment paths."""
    paths.local_dir.mkdir(parents=True, exist_ok=True)
    paths.cache_db_path.parent.mkdir(parents=True, exist_ok=True)


def format_run_variant(experiment_dir: str, run_name: str) -> str:
    """
    Format the FLOW_VARIANT path segment for ORFS runs.

    Baseline runs reuse the shared ``baseline`` directory, while optimization runs
    receive unique ``run_{id}`` subdirectories inside their experiment bucket.
    """
    if experiment_dir == BASELINE_VARIANT:
        return experiment_dir
    variant_name = run_name if str(run_name).startswith("run_") else f"run_{run_name}"
    return f"{experiment_dir}/{variant_name}"
