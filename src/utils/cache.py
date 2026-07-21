from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Dict, IO, Iterator, Mapping, Optional, Protocol, Tuple

logger = logging.getLogger(__name__)


def get_config_hash(config_dict: Optional[Mapping[str, Any]]) -> str:
    if not config_dict:
        return "empty_config"
    sorted_items = sorted(config_dict.items())
    config_str = json.dumps(sorted_items, separators=(",", ":"))
    return hashlib.sha256(config_str.encode("utf-8")).hexdigest()


def get_cumulative_hash(
    params_by_phase: Mapping[int, Mapping[str, Any]],
    up_to_phase_idx: int,
) -> str:
    cumulative_params: Dict[str, Any] = {}
    for index in range(1, up_to_phase_idx + 1):
        cumulative_params.update(params_by_phase.get(index, {}))
    return get_config_hash(cumulative_params)


class PhaseCache(Protocol):
    def get_cached_result(self, phase_api_name: str, config_hash: str) -> Optional[Dict[str, Any]]: ...
    def delete_cached_result(self, phase_api_name: str, config_hash: str) -> None: ...
    def save_result(
        self,
        phase_api_name: str,
        config_hash: str,
        result_path: str,
        metrics: Dict[str, Optional[float]],
    ) -> None: ...


class JsonPhaseCache:
    def __init__(self, db_path: str = "phase_cache.json") -> None:
        self.db_path = db_path
        if not os.path.exists(self.db_path):
            with open(self.db_path, "w") as handle:
                json.dump({}, handle)

    @contextmanager
    def _lock_and_load(self, mode: str = "r") -> Iterator[Tuple[Optional[IO[str]], Dict[str, Dict[str, object]]]]:
        handle = None
        try:
            handle = open(self.db_path, "r+")
            fcntl.flock(handle, fcntl.LOCK_EX if mode == "w" else fcntl.LOCK_SH)
            try:
                content = json.load(handle)
            except json.JSONDecodeError:
                content = {}
            yield handle, content
        except IOError as exc:
            logger.error("File lock/io error for %s: %s", self.db_path, exc)
            yield None, {}
        finally:
            if handle:
                fcntl.flock(handle, fcntl.LOCK_UN)
                handle.close()

    def get_cached_result(self, phase_api_name: str, config_hash: str) -> Optional[Dict[str, object]]:
        key = f"{phase_api_name}::{config_hash}"
        with self._lock_and_load("r") as (_, data):
            if data and key in data:
                return data[key]
        return None

    def delete_cached_result(self, phase_api_name: str, config_hash: str) -> None:
        key = f"{phase_api_name}::{config_hash}"
        with self._lock_and_load("w") as (handle, data):
            if handle is None:
                return
            if key not in data:
                return
            del data[key]
            handle.seek(0)
            handle.truncate()
            json.dump(data, handle, indent=2)

    def save_result(
        self,
        phase_api_name: str,
        config_hash: str,
        result_path: str,
        metrics: Dict[str, Optional[float]],
    ) -> None:
        key = f"{phase_api_name}::{config_hash}"
        entry: Dict[str, object] = {
            "result_path": result_path,
            "metrics": metrics,
            "timestamp": time.time(),
        }
        with self._lock_and_load("w") as (handle, data):
            if handle is None:
                return
            data[key] = entry
            handle.seek(0)
            handle.truncate()
            json.dump(data, handle, indent=2)


class NoOpPhaseCache:
    def get_cached_result(self, phase_api_name: str, config_hash: str) -> Optional[Dict[str, Any]]:
        return None

    def delete_cached_result(self, phase_api_name: str, config_hash: str) -> None:
        return None

    def save_result(
        self,
        phase_api_name: str,
        config_hash: str,
        result_path: str,
        metrics: Dict[str, Optional[float]],
    ) -> None:
        return
