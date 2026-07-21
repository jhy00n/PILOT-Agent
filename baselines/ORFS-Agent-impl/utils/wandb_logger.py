from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger(__name__)


def _import_wandb_package() -> Any:
    return importlib.import_module("wandb")


class WandbLogger:
    def __init__(
        self,
        *,
        enabled: bool = True,
        project: str = "pilot-agent",
        entity: Optional[str] = None,
        run_dir: str = "results/wandb",
        run_name: Optional[str] = None,
        config: Optional[Mapping[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ) -> None:
        self.enabled = enabled
        self.project = project
        self.entity = entity
        self.run_dir = run_dir
        self.run_name = run_name
        self.config = dict(config or {})
        self.tags = list(tags or [])
        self._wandb: Any = None
        self._run: Any = None

    @property
    def active(self) -> bool:
        return self._run is not None

    def start(self) -> None:
        if not self.enabled:
            return
        try:
            wandb = _import_wandb_package()
            Path(self.run_dir).mkdir(parents=True, exist_ok=True)

            mode = os.getenv("WANDB_MODE")
            if not mode and not os.getenv("WANDB_API_KEY"):
                mode = "offline"

            init_kwargs: Dict[str, Any] = {
                "project": self.project,
                "dir": self.run_dir,
                "config": self.config,
                "name": self.run_name,
                "tags": self.tags or None,
            }
            if self.entity:
                init_kwargs["entity"] = self.entity
            if mode:
                init_kwargs["mode"] = mode

            self._wandb = wandb
            self._run = wandb.init(**init_kwargs)
        except Exception as exc:
            logger.warning("Failed to initialize W&B logging. Continuing without it: %s", exc)
            self._wandb = None
            self._run = None

    def log_iteration(
        self,
        record: Mapping[str, Any],
        best_score_so_far: Optional[float],
        *,
        score: Optional[float] = None,
        metrics: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not self.active:
            return
        payload = dict(record)
        if best_score_so_far is not None:
            payload["best_score_so_far"] = best_score_so_far
        if score is not None:
            payload["logged_score"] = score
        if metrics:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    payload[f"metric/{key}"] = value
        try:
            self._wandb.log(payload)
        except Exception as exc:
            logger.warning("Failed to log W&B iteration payload: %s", exc)

    def log_batch(
        self,
        *,
        batch_idx: int,
        batch_metrics: Mapping[str, Any],
        failure_hist: Optional[Mapping[str, int]] = None,
    ) -> None:
        if not self.active:
            return
        payload = {"batch_idx": batch_idx}
        payload.update(dict(batch_metrics))
        if failure_hist:
            for key, value in failure_hist.items():
                payload[f"failures/{key}"] = value
        try:
            self._wandb.log(payload)
        except Exception as exc:
            logger.warning("Failed to log W&B batch payload: %s", exc)

    def log_summary(self, summary: Mapping[str, Any]) -> None:
        if not self.active:
            return
        try:
            for key, value in summary.items():
                self._run.summary[key] = value
        except Exception as exc:
            logger.warning("Failed to write W&B summary: %s", exc)

    def finish(self) -> None:
        if not self.active:
            return
        try:
            self._wandb.finish()
        except Exception as exc:
            logger.warning("Failed to finish W&B run cleanly: %s", exc)
        finally:
            self._run = None
            self._wandb = None
