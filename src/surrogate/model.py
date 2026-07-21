from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from surrogate.backends import BaseSurrogateBackend, GPSurrogateBackend, RandomForestSurrogateBackend
from utils.tracing import drop_self, weave


def _predict_output(result: Dict[str, Any]) -> Dict[str, Any]:
    compact = dict(result)
    if "samples" in compact and isinstance(compact["samples"], list):
        compact["samples"] = compact["samples"][:3]
    for key in ("success_samples", "clean_samples", "feasible_samples"):
        if key in compact and isinstance(compact[key], list):
            compact[key] = compact[key][:8]
    return compact




def _resolve_backend_config(config: Mapping[str, Any] | None) -> Dict[str, Any]:
    runtime = dict(config or {})
    surrogate_cfg = dict(runtime.get("surrogate", {}) or {})
    triage_cfg = dict(runtime.get("triage", {}) or {})
    selection_eval_cfg = dict(runtime.get("selection_eval", {}) or {})
    merged_eval_cfg = dict(triage_cfg)
    merged_eval_cfg.update(selection_eval_cfg)
    merged = dict(surrogate_cfg)
    # Reuse the existing posterior_samples knob unless the surrogate section overrides it.
    if "posterior_samples" not in merged and "posterior_samples" in merged_eval_cfg:
        merged["posterior_samples"] = merged_eval_cfg["posterior_samples"]
    return merged


def _build_backend(config: Mapping[str, Any] | None) -> BaseSurrogateBackend:
    backend_cfg = _resolve_backend_config(config)
    backend_name = str(backend_cfg.get("backend", "rf_heuristic")).strip().lower()
    if backend_name in {"gp", "gp_posterior"}:
        return GPSurrogateBackend(config=backend_cfg)
    return RandomForestSurrogateBackend(config=backend_cfg)


class SurrogateModel:
    """
    Surrogate facade with pluggable objective posterior backends.

    The public API intentionally stays stable so the runtime can switch
    between RF heuristic samples and GP posterior samples by config.
    """

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.backend = _build_backend(config)

    @weave.op(name="surrogate.add_observation", postprocess_inputs=drop_self)
    def add_observation(
        self,
        config: Dict[int, Dict[str, float]],
        metrics: Mapping[str, Any] | None,
        *,
        success: bool,
        clean: bool,
        archive_entered: bool | None = None,
        delta_hv: float | None = None,
    ) -> None:
        self.backend.add_observation(
            config,
            metrics,
            success=success,
            clean=clean,
            archive_entered=archive_entered,
            delta_hv=delta_hv,
        )

    @weave.op(name="surrogate.add_data", postprocess_inputs=drop_self)
    def add_data(self, config: Dict[int, Dict[str, float]], metrics: Dict[str, Optional[float]]) -> None:
        self.backend.add_data(config, metrics)

    @weave.op(name="surrogate.train", postprocess_inputs=drop_self)
    def retrain(self) -> None:
        self.backend.retrain()

    @weave.op(
        name="surrogate.predict_full",
        postprocess_inputs=drop_self,
        postprocess_output=_predict_output,
    )
    def predict_full(self, config: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        return self.backend.predict_full(config)

    @weave.op(name="surrogate.predict", postprocess_inputs=drop_self, postprocess_output=drop_self)
    def predict(self, config: Dict[int, Dict[str, float]]) -> Tuple[Optional[Dict[str, float]], float]:
        pred = self.predict_full(config)
        mu = pred["mu_obj"]
        sigma = pred["sigma_obj"]
        metrics = {
            "power": float(mu[0]),
            "effective_clock_period": float(mu[1]),
            "timing": float(mu[1]),
            "area": float(mu[2]),
        }
        uncertainty = float(np.mean(np.abs(np.asarray(sigma, dtype=float))))
        return metrics, uncertainty
