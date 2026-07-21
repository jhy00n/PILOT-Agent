from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from llm.agglomfuncs import create_quality_scores, select_points
from llm.client import BenchmarkLLMClient
from llm.inspectfuncs import inspect_data_distribution, inspect_data_structure
from llm.modelfuncs import create_model, latin_hypercube
from search.objectives import ObjectiveProfile, calculate_score
from utils.config import clone_phase_params

logger = logging.getLogger(__name__)


@dataclass
class ProposedCandidate:
    params_by_phase: Dict[int, Dict[str, Any]]
    source: str
    rationale: str
    prompt_hash: Optional[str] = None


class ORFSBenchmarkPolicy:
    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        flow_phases: Mapping[int, str],
        baseline_params: Dict[int, Dict[str, Any]],
        objective_profile: ObjectiveProfile,
        model: str,
        temperature: float,
        seed: int,
        event_logger: Any = None,
    ) -> None:
        self.config = dict(config)
        self.flow_phases = dict(flow_phases)
        self.baseline_params = clone_phase_params(baseline_params)
        self.objective_profile = objective_profile
        self.rng = random.Random(seed)
        self.llm = BenchmarkLLMClient(
            model=model,
            temperature=temperature,
            event_logger=event_logger,
            llm_config=self.config.get("llm", {}) or None,
        )
        self.search_space = self._build_search_space()
        self.parameter_order = self._build_parameter_order()

    def _build_search_space(self) -> Dict[int, Dict[str, Dict[str, Any]]]:
        configured = self.config.get("parameters", {}) or {}
        by_phase: Dict[int, Dict[str, Dict[str, Any]]] = {}
        for phase_idx, phase_name in self.flow_phases.items():
            phase_space = configured.get(phase_name, {}) or {}
            by_phase[phase_idx] = {str(name): dict(spec) for name, spec in phase_space.items()}
        return by_phase

    def _build_parameter_order(self) -> List[Tuple[int, str, Dict[str, Any]]]:
        ordered: List[Tuple[int, str, Dict[str, Any]]] = []
        for phase_idx in sorted(self.search_space):
            phase_space = self.search_space[phase_idx]
            for name in sorted(phase_space):
                ordered.append((phase_idx, name, dict(phase_space[name])))
        return ordered

    def propose_candidates(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        if batch_size <= 0:
            return []

        llm_candidates = self._propose_with_llm(iter_idx=iter_idx, batch_size=batch_size, history=history)
        if len(llm_candidates) >= batch_size:
            return llm_candidates[:batch_size]

        fallback_candidates = self._sample_candidates(batch_size=batch_size, history=history)
        return self._dedupe_candidates([*llm_candidates, *fallback_candidates])[:batch_size]

    def _propose_with_native_orfs_stages(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        if not self.parameter_order:
            return []

        X, real_scores, surrogate_scores, dataset_summary = self._build_native_training_dataset(history)
        if X.size == 0 or real_scores.size == 0:
            return []

        inspect_config, inspect_hash, inspect_used_llm = self._run_native_stage(
            stage="inspect",
            iter_idx=iter_idx,
            payload={
                "training_summary": dataset_summary,
                "history_summary": self._history_summary(history),
                "search_space": self.search_space,
            },
            defaults={"n_clusters": 5, "correlation_threshold": 0.5},
        )
        inspection_results = self._run_native_inspection(
            X=X,
            y=real_scores,
            y_surrogate=surrogate_scores,
            inspect_config=inspect_config,
        )

        model_config, model_hash, model_used_llm = self._run_native_stage(
            stage="model",
            iter_idx=iter_idx,
            payload={
                "training_summary": dataset_summary,
                "inspection_config": inspect_config,
                "inspection_results": inspection_results,
            },
            defaults={
                "kernel_type": "matern",
                "preprocessing": "robust",
                "acquisition": "ei",
                "surrogate_weight": 0.8,
            },
        )
        effective_model_config = self._resolve_native_model_config(
            model_config=model_config,
            inspection_results=inspection_results,
        )
        model_targets = self._resolve_native_model_targets(
            real_scores=real_scores,
            surrogate_scores=surrogate_scores,
            surrogate_weight=effective_model_config["surrogate_weight"],
        )

        selection_config, selection_hash, selection_used_llm = self._run_native_stage(
            stage="agglomerate",
            iter_idx=iter_idx,
            payload={
                "training_summary": dataset_summary,
                "inspection_config": inspect_config,
                "inspection_results": inspection_results,
                "model_config": effective_model_config,
                "model_target_summary": {
                    "best_score": float(np.max(model_targets)),
                    "mean_score": float(np.mean(model_targets)),
                },
                "history_summary": self._history_summary(history),
            },
            defaults={
                "method": "hybrid",
                "quality_weight": 0.7,
                "uncertainty_bonus": 0.2,
            },
        )

        selected_vectors = self._generate_native_candidate_vectors(
            X=X,
            y=model_targets,
            batch_size=batch_size,
            selection_config=selection_config,
            model_config=effective_model_config,
        )
        if selected_vectors.size == 0:
            return []

        used_llm = inspect_used_llm or model_used_llm or selection_used_llm
        prompt_hash = hashlib.sha256(
            json.dumps(
                {
                    "inspect": {"config": inspect_config, "hash": inspect_hash},
                    "model": {"config": effective_model_config, "hash": model_hash},
                    "selection": {"config": selection_config, "hash": selection_hash},
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        history_digests = self._history_param_digests(history)
        sanitized: List[ProposedCandidate] = []
        for vector in selected_vectors:
            params_by_phase = self._params_from_vector(vector)
            if params_by_phase is None:
                continue
            digest = self._params_digest(params_by_phase)
            if digest in history_digests:
                continue
            sanitized.append(
                ProposedCandidate(
                    params_by_phase=params_by_phase,
                    source="llm_orfs_staged" if used_llm else "orfs_staged_defaults",
                    rationale=(
                        f"native_orfs staged selection "
                        f"(kernel={effective_model_config['kernel_type']}, "
                        f"method={selection_config['method']})"
                    ),
                    prompt_hash=prompt_hash,
                )
            )

        return self._dedupe_candidates(sanitized)

    def _build_native_training_dataset(
        self,
        history: Sequence[Mapping[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        X_rows: List[np.ndarray] = []
        real_rows: List[float] = []
        surrogate_rows: List[float] = []

        for record in history:
            if record.get("status") != "success":
                continue
            if record.get("raw_objective") is None:
                continue
            params_by_phase = self._coerce_phase_params(record.get("params_by_phase"))
            vector = self._vectorize_params(params_by_phase)
            if vector is None:
                continue
            score = record.get("score")
            if score is None:
                continue
            try:
                y_value = float(score)
            except (TypeError, ValueError):
                continue
            X_rows.append(vector)
            real_rows.append(y_value)
            surrogate_rows.append(self._surrogate_score_from_record(record))

        if not X_rows:
            baseline_vector = self._vectorize_params(self.baseline_params)
            if baseline_vector is None:
                return (
                    np.empty((0, 0), dtype=float),
                    np.empty((0,), dtype=float),
                    np.empty((0,), dtype=float),
                    {},
                )
            X_rows.append(baseline_vector)
            real_rows.append(0.0)
            surrogate_rows.append(float("nan"))

        X = np.vstack(X_rows).astype(float)
        real_scores = np.array(real_rows, dtype=float)
        surrogate_scores = np.array(surrogate_rows, dtype=float)

        summary = {
            "n_samples": int(len(real_scores)),
            "n_dimensions": int(X.shape[1]),
            "best_score": float(np.max(real_scores)),
            "worst_score": float(np.min(real_scores)),
            "mean_score": float(np.mean(real_scores)),
            "surrogate_count": int(np.isfinite(surrogate_scores).sum()),
        }
        overlap = np.isfinite(real_scores) & np.isfinite(surrogate_scores)
        if int(overlap.sum()) >= 2:
            corr = np.corrcoef(real_scores[overlap], surrogate_scores[overlap])[0, 1]
            if np.isfinite(corr):
                summary["real_surrogate_correlation"] = float(corr)
        return X, real_scores, surrogate_scores, summary

    def _run_native_inspection(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        y_surrogate: np.ndarray,
        inspect_config: Mapping[str, Any],
    ) -> Dict[str, Any]:
        if X.size == 0 or y.size == 0:
            return {}

        config = {
            "n_clusters": int(inspect_config.get("n_clusters", 5)),
            "correlation_threshold": float(inspect_config.get("correlation_threshold", 0.5)),
        }
        results: Dict[str, Any] = {}
        try:
            surrogate_input = None
            if y_surrogate.size and np.isfinite(y_surrogate).any():
                surrogate_input = y_surrogate
            results["distribution_analysis"] = inspect_data_distribution(X, y, surrogate_input)
        except Exception as exc:
            logger.warning("native_orfs distribution inspection failed: %s", exc)
            results["distribution_analysis"] = {"error": str(exc)}
        try:
            results["structure_analysis"] = inspect_data_structure(X, y, config)
        except Exception as exc:
            logger.warning("native_orfs structure inspection failed: %s", exc)
            results["structure_analysis"] = {"error": str(exc)}
        return results

    def _resolve_native_model_config(
        self,
        *,
        model_config: Mapping[str, Any],
        inspection_results: Mapping[str, Any],
    ) -> Dict[str, Any]:
        structure = inspection_results.get("structure_analysis") or {}
        recommendations = {}
        if isinstance(structure, Mapping):
            recommendations = structure.get("model_recommendations") or {}
            if not isinstance(recommendations, Mapping):
                recommendations = {}

        return {
            "kernel_type": str(
                model_config.get("kernel_type")
                or recommendations.get("kernel_type")
                or "matern"
            ),
            "preprocessing": str(model_config.get("preprocessing") or "robust"),
            "acquisition": str(model_config.get("acquisition") or "ei"),
            "surrogate_weight": float(model_config.get("surrogate_weight", 0.8)),
        }

    def _generate_native_candidate_vectors(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        selection_config: Mapping[str, Any],
        model_config: Mapping[str, Any],
    ) -> np.ndarray:
        n_dims = len(self.parameter_order)
        if n_dims == 0:
            return np.empty((0, 0), dtype=float)

        n_candidates = max(batch_size * 12, n_dims * 6, 32)
        unit_samples = latin_hypercube(n_candidates, n_dims)
        candidate_matrix = self._scale_lhs_samples(unit_samples)

        kernel_type = str(model_config.get("kernel_type", "matern"))
        model = create_model(X, y, kernel_type=kernel_type)
        prediction_input = candidate_matrix
        if len(y) >= 2 and hasattr(model, "scaler_"):
            try:
                prediction_input = model.scaler_.transform(candidate_matrix)
            except Exception as exc:
                logger.warning("native_orfs scaler transform failed, using raw candidates: %s", exc)

        try:
            predictions, uncertainties = model.predict(prediction_input, return_std=True)
        except Exception as exc:
            logger.warning("native_orfs model prediction failed: %s", exc)
            return np.empty((0, n_dims), dtype=float)

        quality_scores = self._safe_quality_scores(
            X=candidate_matrix,
            y=y,
            predictions=np.asarray(predictions, dtype=float),
            uncertainties=np.asarray(uncertainties, dtype=float),
        )

        requested = min(len(candidate_matrix), max(batch_size * 3, batch_size))
        try:
            selected_indices = select_points(
                candidate_matrix,
                quality_scores,
                method=str(selection_config.get("method", "hybrid")),
                n_points=requested,
                config={
                    "quality_weight": float(selection_config.get("quality_weight", 0.7)),
                    "uncertainty_bonus": float(selection_config.get("uncertainty_bonus", 0.2)),
                },
            )
        except Exception as exc:
            logger.warning("native_orfs point selection failed, falling back to top-quality ranking: %s", exc)
            selected_indices = np.argsort(quality_scores)[::-1][:requested]

        ordered_indices = sorted(
            {int(index) for index in np.asarray(selected_indices).tolist()},
            key=lambda index: float(quality_scores[index]),
            reverse=True,
        )
        if not ordered_indices:
            return np.empty((0, n_dims), dtype=float)
        return candidate_matrix[ordered_indices]

    def _resolve_native_model_targets(
        self,
        *,
        real_scores: np.ndarray,
        surrogate_scores: np.ndarray,
        surrogate_weight: float,
    ) -> np.ndarray:
        if not surrogate_scores.size:
            return real_scores
        weight = max(0.0, min(1.0, float(surrogate_weight)))
        combined = np.array(real_scores, dtype=float)
        valid = np.isfinite(surrogate_scores)
        combined[valid] = ((1.0 - weight) * real_scores[valid]) + (weight * surrogate_scores[valid])
        return combined

    def _run_native_stage(
        self,
        *,
        stage: str,
        iter_idx: int,
        payload: Mapping[str, Any],
        defaults: Mapping[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[str], bool]:
        stage_payload = self._json_ready(
            self._native_stage_payload(stage=stage, payload=payload, defaults=defaults)
        )
        messages = [
            {"role": "system", "content": self._native_stage_system_prompt(stage)},
            {
                "role": "user",
                "content": json.dumps(
                    stage_payload,
                    indent=2,
                ),
            },
        ]
        prompt_hash = hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()
        response = self.llm.call_tool(
            messages=messages,
            tool=self._native_stage_tool(stage),
            iter_idx=iter_idx,
        )
        if not isinstance(response, dict):
            response = self.llm.call_json(messages=messages, iter_idx=iter_idx)
        if not isinstance(response, dict):
            return dict(defaults), prompt_hash, False
        normalized = self._normalize_stage_response(stage=stage, response=response, defaults=defaults)
        return normalized, prompt_hash, True

    def _native_stage_system_prompt(self, stage: str) -> str:
        return (
            "You are ORFS-Agent operating in benchmark mode with a staged inspect/model/agglomerate "
            f"workflow. Current stage: {stage}. Return JSON only and choose conservative structured "
            "configuration values that can be executed directly."
        )

    def _native_stage_tool(self, stage: str) -> Dict[str, Any]:
        if stage == "inspect":
            return {
                "type": "function",
                "function": {
                    "name": "configure_inspection",
                    "description": "Configure ORFS-style inspection analysis parameters.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "n_clusters": {"type": "integer", "minimum": 2, "maximum": 10},
                            "correlation_threshold": {"type": "number", "minimum": 0.1, "maximum": 0.95},
                        },
                        "required": ["n_clusters", "correlation_threshold"],
                    },
                },
            }
        if stage == "model":
            return {
                "type": "function",
                "function": {
                    "name": "configure_model",
                    "description": "Configure ORFS-style surrogate modeling parameters.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "kernel_type": {
                                "type": "string",
                                "enum": ["rbf", "matern", "rational", "composite"],
                            },
                            "preprocessing": {
                                "type": "string",
                                "enum": ["standard", "robust", "none"],
                            },
                            "acquisition": {
                                "type": "string",
                                "enum": ["ei", "ucb", "pi", "augmented_ei"],
                            },
                            "surrogate_weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                        "required": ["kernel_type", "preprocessing", "acquisition", "surrogate_weight"],
                    },
                },
            }
        return {
            "type": "function",
            "function": {
                "name": "configure_selection",
                "description": "Configure ORFS-style point selection parameters.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "method": {
                            "type": "string",
                            "enum": ["entropy", "kmeans", "hybrid", "graph"],
                        },
                        "quality_weight": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "uncertainty_bonus": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    },
                    "required": ["method", "quality_weight", "uncertainty_bonus"],
                },
            },
        }

    def _native_stage_payload(
        self,
        *,
        stage: str,
        payload: Mapping[str, Any],
        defaults: Mapping[str, Any],
    ) -> Dict[str, Any]:
        output_schemas = {
            "inspect": {
                "n_clusters": "integer in [2, 10]",
                "correlation_threshold": "float in [0.1, 0.95]",
            },
            "model": {
                "kernel_type": "one of ['rbf', 'matern', 'rational', 'composite']",
                "preprocessing": "one of ['standard', 'robust', 'none']",
                "acquisition": "one of ['ei', 'ucb', 'pi', 'augmented_ei']",
                "surrogate_weight": "float in [0.0, 1.0]",
            },
            "agglomerate": {
                "method": "one of ['entropy', 'kmeans', 'hybrid', 'graph']",
                "quality_weight": "float in [0.0, 1.0]",
                "uncertainty_bonus": "float in [0.0, 1.0]",
            },
        }
        return {
            "stage": stage,
            "goal_directive": self._goal_directive(),
            "baseline_parameters": self.baseline_params,
            "search_space": self.search_space,
            "defaults": dict(defaults),
            "expected_output": output_schemas[stage],
            "context": dict(payload),
        }

    def _json_ready(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(key): self._json_ready(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._json_ready(item) for item in value]
        if isinstance(value, set):
            return [self._json_ready(item) for item in sorted(value, key=str)]
        if isinstance(value, np.ndarray):
            return self._json_ready(value.tolist())
        if isinstance(value, np.generic):
            return self._json_ready(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    def _normalize_stage_response(
        self,
        *,
        stage: str,
        response: Mapping[str, Any],
        defaults: Mapping[str, Any],
    ) -> Dict[str, Any]:
        raw = response.get(stage)
        if isinstance(raw, Mapping):
            candidate = dict(raw)
        else:
            candidate = dict(response)

        if stage == "inspect":
            return {
                "n_clusters": self._bounded_int(candidate.get("n_clusters"), defaults["n_clusters"], 2, 10),
                "correlation_threshold": self._bounded_float(
                    candidate.get("correlation_threshold"),
                    defaults["correlation_threshold"],
                    0.1,
                    0.95,
                ),
            }
        if stage == "model":
            kernel_type = str(candidate.get("kernel_type", defaults["kernel_type"]))
            if kernel_type not in {"rbf", "matern", "rational", "composite"}:
                kernel_type = str(defaults["kernel_type"])
            preprocessing = str(candidate.get("preprocessing", defaults["preprocessing"]))
            if preprocessing not in {"standard", "robust", "none"}:
                preprocessing = str(defaults["preprocessing"])
            acquisition = str(candidate.get("acquisition", defaults["acquisition"]))
            if acquisition not in {"ei", "ucb", "pi", "augmented_ei"}:
                acquisition = str(defaults["acquisition"])
            return {
                "kernel_type": kernel_type,
                "preprocessing": preprocessing,
                "acquisition": acquisition,
                "surrogate_weight": self._bounded_float(
                    candidate.get("surrogate_weight"),
                    defaults["surrogate_weight"],
                    0.0,
                    1.0,
                ),
            }

        method = str(candidate.get("method", defaults["method"]))
        if method not in {"entropy", "kmeans", "hybrid", "graph"}:
            method = str(defaults["method"])
        return {
            "method": method,
            "quality_weight": self._bounded_float(
                candidate.get("quality_weight"),
                defaults["quality_weight"],
                0.0,
                1.0,
            ),
            "uncertainty_bonus": self._bounded_float(
                candidate.get("uncertainty_bonus"),
                defaults["uncertainty_bonus"],
                0.0,
                1.0,
            ),
        }

    def _scale_lhs_samples(self, unit_samples: np.ndarray) -> np.ndarray:
        scaled = np.zeros_like(unit_samples, dtype=float)
        for column, (_, _, spec) in enumerate(self.parameter_order):
            for row, unit_value in enumerate(unit_samples[:, column]):
                scaled[row, column] = float(self._denormalize_lhs_value(float(unit_value), spec))
        return scaled

    def _denormalize_lhs_value(self, unit_value: float, spec: Mapping[str, Any]) -> Any:
        clipped = max(0.0, min(0.999999, unit_value))
        values = spec.get("values")
        kind = str(spec.get("type", "float"))
        if values:
            options = [self._normalize_scalar(item, kind) for item in values]
            if not options:
                return 0.0
            index = min(int(clipped * len(options)), len(options) - 1)
            return options[index]
        if kind == "binary":
            return 1 if clipped >= 0.5 else 0
        if kind == "int":
            low = int(spec.get("min", 0))
            high = int(spec.get("max", low))
            return max(low, min(high, int(round(low + clipped * (high - low)))))
        low = float(spec.get("min", 0.0))
        high = float(spec.get("max", low))
        return round(low + clipped * (high - low), 4)

    def _bounded_int(self, value: Any, default: Any, low: int, high: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = int(default)
        return max(low, min(high, parsed))

    def _bounded_float(self, value: Any, default: Any, low: float, high: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            parsed = float(default)
        return max(low, min(high, parsed))

    def _vectorize_params(self, params_by_phase: Mapping[int, Mapping[str, Any]]) -> Optional[np.ndarray]:
        normalized = self._coerce_phase_params(params_by_phase)
        values: List[float] = []
        for phase_idx, name, spec in self.parameter_order:
            phase_params = normalized.get(phase_idx, {})
            raw_value = phase_params.get(name, self.baseline_params.get(phase_idx, {}).get(name))
            coerced = self._coerce_value(raw_value, spec)
            if coerced is None:
                baseline_value = self._coerce_value(self.baseline_params.get(phase_idx, {}).get(name), spec)
                if baseline_value is None:
                    return None
                coerced = baseline_value
            values.append(float(coerced))
        return np.array(values, dtype=float)

    def _surrogate_score_from_record(self, record: Mapping[str, Any]) -> float:
        metrics = record.get("metrics") or {}
        if not isinstance(metrics, Mapping):
            return float("nan")
        surrogate_metrics = self._surrogate_metrics_from_metrics(metrics)
        if surrogate_metrics is None:
            return float("nan")
        score = calculate_score(dict(surrogate_metrics), self.objective_profile)
        if np.isfinite(score):
            return float(score)
        return float("nan")

    def _surrogate_metrics_from_metrics(
        self,
        metrics: Mapping[str, Any],
    ) -> Optional[Dict[str, float]]:
        power = self._first_present(metrics, "cts_power", "grt_power", "place_power", "synth_power")
        timing = self._first_present(
            metrics,
            "cts_effective_clock_period",
            "grt_effective_clock_period",
            "place_effective_clock_period",
        )
        area = self._first_present(metrics, "cts_area", "grt_area", "place_area", "synth_area")
        if power is None and timing is None and area is None:
            return None

        surrogate_metrics: Dict[str, float] = {"drc": 0.0}
        if power is not None:
            surrogate_metrics["power"] = power
        if timing is not None:
            surrogate_metrics["timing"] = timing
            surrogate_metrics["effective_clock_period"] = timing
        if area is not None:
            surrogate_metrics["area"] = area
        return surrogate_metrics

    def _first_present(self, metrics: Mapping[str, Any], *keys: str) -> Optional[float]:
        for key in keys:
            value = metrics.get(key)
            try:
                if value is not None:
                    return float(value)
            except (TypeError, ValueError):
                continue
        return None

    def _params_from_vector(self, vector: np.ndarray) -> Optional[Dict[int, Dict[str, Any]]]:
        if len(vector) != len(self.parameter_order):
            return None
        params_by_phase = clone_phase_params(self.baseline_params)
        for value, (phase_idx, name, spec) in zip(vector.tolist(), self.parameter_order):
            coerced = self._coerce_value(value, spec)
            if coerced is None:
                return None
            params_by_phase.setdefault(phase_idx, {})
            params_by_phase[phase_idx][name] = coerced
        if not self._has_change(params_by_phase):
            return None
        if not self._validate_native_domain_constraints(params_by_phase):
            return None
        return params_by_phase

    def _validate_native_domain_constraints(
        self,
        params_by_phase: Mapping[int, Mapping[str, Any]],
    ) -> bool:
        flat: Dict[str, Any] = {}
        for phase_params in params_by_phase.values():
            flat.update(phase_params)

        core_util = flat.get("CORE_UTILIZATION")
        gp_pad = flat.get("CELL_PAD_IN_SITES_GLOBAL_PLACEMENT")
        dp_pad = flat.get("CELL_PAD_IN_SITES_DETAIL_PLACEMENT")
        if core_util is not None and gp_pad is not None and dp_pad is not None:
            if float(core_util) > 80 and (float(gp_pad) > 2 or float(dp_pad) > 2):
                return False

        tns_end = flat.get("TNS_END_PERCENT")
        place_density = flat.get("PLACE_DENSITY_LB_ADDON")
        if tns_end is not None and place_density is not None:
            if float(tns_end) < 70 and float(place_density) > 0.7:
                return False

        cts_size = flat.get("CTS_CLUSTER_SIZE")
        cts_diameter = flat.get("CTS_CLUSTER_DIAMETER")
        if cts_size is not None and cts_diameter is not None:
            if float(cts_size) > 30 and float(cts_diameter) < 100:
                return False

        return True

    def _history_param_digests(self, history: Sequence[Mapping[str, Any]]) -> set[str]:
        digests: set[str] = set()
        for record in history:
            params_by_phase = self._coerce_phase_params(record.get("params_by_phase"))
            if not params_by_phase:
                continue
            digests.add(self._params_digest(params_by_phase))
        return digests

    def _params_digest(self, params_by_phase: Mapping[int, Mapping[str, Any]]) -> str:
        normalized = {
            int(phase_idx): dict(phase_params)
            for phase_idx, phase_params in params_by_phase.items()
        }
        return hashlib.sha256(
            json.dumps(normalized, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    def _coerce_phase_params(self, params_by_phase: Any) -> Dict[int, Dict[str, Any]]:
        if not isinstance(params_by_phase, Mapping):
            return {}
        normalized: Dict[int, Dict[str, Any]] = {}
        for phase_idx, values in params_by_phase.items():
            try:
                phase_key = int(phase_idx)
            except (TypeError, ValueError):
                continue
            if not isinstance(values, Mapping):
                continue
            normalized[phase_key] = {str(name): value for name, value in values.items()}
        return normalized

    def _safe_quality_scores(
        self,
        *,
        X: np.ndarray,
        y: np.ndarray,
        predictions: np.ndarray,
        uncertainties: np.ndarray,
    ) -> np.ndarray:
        try:
            quality_scores = create_quality_scores(X, y, predictions, uncertainties)
        except Exception as exc:
            logger.warning("native_orfs quality scoring failed, using normalized predictions: %s", exc)
            quality_scores = predictions
        quality_scores = np.asarray(quality_scores, dtype=float)
        return np.nan_to_num(quality_scores, nan=0.0, posinf=0.0, neginf=0.0)

    def _system_prompt(self) -> str:
        return (
            "You are a physical-design tuning agent operating in benchmark mode. "
            "Use only the provided baseline, search space, objective, and run history. "
            "Avoid outside heuristics or expert assumptions. Return JSON only."
        )

    def _goal_directive(self) -> str:
        weights = self.objective_profile.raw_weights or self.objective_profile.priorities
        power_w = float(weights.get("power", 0.0))
        timing_w = float(weights.get("timing", 0.0))
        area_w = float(weights.get("area", 0.0))
        active = [name for name, value in (("power", power_w), ("clock", timing_w), ("area", area_w)) if value > 0]
        if active == ["clock"]:
            return "Primary goal: minimize effective clock period without creating invalid runs."
        if active == ["power"]:
            return "Primary goal: minimize total power while avoiding timing collapse and invalid runs."
        if active == ["area"]:
            return "Primary goal: minimize final area while preserving routability and acceptable timing."
        return (
            "Primary goal: minimize the weighted normalized loss over power, clock, and area. "
            "Use baseline-relative trade-offs rather than chasing any single raw metric."
        )

    def _history_summary(self, history: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        successful = [record for record in history if record.get("status") == "success"]
        clean = [record for record in history if record.get("clean_feasible")]
        top_success = sorted(successful, key=lambda item: float(item.get("score", -1e9)), reverse=True)[:4]
        recent_failures = [record for record in history if record.get("status") != "success"][-4:]

        def _compact(record: Mapping[str, Any]) -> Dict[str, Any]:
            return {
                "run_id": record.get("run_id"),
                "score": record.get("score"),
                "status": record.get("status"),
                "constraints_satisfied": record.get("constraints_satisfied"),
                "clean_feasible": record.get("clean_feasible"),
                "metrics": {
                    key: (record.get("metrics") or {}).get(key)
                    for key in (
                        "power",
                        "effective_clock_period",
                        "area",
                        "drc",
                        "wirelength",
                    )
                },
                "changed_knobs": record.get("changed_knobs"),
            }

        return {
            "top_success": [_compact(record) for record in top_success],
            "recent_failures": [_compact(record) for record in recent_failures],
            "clean_count": len(clean),
            "history_count": len(history),
        }

    def _user_prompt(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> str:
        payload = {
            "iteration": iter_idx,
            "batch_size": batch_size,
            "objective_weights": self.objective_profile.raw_weights or self.objective_profile.priorities,
            "objective_references": self.objective_profile.references,
            "constraints": self.objective_profile.constraints,
            "goal_directive": self._goal_directive(),
            "baseline_parameters": self.baseline_params,
            "search_space": self.search_space,
            "history_summary": self._history_summary(history),
            "output_schema": {
                "candidates": [
                    {
                        "rationale": "short rationale",
                        "params": {
                            "1": {"CLOCK_PERIOD": 380.0},
                            "2": {"CORE_UTILIZATION": 45},
                        },
                    }
                ]
            },
        }
        return json.dumps(self._json_ready(payload), indent=2)

    def _propose_with_llm(
        self,
        *,
        iter_idx: int,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self._user_prompt(iter_idx=iter_idx, batch_size=batch_size, history=history)},
        ]
        prompt_hash = hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()
        response = self.llm.call_json(messages=messages, iter_idx=iter_idx)
        if not isinstance(response, dict):
            return []

        candidates = response.get("candidates")
        if not isinstance(candidates, list):
            return []

        sanitized: List[ProposedCandidate] = []
        for item in candidates:
            if not isinstance(item, dict):
                continue
            params = item.get("params")
            if not isinstance(params, dict):
                continue
            full_params = self._sanitize_candidate_params(params, history)
            if full_params is None:
                continue
            rationale = str(item.get("rationale") or "llm_proposal")
            sanitized.append(
                ProposedCandidate(
                    params_by_phase=full_params,
                    source="llm",
                    rationale=rationale,
                    prompt_hash=prompt_hash,
                )
            )
        return self._dedupe_candidates(sanitized)

    def _sample_candidates(
        self,
        *,
        batch_size: int,
        history: Sequence[Mapping[str, Any]],
    ) -> List[ProposedCandidate]:
        candidates: List[ProposedCandidate] = []
        attempt_limit = max(8, batch_size * 6)
        attempts = 0
        while len(candidates) < batch_size and attempts < attempt_limit:
            attempts += 1
            anchor = self._select_anchor(history)
            full_params = clone_phase_params(anchor)
            knobs = self._sample_knob_subset()
            for phase_idx, name, spec in knobs:
                full_params.setdefault(phase_idx, {})
                current = full_params[phase_idx].get(name, self.baseline_params.get(phase_idx, {}).get(name))
                full_params[phase_idx][name] = self._mutate_value(current=current, spec=spec)
            if not self._has_change(full_params):
                continue
            candidates.append(
                ProposedCandidate(
                    params_by_phase=full_params,
                    source="random",
                    rationale="orfs_fallback_sampler",
                )
            )
        return self._dedupe_candidates(candidates)[:batch_size]

    def _select_anchor(self, history: Sequence[Mapping[str, Any]]) -> Dict[int, Dict[str, Any]]:
        successful = [record for record in history if record.get("status") == "success"]
        if not successful:
            return self.baseline_params
        best = max(successful, key=lambda item: float(item.get("score", -1e9)))
        params = best.get("params_by_phase")
        if isinstance(params, dict):
            return {int(idx): dict(values) for idx, values in params.items()}
        return self.baseline_params

    def _sample_knob_subset(self) -> List[Tuple[int, str, Dict[str, Any]]]:
        available: List[Tuple[int, str, Dict[str, Any]]] = []
        for phase_idx, phase_space in self.search_space.items():
            for name, spec in phase_space.items():
                available.append((phase_idx, name, spec))
        if not available:
            return []
        count = min(len(available), self.rng.randint(3, 5))
        return self.rng.sample(available, count)

    def _mutate_value(self, *, current: Any, spec: Mapping[str, Any]) -> Any:
        kind = str(spec.get("type", "float"))
        if "values" in spec:
            values = list(spec.get("values") or [])
            if values:
                if current in values and len(values) > 1:
                    alternatives = [value for value in values if value != current]
                    return self.rng.choice(alternatives)
                return self.rng.choice(values)

        if kind == "binary":
            if current is not None:
                return 0 if int(float(current)) else 1
            return int(self.rng.choice([0, 1]))

        if kind == "int":
            low = int(spec.get("min", 0))
            high = int(spec.get("max", low))
            if current is not None:
                radius = max(1, int((high - low) * 0.15))
                center = int(float(current))
                return max(low, min(high, center + self.rng.randint(-radius, radius)))
            return self.rng.randint(low, high)

        low = float(spec.get("min", 0.0))
        high = float(spec.get("max", low))
        if current is not None:
            span = max(1e-9, high - low)
            radius = span * 0.15
            center = float(current)
            return round(max(low, min(high, center + self.rng.uniform(-radius, radius))), 4)
        return round(self.rng.uniform(low, high), 4)

    def _sanitize_candidate_params(
        self,
        raw_params: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]],
    ) -> Optional[Dict[int, Dict[str, Any]]]:
        anchor = self._select_anchor(history)
        full_params = clone_phase_params(anchor)
        changed = False
        for phase_key, values in raw_params.items():
            try:
                phase_idx = int(phase_key)
            except (TypeError, ValueError):
                continue
            if phase_idx not in self.search_space or not isinstance(values, Mapping):
                continue
            full_params.setdefault(phase_idx, {})
            for name, raw_value in values.items():
                spec = self.search_space.get(phase_idx, {}).get(str(name))
                if spec is None:
                    continue
                coerced = self._coerce_value(raw_value, spec)
                if coerced is None:
                    continue
                full_params[phase_idx][str(name)] = coerced
                changed = True
        if not changed or not self._has_change(full_params):
            return None
        return full_params

    def _coerce_value(self, value: Any, spec: Mapping[str, Any]) -> Any:
        kind = str(spec.get("type", "float"))
        values = spec.get("values")
        if values:
            normalized = [self._normalize_scalar(item, kind) for item in values]
            scalar = self._normalize_scalar(value, kind)
            if scalar in normalized:
                return scalar
            return None

        scalar = self._normalize_scalar(value, kind)
        if scalar is None:
            return None

        min_value = spec.get("min")
        max_value = spec.get("max")
        if min_value is not None and scalar < self._normalize_scalar(min_value, kind):
            scalar = self._normalize_scalar(min_value, kind)
        if max_value is not None and scalar > self._normalize_scalar(max_value, kind):
            scalar = self._normalize_scalar(max_value, kind)
        return scalar

    def _normalize_scalar(self, value: Any, kind: str) -> Any:
        try:
            if kind in {"int", "binary"}:
                return int(round(float(value)))
            return round(float(value), 4)
        except (TypeError, ValueError):
            return None

    def _has_change(self, params_by_phase: Mapping[int, Mapping[str, Any]]) -> bool:
        for phase_idx, phase_params in params_by_phase.items():
            baseline_phase = self.baseline_params.get(phase_idx, {})
            for name, value in phase_params.items():
                if baseline_phase.get(name) != value:
                    return True
        return False

    def _dedupe_candidates(self, candidates: Iterable[ProposedCandidate]) -> List[ProposedCandidate]:
        deduped: List[ProposedCandidate] = []
        seen: set[str] = set()
        for candidate in candidates:
            digest = hashlib.sha256(
                json.dumps(candidate.params_by_phase, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            deduped.append(candidate)
        return deduped
