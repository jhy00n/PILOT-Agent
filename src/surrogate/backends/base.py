from __future__ import annotations

import abc
import logging
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression

logger = logging.getLogger(__name__)


OBJECTIVE_KEYS: Tuple[str, str, str] = ("power", "effective_clock_period", "area")


def safe_float(value: Any) -> Optional[float]:
    try:
        cast = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cast):
        return None
    return cast


def extract_objective_vector(metrics: Mapping[str, Any]) -> Optional[List[float]]:
    timing = metrics.get("effective_clock_period", metrics.get("timing"))
    raw = [metrics.get("power"), timing, metrics.get("area")]
    out: List[float] = []
    for value in raw:
        cast = safe_float(value)
        if cast is None:
            return None
        out.append(cast)
    return out


def flatten_phase_config(config: Dict[int, Dict[str, float]]) -> List[float]:
    return [
        float(config.get(1, {}).get("CLOCK_PERIOD", 0)),
        float(config.get(1, {}).get("SYNTH_HIERARCHICAL", 0)),
        float(config.get(2, {}).get("CORE_UTILIZATION", 0)),
        float(config.get(2, {}).get("CORE_ASPECT_RATIO", 0)),
        float(config.get(2, {}).get("PLACE_DENSITY_LB_ADDON", 0)),
        float(config.get(3, {}).get("CELL_PAD_IN_SITES_GLOBAL_PLACEMENT", 0)),
        float(config.get(3, {}).get("CELL_PAD_IN_SITES_DETAIL_PLACEMENT", 0)),
        float(config.get(4, {}).get("CTS_CLUSTER_SIZE", 0)),
        float(config.get(4, {}).get("CTS_CLUSTER_DIAMETER", 0)),
        float(config.get(5, {}).get("ROUTING_LAYER_ADJUSTMENT", 0)),
        float(config.get(5, {}).get("TNS_END_PERCENT", 0)),
    ]


class BaseSurrogateBackend(abc.ABC):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        backend_cfg = dict(config or {})
        self.config = backend_cfg
        self.backend_name = str(backend_cfg.get("backend", "rf_heuristic"))
        self.objective_min_train_points = max(1, int(backend_cfg.get("gp_min_train_points", 8)))
        self.classifier_min_train_points = max(2, int(backend_cfg.get("classifier_min_train_points", 12)))
        self.objective_sample_count = max(
            1,
            int(backend_cfg.get("gp_posterior_samples", backend_cfg.get("posterior_samples", 32))),
        )
        self.archive_classifier_min_train_points = max(
            2,
            int(backend_cfg.get("archive_classifier_min_train_points", self.classifier_min_train_points)),
        )
        self.archive_regressor_min_train_points = max(
            1,
            int(backend_cfg.get("archive_regressor_min_train_points", self.objective_min_train_points)),
        )
        self.calibration_min_train_points = max(4, int(backend_cfg.get("calibration_min_train_points", 16)))
        self.calibration_holdout_fraction = float(backend_cfg.get("calibration_holdout_fraction", 0.25))
        self.calibration_holdout_fraction = max(0.1, min(0.4, self.calibration_holdout_fraction))

        self.success_model: RandomForestClassifier = RandomForestClassifier(
            n_estimators=128,
            n_jobs=-1,
            random_state=43,
        )
        self.clean_model: RandomForestClassifier = RandomForestClassifier(
            n_estimators=128,
            n_jobs=-1,
            random_state=44,
        )
        self.archive_enter_model: RandomForestClassifier = RandomForestClassifier(
            n_estimators=128,
            n_jobs=-1,
            random_state=45,
        )
        self.positive_delta_hv_model: RandomForestClassifier = RandomForestClassifier(
            n_estimators=128,
            n_jobs=-1,
            random_state=46,
        )
        self.archive_delta_hv_model: RandomForestRegressor = RandomForestRegressor(
            n_estimators=128,
            n_jobs=-1,
            random_state=47,
        )

        self.obj_trained: bool = False
        self.success_trained: bool = False
        self.clean_trained: bool = False
        self.archive_enter_trained: bool = False
        self.positive_delta_hv_trained: bool = False
        self.archive_delta_hv_trained: bool = False

        self._X_obj: List[List[float]] = []
        self._y_obj: List[List[float]] = []
        self._X_cls: List[List[float]] = []
        self._y_success: List[int] = []
        self._y_clean: List[int] = []
        self._X_archive_cls: List[List[float]] = []
        self._y_archive_enter: List[int] = []
        self._X_positive_dhv_cls: List[List[float]] = []
        self._y_positive_dhv: List[int] = []
        self._X_archive_reg: List[List[float]] = []
        self._y_archive_delta_hv_log: List[float] = []
        self._y_archive_delta_hv_raw: List[float] = []

        self._empirical_p_success: float = 0.5
        self._empirical_p_clean: float = 0.5
        self._empirical_p_archive_enter: float = 0.0
        self._empirical_p_positive_dhv: float = 0.0
        self._empirical_archive_delta_hv: float = 0.0

        self.archive_enter_calibrator: Optional[IsotonicRegression] = None
        self.positive_delta_hv_calibrator: Optional[IsotonicRegression] = None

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
        features = flatten_phase_config(config)
        self._X_cls.append(features)
        self._y_success.append(1 if success else 0)
        self._y_clean.append(1 if clean else 0)

        self._empirical_p_success = float(np.mean(self._y_success)) if self._y_success else 0.5
        self._empirical_p_clean = float(np.mean(self._y_clean)) if self._y_clean else 0.5

        archive_label = bool(archive_entered) if archive_entered is not None else False
        archive_delta_hv = max(0.0, safe_float(delta_hv) or 0.0)
        self._X_archive_cls.append(features)
        self._y_archive_enter.append(1 if archive_label else 0)
        self._empirical_p_archive_enter = (
            float(np.mean(self._y_archive_enter)) if self._y_archive_enter else 0.0
        )
        if clean:
            positive_delta_hv = archive_delta_hv > 0.0
            self._X_positive_dhv_cls.append(features)
            self._y_positive_dhv.append(1 if positive_delta_hv else 0)
            self._empirical_p_positive_dhv = (
                float(np.mean(self._y_positive_dhv)) if self._y_positive_dhv else 0.0
            )
            if positive_delta_hv:
                self._X_archive_reg.append(features)
                self._y_archive_delta_hv_log.append(float(math.log1p(archive_delta_hv)))
                self._y_archive_delta_hv_raw.append(float(archive_delta_hv))
        self._empirical_archive_delta_hv = (
            float(np.mean(np.asarray(self._y_archive_delta_hv_raw, dtype=float)))
            if self._y_archive_delta_hv_raw
            else 0.0
        )

        if success and metrics:
            objective_vector = extract_objective_vector(metrics)
            if objective_vector is not None:
                self._X_obj.append(features)
                self._y_obj.append(objective_vector)

    def add_data(self, config: Dict[int, Dict[str, float]], metrics: Dict[str, Optional[float]]) -> None:
        success = metrics.get("effective_clock_period", metrics.get("timing")) is not None
        drc = metrics.get("drc", metrics.get("drv", 0))
        clean = success and (safe_float(drc) in (None, 0.0))
        self.add_observation(config, metrics, success=bool(success), clean=bool(clean))

    def retrain(self) -> None:
        try:
            self.archive_enter_trained = False
            self.positive_delta_hv_trained = False
            self.archive_delta_hv_trained = False
            self.obj_trained = self._fit_objective_models()
            if len(self._X_cls) >= self.classifier_min_train_points and len(set(self._y_success)) > 1:
                self.success_model.fit(np.asarray(self._X_cls), np.asarray(self._y_success))
                self.success_trained = True
            if len(self._X_cls) >= self.classifier_min_train_points and len(set(self._y_clean)) > 1:
                self.clean_model.fit(np.asarray(self._X_cls), np.asarray(self._y_clean))
                self.clean_trained = True
            self.archive_enter_calibrator = None
            if len(self._X_archive_cls) >= self.archive_classifier_min_train_points and len(set(self._y_archive_enter)) > 1:
                self.archive_enter_trained, self.archive_enter_calibrator = self._fit_classifier_with_optional_calibration(
                    self.archive_enter_model,
                    self._X_archive_cls,
                    self._y_archive_enter,
                )
            self.positive_delta_hv_calibrator = None
            if (
                len(self._X_positive_dhv_cls) >= self.archive_classifier_min_train_points
                and len(set(self._y_positive_dhv)) > 1
            ):
                (
                    self.positive_delta_hv_trained,
                    self.positive_delta_hv_calibrator,
                ) = self._fit_classifier_with_optional_calibration(
                    self.positive_delta_hv_model,
                    self._X_positive_dhv_cls,
                    self._y_positive_dhv,
                )
            if len(self._X_archive_reg) >= self.archive_regressor_min_train_points:
                self.archive_delta_hv_model.fit(
                    np.asarray(self._X_archive_reg, dtype=float),
                    np.asarray(self._y_archive_delta_hv_log, dtype=float),
                )
                self.archive_delta_hv_trained = True
        except Exception as exc:
            logger.error("Surrogate retrain failed: %s", exc)

    def predict_full(self, config: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        features = np.asarray([flatten_phase_config(config)], dtype=float)
        mu_obj, sigma_obj, samples = self._predict_objectives(features)
        p_success = self._predict_prob(
            self.success_model,
            self.success_trained,
            features,
            fallback=self._empirical_p_success,
        )
        p_clean = self._predict_prob(
            self.clean_model,
            self.clean_trained,
            features,
            fallback=self._empirical_p_clean,
        )
        sample_count = len(samples)
        success_samples = self._predict_binary_samples(
            self.success_model,
            self.success_trained,
            features,
            fallback=p_success,
            sample_count=sample_count,
        )
        clean_samples = self._predict_binary_samples(
            self.clean_model,
            self.clean_trained,
            features,
            fallback=p_clean,
            sample_count=sample_count,
        )
        p_archive_enter_raw = self._predict_prob(
            self.archive_enter_model,
            self.archive_enter_trained,
            features,
            fallback=self._empirical_p_archive_enter,
        )
        p_archive_enter = self._apply_calibrator(self.archive_enter_calibrator, p_archive_enter_raw)
        p_positive_delta_hv_raw = self._predict_prob(
            self.positive_delta_hv_model,
            self.positive_delta_hv_trained,
            features,
            fallback=self._empirical_p_positive_dhv,
        )
        p_positive_delta_hv = self._apply_calibrator(
            self.positive_delta_hv_calibrator,
            p_positive_delta_hv_raw,
        )
        archive_delta_hv_positive_log = self._predict_regression(
            self.archive_delta_hv_model,
            self.archive_delta_hv_trained,
            features,
            fallback=math.log1p(max(0.0, self._empirical_archive_delta_hv)),
        )
        archive_delta_hv_positive_raw = float(max(0.0, math.expm1(max(0.0, archive_delta_hv_positive_log))))
        archive_event_score_raw = float(max(0.0, p_archive_enter * archive_delta_hv_positive_raw))
        expected_archive_utility_raw = float(
            max(0.0, p_clean * p_positive_delta_hv * max(0.0, archive_delta_hv_positive_log))
        )
        feasible_samples = [
            bool(success_samples[index] and clean_samples[index])
            for index in range(min(len(success_samples), len(clean_samples)))
        ]
        return {
            "backend": self.backend_name,
            "mu_obj": mu_obj,
            "sigma_obj": sigma_obj,
            "p_success": p_success,
            "p_clean": p_clean,
            "samples": samples,
            "success_samples": success_samples,
            "clean_samples": clean_samples,
            "feasible_samples": feasible_samples,
            "p_archive_enter_raw": float(p_archive_enter_raw),
            "p_archive_enter": float(p_archive_enter),
            "p_positive_delta_hv_raw": float(p_positive_delta_hv_raw),
            "p_positive_delta_hv": float(p_positive_delta_hv),
            "archive_delta_hv_positive_log": float(max(0.0, archive_delta_hv_positive_log)),
            "archive_delta_hv_positive_raw": archive_delta_hv_positive_raw,
            "archive_event_score_raw": archive_event_score_raw,
            "expected_archive_utility_raw": expected_archive_utility_raw,
            "archive_enter_model_ready": bool(self.archive_enter_trained),
            "archive_utility_model_ready": bool(self.positive_delta_hv_trained and self.archive_delta_hv_trained),
            "archive_event_model_ready": bool(self.positive_delta_hv_trained and self.archive_delta_hv_trained),
        }

    def _empirical_objective_posterior(self) -> Tuple[List[float], List[float], List[List[float]]]:
        if self._y_obj:
            arr = np.asarray(self._y_obj, dtype=float)
            mu = [float(value) for value in np.mean(arr, axis=0)]
            sigma = [float(value) for value in (np.std(arr, axis=0) + 1.0)]
        else:
            mu = [0.0, 0.0, 0.0]
            sigma = [1.0, 1.0, 1.0]
        return mu, sigma, [list(mu)]

    def _predict_prob(
        self,
        model: RandomForestClassifier,
        trained: bool,
        features: np.ndarray,
        fallback: float,
    ) -> float:
        if not trained:
            return float(max(0.0, min(1.0, fallback)))
        probs = model.predict_proba(features)
        classes = list(model.classes_)
        if 1 in classes:
            idx = classes.index(1)
            return float(max(0.0, min(1.0, probs[0][idx])))
        return 1.0 if classes and classes[0] == 1 else 0.0

    @staticmethod
    def _model_positive_proba(model: RandomForestClassifier, features: np.ndarray) -> np.ndarray:
        probs = model.predict_proba(features)
        classes = list(model.classes_)
        if 1 in classes:
            return np.asarray(probs[:, classes.index(1)], dtype=float)
        fallback = 1.0 if classes and classes[0] == 1 else 0.0
        return np.full(shape=(features.shape[0],), fill_value=float(fallback), dtype=float)

    def _fit_classifier_with_optional_calibration(
        self,
        model: RandomForestClassifier,
        features: Sequence[Sequence[float]],
        labels: Sequence[int],
    ) -> Tuple[bool, Optional[IsotonicRegression]]:
        x_full = np.asarray(features, dtype=float)
        y_full = np.asarray(labels, dtype=int)
        calibrator: Optional[IsotonicRegression] = None

        if len(x_full) >= self.calibration_min_train_points:
            holdout_count = max(1, int(round(len(x_full) * self.calibration_holdout_fraction)))
            train_count = max(1, len(x_full) - holdout_count)
            x_train = x_full[:train_count]
            y_train = y_full[:train_count]
            x_cal = x_full[train_count:]
            y_cal = y_full[train_count:]
            if len(set(y_train.tolist())) > 1 and len(set(y_cal.tolist())) > 1:
                model.fit(x_train, y_train)
                raw_probs = self._model_positive_proba(model, x_cal)
                calibrator = IsotonicRegression(out_of_bounds="clip")
                calibrator.fit(raw_probs, y_cal)

        model.fit(x_full, y_full)
        return True, calibrator

    @staticmethod
    def _apply_calibrator(calibrator: Optional[IsotonicRegression], probability: float) -> float:
        clipped = max(0.0, min(1.0, float(probability)))
        if calibrator is None:
            return clipped
        calibrated = calibrator.predict([clipped])[0]
        return float(max(0.0, min(1.0, calibrated)))

    @staticmethod
    def _stratified_binary_samples(probability: float, sample_count: int) -> List[bool]:
        clipped = max(0.0, min(1.0, float(probability)))
        if sample_count <= 0:
            return []
        return [((index + 0.5) / float(sample_count)) <= clipped for index in range(sample_count)]

    def _predict_binary_samples(
        self,
        model: RandomForestClassifier,
        trained: bool,
        features: np.ndarray,
        *,
        fallback: float,
        sample_count: int,
    ) -> List[bool]:
        if sample_count <= 0:
            return []
        if not trained or not getattr(model, "estimators_", None):
            return self._stratified_binary_samples(fallback, sample_count)

        observed: List[bool] = []
        for estimator in list(model.estimators_)[:sample_count]:
            prediction = estimator.predict(features)[0]
            observed.append(bool(int(prediction)))
        if len(observed) < sample_count:
            observed.extend(self._stratified_binary_samples(fallback, sample_count - len(observed)))
        return observed[:sample_count]

    @staticmethod
    def _predict_regression(
        model: RandomForestRegressor,
        trained: bool,
        features: np.ndarray,
        *,
        fallback: float,
    ) -> float:
        if not trained:
            return float(max(0.0, fallback))
        prediction = model.predict(features)[0]
        return float(max(0.0, prediction))

    @abc.abstractmethod
    def _fit_objective_models(self) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def _predict_objectives(self, features: np.ndarray) -> Tuple[List[float], List[float], List[List[float]]]:
        raise NotImplementedError
