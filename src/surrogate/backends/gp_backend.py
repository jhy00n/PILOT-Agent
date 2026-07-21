from __future__ import annotations

from typing import Any, List, Mapping, Tuple

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from surrogate.backends.base import BaseSurrogateBackend


class GPSurrogateBackend(BaseSurrogateBackend):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config=config)
        self._gp_random_state = int(self.config.get("gp_random_state", 45))
        self._sample_rng = np.random.RandomState(self._gp_random_state)
        self._noise_level = float(self.config.get("gp_noise_level", 1.0e-6))
        self._models = [
            self._build_model(random_state=self._gp_random_state + offset)
            for offset in range(3)
        ]

    def _build_model(self, *, random_state: int) -> GaussianProcessRegressor:
        kernel = ConstantKernel(1.0, (1.0e-3, 1.0e3)) * Matern(
            length_scale=1.0,
            length_scale_bounds=(1.0e-3, 1.0e3),
            nu=2.5,
        ) + WhiteKernel(noise_level=self._noise_level, noise_level_bounds=(1.0e-8, 1.0e1))
        return GaussianProcessRegressor(
            kernel=kernel,
            alpha=self._noise_level,
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=random_state,
        )

    def _fit_objective_models(self) -> bool:
        if len(self._X_obj) < self.objective_min_train_points:
            return False
        x_obj = np.asarray(self._X_obj, dtype=float)
        y_obj = np.asarray(self._y_obj, dtype=float)
        for index, model in enumerate(self._models):
            model.fit(x_obj, y_obj[:, index])
        return True

    def _predict_objectives(self, features: np.ndarray) -> Tuple[List[float], List[float], List[List[float]]]:
        if not self.obj_trained:
            return self._empirical_objective_posterior()

        means: List[float] = []
        sigmas: List[float] = []
        sampled_axes: List[np.ndarray] = []
        for model in self._models:
            mean, sigma = model.predict(features, return_std=True)
            mu_value = float(mean[0])
            sigma_value = float(max(1.0e-9, sigma[0]))
            means.append(mu_value)
            sigmas.append(sigma_value)
            sampled_axes.append(
                self._sample_rng.normal(
                    loc=mu_value,
                    scale=sigma_value,
                    size=self.objective_sample_count,
                )
            )

        samples = np.column_stack(sampled_axes).tolist() if sampled_axes else [list(means)]
        return means, sigmas, [list(sample) for sample in samples]
