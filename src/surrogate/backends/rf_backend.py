from __future__ import annotations

from typing import Any, List, Mapping, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from surrogate.backends.base import BaseSurrogateBackend


class RandomForestSurrogateBackend(BaseSurrogateBackend):
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config=config)
        self.objective_model: RandomForestRegressor = RandomForestRegressor(
            n_estimators=128,
            n_jobs=-1,
            random_state=42,
        )

    def _fit_objective_models(self) -> bool:
        if len(self._X_obj) < self.objective_min_train_points:
            return False
        self.objective_model.fit(np.asarray(self._X_obj), np.asarray(self._y_obj))
        return True

    def _predict_objectives(self, features: np.ndarray) -> Tuple[List[float], List[float], List[List[float]]]:
        if not self.obj_trained:
            return self._empirical_objective_posterior()

        pred = self.objective_model.predict(features)[0]
        per_tree: List[List[float]] = []
        for estimator in self.objective_model.estimators_:
            per_tree.append(list(estimator.predict(features)[0]))
        tree_arr = np.asarray(per_tree, dtype=float) if per_tree else np.asarray([pred], dtype=float)
        mu = [float(value) for value in pred]
        sigma = [float(max(1.0e-9, value)) for value in np.std(tree_arr, axis=0)]
        return mu, sigma, [list(row) for row in tree_arr[: self.objective_sample_count]]
