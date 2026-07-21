from __future__ import annotations

from typing import Mapping

from search.objectives import ObjectiveProfile


def prediction_satisfies_constraints(
    prediction: Mapping[str, float] | None,
    profile: ObjectiveProfile,
    margin: float = 0.0,
) -> bool:
    """
    Returns True if the surrogate prediction obeys all known constraints within an optional margin.
    Only 'max' and 'min' bounds for metrics that appear in the prediction are considered.
    """
    if not prediction:
        return True

    constraints = profile.constraints or {}
    for metric, spec in constraints.items():
        if metric not in prediction or not isinstance(spec, Mapping):
            continue
        value = prediction.get(metric)
        if value is None:
            continue
        if "max" in spec:
            limit = float(spec["max"]) * (1.0 + margin)
            if value > limit:
                return False
        if "min" in spec:
            limit = float(spec["min"]) * (1.0 - margin)
            if value < limit:
                return False
    return True
