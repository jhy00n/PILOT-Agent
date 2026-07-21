from __future__ import annotations

import math
from typing import Sequence


def robust_normalize_scalar(
    value: float,
    references: Sequence[float],
    *,
    epsilon: float = 1.0e-6,
    fallback_scale: float = 1.0,
) -> float:
    if not references:
        scale = max(abs(float(fallback_scale)), epsilon)
        return float(max(-1.0, min(1.0, float(value) / scale)))

    ordered = sorted(float(reference) for reference in references)

    def _percentile(q: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * q
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return (ordered[lower] * (1.0 - weight)) + (ordered[upper] * weight)

    median = _percentile(0.50)
    q1 = _percentile(0.25)
    q3 = _percentile(0.75)
    iqr = max(q3 - q1, epsilon)
    normalized = (float(value) - median) / iqr
    return float(max(-1.0, min(1.0, normalized)))


def normalize_positive_scalar(
    value: float,
    references: Sequence[float],
    *,
    mode: str = "running_max",
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    percentile: float = 0.95,
) -> float:
    clipped_value = max(0.0, float(value))
    if mode == "none":
        normalized = clipped_value
    else:
        observed = [max(0.0, float(reference)) for reference in references if float(reference) > 0.0]
        observed.append(clipped_value)
        if mode == "running_max":
            denom = max(observed, default=1.0e-12)
        elif mode == "percentile":
            ordered = sorted(observed)
            if not ordered:
                denom = 1.0e-12
            else:
                position = (len(ordered) - 1) * max(0.0, min(1.0, percentile))
                lower = int(math.floor(position))
                upper = int(math.ceil(position))
                if lower == upper:
                    denom = ordered[lower]
                else:
                    weight = position - lower
                    denom = (ordered[lower] * (1.0 - weight)) + (ordered[upper] * weight)
        else:
            raise ValueError(f"Unsupported positive_scalar_normalizer={mode}")
        normalized = clipped_value / max(denom, 1.0e-12)
    return float(max(clip_min, min(clip_max, normalized)))
