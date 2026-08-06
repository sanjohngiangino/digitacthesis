"""Optional calibration helpers when you have a measured total Fz (load cell).

Typical lab setup
-----------------
1. Mount DigiTac on a robot / stage above a flat plate on a force/torque sensor.
2. Record pairs: (tactile image, Fz_total) while indenting at several depths and
   contact locations.
3. Use ``estimate_pin_forces(..., total_fz=Fz_total)`` to get per-pin Newtons via
   displacement/Voronoi distribution, *or* fit a regressor from pin features to
   Fz_total / pin maps.

This module provides a lightweight linear baseline: learn a global gain that maps
mean contact displacement to total Fz, useful when you only have the Z channel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.linear_model import LinearRegression

from .pipeline import estimate_pin_forces, PinForceResult


@dataclass
class DisplacementGainModel:
    """Maps summary displacement features → total Fz (Newtons)."""

    model: LinearRegression

    def predict_total_fz(self, result: PinForceResult) -> float:
        x = _features_from_result(result).reshape(1, -1)
        return float(max(self.model.predict(x)[0], 0.0))

    def predict_pin_fz(self, result: PinForceResult) -> np.ndarray:
        total = self.predict_total_fz(result)
        weights = result.force.weights
        return weights * total


def _features_from_result(result: PinForceResult) -> np.ndarray:
    mags = result.match.magnitudes
    if len(mags) == 0:
        return np.zeros(4, dtype=np.float64)
    return np.array(
        [
            float(mags.mean()),
            float(mags.max()),
            float(np.percentile(mags, 90)),
            float(np.sum(mags**2)),
        ],
        dtype=np.float64,
    )


def fit_total_fz_gain(
    results: Sequence[PinForceResult],
    total_fz_values: Sequence[float],
) -> DisplacementGainModel:
    """Fit a linear model from displacement summaries to measured total Fz."""
    if len(results) != len(total_fz_values):
        raise ValueError("results and total_fz_values must have the same length")
    if len(results) < 2:
        raise ValueError("Need at least 2 samples to fit a gain model")

    x = np.vstack([_features_from_result(r) for r in results])
    y = np.asarray(total_fz_values, dtype=np.float64)
    model = LinearRegression()
    model.fit(x, y)
    return DisplacementGainModel(model=model)


def collect_training_pairs(
    image_pairs: Iterable[tuple[np.ndarray, np.ndarray]],
    total_fz_values: Sequence[float],
    **pipeline_kwargs,
) -> tuple[list[PinForceResult], list[float]]:
    """Run the pin pipeline on labelled image pairs."""
    results: list[PinForceResult] = []
    labels: list[float] = []
    for (ref, pressed), fz in zip(image_pairs, total_fz_values):
        results.append(estimate_pin_forces(ref, pressed, **pipeline_kwargs))
        labels.append(float(fz))
    return results, labels
