"""End-to-end DigiTac image pair → per-pin Z-force pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .detect import PinDetectionConfig, detect_pins, binarize, digitac_binary_config
from .force import Method, distribute_total_fz, estimate_relative_fz, ForceEstimate
from .match import match_pins, PinMatchResult


@dataclass
class PinForceResult:
    reference_pins: np.ndarray
    current_pins: np.ndarray
    match: PinMatchResult
    force: ForceEstimate
    binary_reference: np.ndarray
    binary_current: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_matched": int(len(self.match.reference)),
            "n_unmatched_reference": int(len(self.match.unmatched_reference)),
            "n_unmatched_current": int(len(self.match.unmatched_current)),
            "method": self.force.method,
            "calibrated": self.force.calibrated,
            "total_fz": self.force.total_fz,
            "fz": self.force.fz.tolist(),
            "weights": self.force.weights.tolist(),
            "magnitudes_px": self.match.magnitudes.tolist(),
            "reference_xy": self.match.reference.tolist(),
            "current_xy": self.match.current.tolist(),
            "displacement_xy": self.match.displacement.tolist(),
        }


def estimate_pin_forces(
    reference_image: np.ndarray,
    pressed_image: np.ndarray,
    *,
    total_fz: Optional[float] = None,
    method: Method = "hybrid",
    detection: Optional[PinDetectionConfig] = None,
    max_match_distance: float = 40.0,
    contact_threshold: float = 0.0,
    remove_global_drift: bool = True,
) -> PinForceResult:
    """Estimate per-pin Z forces from a no-load and a pressed DigiTac frame.

    Parameters
    ----------
    reference_image:
        Unloaded / starting tactile image.
    pressed_image:
        Image with pressure on the sensor.
    total_fz:
        Optional measured total normal force in Newtons. If provided, relative
        weights are scaled so ``sum(fz) == total_fz``. If omitted, ``fz`` is a
        relative proxy (pixels / Voronoi units), not Newtons.
    method:
        ``displacement``, ``voronoi``, or ``hybrid``.
    remove_global_drift:
        Subtract median pin displacement before force weighting.
    """
    detection = detection or digitac_binary_config()
    binary_ref = binarize(reference_image, detection)
    binary_cur = binarize(pressed_image, detection)

    ref_pins = detect_pins(reference_image, detection)
    cur_pins = detect_pins(pressed_image, detection)
    matched = match_pins(
        ref_pins,
        cur_pins,
        max_distance=max_match_distance,
        remove_global_drift=remove_global_drift,
    )

    image_shape = binary_ref.shape[:2]
    relative = estimate_relative_fz(
        matched.reference,
        matched.current,
        matched.magnitudes,
        method=method,
        image_shape=image_shape,
    )

    force = (
        distribute_total_fz(relative, total_fz, contact_threshold=contact_threshold)
        if total_fz is not None
        else relative
    )

    return PinForceResult(
        reference_pins=ref_pins,
        current_pins=cur_pins,
        match=matched,
        force=force,
        binary_reference=binary_ref,
        binary_current=binary_cur,
    )


def result_summary(result: PinForceResult) -> dict[str, Any]:
    """Compact human-readable summary (no full pin arrays)."""
    fz = result.force.fz
    mags = result.match.magnitudes
    return {
        "matched_pins": int(len(fz)),
        "method": result.force.method,
        "calibrated_newtons": result.force.calibrated,
        "total_fz": result.force.total_fz,
        "sum_fz": float(fz.sum()) if len(fz) else 0.0,
        "max_fz": float(fz.max()) if len(fz) else 0.0,
        "mean_displacement_px": float(mags.mean()) if len(mags) else 0.0,
        "max_displacement_px": float(mags.max()) if len(mags) else 0.0,
        "contact_pins": int(np.count_nonzero(fz > 0)),
    }
