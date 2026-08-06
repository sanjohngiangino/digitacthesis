"""Estimate per-pin normal (Z) forces from pin displacements.

Important physics note
----------------------
DigiTac / TacTip cameras observe *lateral* (x, y) marker motion. Normal
indentation of the soft skin levers the internal pins, which appears as 2D
displacement in the image. Absolute Newtons are not available from images alone;
you either:

1. Report a *relative* Fz proxy from displacement / Voronoi area change, or
2. Calibrate against a measured total normal force ``Fz_total`` (load cell / F/T
   sensor) and distribute it across pins.

References
----------
- Voronoi cell area as a Z / pressure proxy: Ward-Cherrier et al., "Voronoi
  Features for Tactile Sensing", arXiv:1805.07868
- TacTip biomimetic pin levering: Lepora, Soft Robotics review / DigiTac RA-L 2022
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy.spatial import Voronoi


Method = Literal["displacement", "voronoi", "hybrid"]


@dataclass
class ForceEstimate:
    """Per-pin normal force estimate."""

    fz: np.ndarray  # (M,) Newtons if calibrated, else relative units
    weights: np.ndarray  # (M,) non-negative weights used for distribution
    method: str
    calibrated: bool
    total_fz: Optional[float] = None


def _safe_normalize(weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(weights, 0.0)
    total = float(weights.sum())
    if total <= 0:
        if len(weights) == 0:
            return weights
        return np.full_like(weights, 1.0 / len(weights))
    return weights / total


def voronoi_areas(points: np.ndarray, image_shape: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Finite Voronoi cell areas for 2D pin positions.

    Infinite (boundary) cells are clipped to an image bounding box when
    ``image_shape`` is provided as ``(height, width)``.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(points)
    if n < 3:
        return np.zeros(n, dtype=np.float64)

    if image_shape is None:
        xmin, ymin = points.min(axis=0) - 10.0
        xmax, ymax = points.max(axis=0) + 10.0
    else:
        h, w = image_shape
        xmin, ymin, xmax, ymax = 0.0, 0.0, float(w), float(h)

    # Mirror points outside the box so all cells of interest are finite.
    mirrors = []
    for px, py in points:
        mirrors.extend(
            [
                [2 * xmin - px, py],
                [2 * xmax - px, py],
                [px, 2 * ymin - py],
                [px, 2 * ymax - py],
            ]
        )
    all_points = np.vstack([points, np.asarray(mirrors)])
    vor = Voronoi(all_points)

    areas = np.zeros(n, dtype=np.float64)
    for i in range(n):
        region_index = vor.point_region[i]
        region = vor.regions[region_index]
        if not region or -1 in region:
            areas[i] = 0.0
            continue
        polygon = vor.vertices[region]
        # Shoelace formula.
        x = polygon[:, 0]
        y = polygon[:, 1]
        areas[i] = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return areas


def estimate_relative_fz(
    reference: np.ndarray,
    current: np.ndarray,
    magnitudes: np.ndarray,
    *,
    method: Method = "hybrid",
    image_shape: Optional[tuple[int, int]] = None,
    displacement_power: float = 1.0,
    voronoi_eps: float = 1e-6,
) -> ForceEstimate:
    """Compute a relative per-pin Fz proxy (not absolute Newtons).

    Parameters
    ----------
    reference, current:
        Matched pin coordinates, shape (M, 2).
    magnitudes:
        Per-pin displacement magnitudes in pixels.
    method:
        - ``displacement``: weight by ``||Δp||^p``
        - ``voronoi``: weight by relative decrease in Voronoi cell area
          (compression → pins crowd → smaller cells near contact)
        - ``hybrid``: product of displacement and area-change signals
    """
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    magnitudes = np.asarray(magnitudes, dtype=np.float64)

    disp_w = np.power(np.maximum(magnitudes, 0.0), displacement_power)

    if method in ("voronoi", "hybrid"):
        area_ref = voronoi_areas(reference, image_shape)
        area_cur = voronoi_areas(current, image_shape)
        # Compression typically reduces local Voronoi area.
        area_change = np.maximum(area_ref - area_cur, 0.0) / (area_ref + voronoi_eps)
    else:
        area_change = np.ones_like(disp_w)

    if method == "displacement":
        weights = disp_w
    elif method == "voronoi":
        weights = area_change
    else:
        weights = disp_w * (1.0 + area_change)

    # Relative Fz: keep absolute scale of weights so maps are comparable across frames
    # until a total Fz is provided for calibration.
    return ForceEstimate(
        fz=weights.copy(),
        weights=_safe_normalize(weights),
        method=method,
        calibrated=False,
        total_fz=None,
    )


def distribute_total_fz(
    relative: ForceEstimate,
    total_fz: float,
    *,
    contact_threshold: float = 0.0,
) -> ForceEstimate:
    """Scale relative weights so that sum(fz) == total_fz (Newtons).

    Pins below ``contact_threshold`` (on the relative fz signal) get zero force.
    """
    if total_fz < 0:
        raise ValueError("total_fz must be non-negative for normal force")

    mask = relative.fz >= contact_threshold
    weights = relative.fz.copy()
    weights[~mask] = 0.0
    weights = _safe_normalize(weights)
    fz = weights * float(total_fz)

    return ForceEstimate(
        fz=fz,
        weights=weights,
        method=relative.method,
        calibrated=True,
        total_fz=float(total_fz),
    )
