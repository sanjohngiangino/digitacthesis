"""Match pins between a reference (no-load) frame and a pressed frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class PinMatchResult:
    """Correspondence between reference and current pin positions."""

    reference: np.ndarray  # (M, 2) matched reference pins
    current: np.ndarray  # (M, 2) matched current pins
    displacement: np.ndarray  # (M, 2) current - reference
    magnitudes: np.ndarray  # (M,) Euclidean displacement in pixels
    unmatched_reference: np.ndarray  # (K, 2)
    unmatched_current: np.ndarray  # (L, 2)


def match_pins(
    reference: np.ndarray,
    current: np.ndarray,
    max_distance: float = 40.0,
    *,
    remove_global_drift: bool = True,
) -> PinMatchResult:
    """Greedy nearest-neighbour matching with a maximum pixel distance.

    DigiTac / TacTip pins move continuously under contact, so nearest-neighbour
    matching from the unloaded reference positions is usually sufficient when
    ``max_distance`` is set a bit larger than the expected peak displacement.

    When ``remove_global_drift`` is True, the median displacement is subtracted
    so a whole-image shift (mount flex / small pose error) does not look like
    contact force on every pin.
    """
    reference = np.asarray(reference, dtype=np.float64).reshape(-1, 2)
    current = np.asarray(current, dtype=np.float64).reshape(-1, 2)

    if len(reference) == 0 or len(current) == 0:
        return PinMatchResult(
            reference=np.zeros((0, 2)),
            current=np.zeros((0, 2)),
            displacement=np.zeros((0, 2)),
            magnitudes=np.zeros((0,)),
            unmatched_reference=reference.copy(),
            unmatched_current=current.copy(),
        )

    tree = cKDTree(current)
    distances, indices = tree.query(reference, k=1, distance_upper_bound=max_distance)

    used_current = set()
    matched_ref: list[np.ndarray] = []
    matched_cur: list[np.ndarray] = []
    unmatched_ref: list[np.ndarray] = []

    # Prefer closer pairs first to reduce collisions.
    order = np.argsort(distances)
    for ref_idx in order:
        dist = distances[ref_idx]
        cur_idx = int(indices[ref_idx])
        if not np.isfinite(dist) or cur_idx >= len(current) or cur_idx in used_current:
            unmatched_ref.append(reference[ref_idx])
            continue
        used_current.add(cur_idx)
        matched_ref.append(reference[ref_idx])
        matched_cur.append(current[cur_idx])

    unmatched_cur = [current[i] for i in range(len(current)) if i not in used_current]

    if matched_ref:
        ref_arr = np.vstack(matched_ref)
        cur_arr = np.vstack(matched_cur)
        disp = cur_arr - ref_arr
        if remove_global_drift and len(disp) > 0:
            disp = disp - np.median(disp, axis=0)
        mags = np.linalg.norm(disp, axis=1)
    else:
        ref_arr = np.zeros((0, 2))
        cur_arr = np.zeros((0, 2))
        disp = np.zeros((0, 2))
        mags = np.zeros((0,))

    return PinMatchResult(
        reference=ref_arr,
        current=cur_arr,
        displacement=disp,
        magnitudes=mags,
        unmatched_reference=(
            np.vstack(unmatched_ref) if unmatched_ref else np.zeros((0, 2))
        ),
        unmatched_current=(
            np.vstack(unmatched_cur) if unmatched_cur else np.zeros((0, 2))
        ),
    )
