"""Synthetic DigiTac-like pin images for demos and unit tests."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def hexagonal_grid(
    center: Tuple[float, float],
    n_rings: int = 5,
    spacing: float = 18.0,
) -> np.ndarray:
    """Generate a roughly hexagonal pin layout (TacTip-style)."""
    cx, cy = center
    points = [(cx, cy)]
    for ring in range(1, n_rings + 1):
        for i in range(6):
            angle0 = np.deg2rad(60 * i)
            for j in range(ring):
                angle = angle0 + np.deg2rad(60) * (j / ring)
                # Walk along the ring using cube-like hex coords mapped to 2D.
                # Simpler: place ring points evenly.
                pass
        for k in range(6 * ring):
            angle = np.deg2rad(60.0 * k / ring)
            x = cx + spacing * ring * np.cos(angle)
            y = cy + spacing * ring * np.sin(angle)
            points.append((x, y))
    return np.asarray(points, dtype=np.float64)


def render_pins(
    pins: np.ndarray,
    shape: Tuple[int, int] = (240, 320),
    radius: int = 3,
    noise: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render white pins on a black background."""
    h, w = shape
    image = np.zeros((h, w), dtype=np.uint8)
    for x, y in pins:
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h:
            cv2.circle(image, (ix, iy), radius, 255, -1)

    if noise > 0:
        rng = rng or np.random.default_rng(0)
        n = rng.normal(0.0, noise, size=image.shape)
        image = np.clip(image.astype(np.float64) + n, 0, 255).astype(np.uint8)
    return image


def apply_contact_deformation(
    pins: np.ndarray,
    contact_xy: Tuple[float, float],
    indent_strength: float = 12.0,
    sigma: float = 45.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Push pins radially outward from a contact point (TacTip-like levering).

    Returns deformed pin positions and an approximate true relative Fz weight
    based on a radial Gaussian contact pressure.
    """
    pins = np.asarray(pins, dtype=np.float64)
    cx, cy = contact_xy
    delta = pins - np.array([cx, cy])
    dist = np.linalg.norm(delta, axis=1)
    pressure = np.exp(-(dist**2) / (2.0 * sigma**2))

    # Radial outward displacement proportional to local pressure.
    direction = np.zeros_like(delta)
    nonzero = dist > 1e-6
    direction[nonzero] = delta[nonzero] / dist[nonzero, None]
    deformed = pins + direction * (indent_strength * pressure)[:, None]
    return deformed, pressure


def make_pair(
    shape: Tuple[int, int] = (240, 320),
    n_rings: int = 5,
    spacing: float = 16.0,
    contact_xy: Optional[Tuple[float, float]] = None,
    indent_strength: float = 12.0,
    total_fz: float = 5.0,
    seed: int = 0,
) -> dict:
    """Create reference / pressed images plus ground-truth relative weights."""
    h, w = shape
    center = (w / 2.0, h / 2.0)
    contact_xy = contact_xy or (w / 2.0 + 20.0, h / 2.0 - 10.0)
    rng = np.random.default_rng(seed)

    ref_pins = hexagonal_grid(center, n_rings=n_rings, spacing=spacing)
    # Keep pins inside the frame with a margin.
    margin = 12.0
    mask = (
        (ref_pins[:, 0] > margin)
        & (ref_pins[:, 0] < w - margin)
        & (ref_pins[:, 1] > margin)
        & (ref_pins[:, 1] < h - margin)
    )
    ref_pins = ref_pins[mask]

    cur_pins, pressure = apply_contact_deformation(
        ref_pins, contact_xy, indent_strength=indent_strength
    )
    # Tiny detection jitter.
    cur_pins = cur_pins + rng.normal(0.0, 0.15, size=cur_pins.shape)

    weights = pressure / pressure.sum()
    true_fz = weights * total_fz

    return {
        "reference_image": render_pins(ref_pins, shape=shape, rng=rng),
        "pressed_image": render_pins(cur_pins, shape=shape, rng=rng),
        "reference_pins": ref_pins,
        "pressed_pins": cur_pins,
        "true_fz": true_fz,
        "total_fz": total_fz,
        "contact_xy": contact_xy,
    }
