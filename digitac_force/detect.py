"""Detect DigiTac / TacTip pin markers in a binary or grayscale tactile image."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class PinDetectionConfig:
    """Parameters for blob / contour pin detection.

    DigiTac and TacTip images are typically thresholded so pins appear as bright
    blobs on a dark background (or the inverse). Adjust these values to your
    camera resolution and lighting.
    """

    blur_ksize: int = 5
    adaptive: bool = False
    binary_threshold: int = 127
    invert: bool = False
    min_area: float = 5.0
    max_area: float = 5000.0
    min_circularity: float = 0.4
    # If True, treat dark pins on light background.
    dark_on_light: bool = False
    # Drop blobs that touch the image border (common binary DigiTac artifacts).
    reject_border: bool = True
    # Keep pins inside a circle of this radius around the image center.
    # None disables the filter. Useful to ignore housing glare.
    roi_radius: float | None = None


def digitac_binary_config() -> PinDetectionConfig:
    """Defaults tuned for already-binarized DigiTac pin frames (e.g. init_0.png)."""
    return PinDetectionConfig(
        blur_ksize=1,
        binary_threshold=127,
        min_area=80.0,
        max_area=2000.0,
        min_circularity=0.55,
        reject_border=True,
        roi_radius=None,
    )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def binarize(image: np.ndarray, config: Optional[PinDetectionConfig] = None) -> np.ndarray:
    """Return a binary image where pins are white (255)."""
    config = config or PinDetectionConfig()
    gray = _to_gray(image)

    k = config.blur_ksize
    if k > 1:
        if k % 2 == 0:
            k += 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    if config.adaptive:
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            2,
        )
    else:
        _, binary = cv2.threshold(gray, config.binary_threshold, 255, cv2.THRESH_BINARY)

    # Ensure pins are white.
    if config.dark_on_light:
        binary = cv2.bitwise_not(binary)
    if config.invert:
        binary = cv2.bitwise_not(binary)

    # Clean small noise while keeping pin blobs.
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    return binary


def _touches_border(contour: np.ndarray, width: int, height: int) -> bool:
    xs = contour[:, 0, 0]
    ys = contour[:, 0, 1]
    return bool(
        xs.min() <= 0
        or ys.min() <= 0
        or xs.max() >= width - 1
        or ys.max() >= height - 1
    )


def detect_pins(
    image: np.ndarray,
    config: Optional[PinDetectionConfig] = None,
) -> np.ndarray:
    """Detect pin centroids.

    Parameters
    ----------
    image:
        Grayscale, BGR, or already-binary tactile frame.
    config:
        Detection hyperparameters.

    Returns
    -------
    pins:
        Array of shape (N, 2) with columns (x, y) in pixel coordinates.
        Sorted by y then x for stable ordering on the unloaded reference frame.
    """
    config = config or PinDetectionConfig()
    binary = binarize(image, config)
    height, width = binary.shape[:2]

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centers: list[tuple[float, float]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < config.min_area or area > config.max_area:
            continue

        if config.reject_border and _touches_border(contour, width, height):
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < config.min_circularity:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        centers.append((cx, cy))

    if not centers:
        return np.zeros((0, 2), dtype=np.float64)

    pins = np.asarray(centers, dtype=np.float64)

    if config.roi_radius is not None:
        image_center = np.array([width / 2.0, height / 2.0], dtype=np.float64)
        radii = np.linalg.norm(pins - image_center, axis=1)
        pins = pins[radii <= float(config.roi_radius)]

    if len(pins) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    order = np.lexsort((pins[:, 0], pins[:, 1]))
    return pins[order]
