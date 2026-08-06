from __future__ import annotations

import numpy as np
import pytest

from digitac_force.calibrate import fit_total_fz_gain
from digitac_force.detect import PinDetectionConfig, detect_pins, digitac_binary_config
from digitac_force.force import distribute_total_fz, estimate_relative_fz
from digitac_force.match import match_pins
from digitac_force.pipeline import estimate_pin_forces
from digitac_force.synthetic import make_pair

import cv2


def test_detect_and_match_synthetic_pins():
    data = make_pair(seed=1)
    cfg = PinDetectionConfig(
        binary_threshold=50,
        min_area=2,
        max_area=200,
        reject_border=False,
    )
    ref = detect_pins(data["reference_image"], cfg)
    cur = detect_pins(data["pressed_image"], cfg)
    assert len(ref) > 20
    matched = match_pins(ref, cur, max_distance=30)
    assert len(matched.reference) > 20
    assert matched.magnitudes.mean() >= 0


def test_pipeline_distributes_total_fz():
    data = make_pair(total_fz=4.0, seed=2)
    result = estimate_pin_forces(
        data["reference_image"],
        data["pressed_image"],
        total_fz=4.0,
        method="hybrid",
        detection=PinDetectionConfig(
            binary_threshold=50,
            min_area=2,
            max_area=200,
            reject_border=False,
        ),
    )
    assert result.force.calibrated
    assert result.force.fz.sum() == pytest.approx(4.0, rel=1e-6)
    assert result.force.fz.max() > 0


def test_relative_methods_run():
    data = make_pair(seed=3)
    ref = data["reference_pins"]
    cur = data["pressed_pins"]
    mags = np.linalg.norm(cur - ref, axis=1)
    for method in ("displacement", "voronoi", "hybrid"):
        est = estimate_relative_fz(ref, cur, mags, method=method, image_shape=(240, 320))
        assert len(est.fz) == len(ref)
        assert est.weights.sum() == pytest.approx(1.0, rel=1e-6)


def test_distribute_rejects_negative_total():
    data = make_pair(seed=4)
    mags = np.linalg.norm(data["pressed_pins"] - data["reference_pins"], axis=1)
    rel = estimate_relative_fz(
        data["reference_pins"], data["pressed_pins"], mags, method="displacement"
    )
    with pytest.raises(ValueError):
        distribute_total_fz(rel, -1.0)


def test_gain_model_predicts_nonnegative():
    pairs = []
    labels = []
    for i, fz in enumerate([1.0, 2.0, 3.5, 5.0]):
        data = make_pair(total_fz=fz, indent_strength=4.0 + i * 2.0, seed=10 + i)
        result = estimate_pin_forces(
            data["reference_image"],
            data["pressed_image"],
            detection=PinDetectionConfig(
                binary_threshold=50,
                min_area=2,
                max_area=200,
                reject_border=False,
            ),
        )
        pairs.append(result)
        labels.append(fz)
    model = fit_total_fz_gain(pairs, labels)
    pred = model.predict_total_fz(pairs[-1])
    assert pred >= 0
    pin_fz = model.predict_pin_fz(pairs[-1])
    assert pin_fz.sum() == pytest.approx(pred, rel=1e-6)


def test_digitac_binary_config_rejects_border_noise():
    # One real pin-like blob away from the border + a border streak.
    img = np.zeros((120, 160), dtype=np.uint8)
    cv2 = __import__("cv2")
    cv2.circle(img, (80, 60), 8, 255, -1)
    img[0:5, :] = 255
    pins = detect_pins(img, digitac_binary_config())
    assert len(pins) == 1
    assert abs(pins[0, 0] - 80) < 2
    assert abs(pins[0, 1] - 60) < 2


def test_remove_global_drift_zeros_uniform_shift():
    data = make_pair(seed=7, indent_strength=0.0)
    # Pure translation of all pins should not create force after drift removal.
    shifted = data["reference_pins"] + np.array([5.0, -3.0])
    matched = match_pins(
        data["reference_pins"], shifted, max_distance=20, remove_global_drift=True
    )
    assert matched.magnitudes.max() == pytest.approx(0.0, abs=1e-6)


def test_detect_and_match_synthetic_pins():
    data = make_pair(seed=1)
    cfg = PinDetectionConfig(binary_threshold=50, min_area=2, max_area=200)
    ref = detect_pins(data["reference_image"], cfg)
    cur = detect_pins(data["pressed_image"], cfg)
    assert len(ref) > 20
    matched = match_pins(ref, cur, max_distance=30)
    assert len(matched.reference) > 20
    assert matched.magnitudes.mean() > 0


def test_pipeline_distributes_total_fz():
    data = make_pair(total_fz=4.0, seed=2)
    result = estimate_pin_forces(
        data["reference_image"],
        data["pressed_image"],
        total_fz=4.0,
        method="hybrid",
        detection=PinDetectionConfig(binary_threshold=50, min_area=2, max_area=200),
    )
    assert result.force.calibrated
    assert result.force.fz.sum() == pytest.approx(4.0, rel=1e-6)
    assert result.force.fz.max() > 0


def test_relative_methods_run():
    data = make_pair(seed=3)
    ref = data["reference_pins"]
    cur = data["pressed_pins"]
    mags = np.linalg.norm(cur - ref, axis=1)
    for method in ("displacement", "voronoi", "hybrid"):
        est = estimate_relative_fz(ref, cur, mags, method=method, image_shape=(240, 320))
        assert len(est.fz) == len(ref)
        assert est.weights.sum() == pytest.approx(1.0, rel=1e-6)


def test_distribute_rejects_negative_total():
    data = make_pair(seed=4)
    mags = np.linalg.norm(data["pressed_pins"] - data["reference_pins"], axis=1)
    rel = estimate_relative_fz(
        data["reference_pins"], data["pressed_pins"], mags, method="displacement"
    )
    with pytest.raises(ValueError):
        distribute_total_fz(rel, -1.0)


def test_gain_model_predicts_nonnegative():
    pairs = []
    labels = []
    for i, fz in enumerate([1.0, 2.0, 3.5, 5.0]):
        data = make_pair(total_fz=fz, indent_strength=4.0 + i * 2.0, seed=10 + i)
        result = estimate_pin_forces(
            data["reference_image"],
            data["pressed_image"],
            detection=PinDetectionConfig(binary_threshold=50, min_area=2, max_area=200),
        )
        pairs.append(result)
        labels.append(fz)
    model = fit_total_fz_gain(pairs, labels)
    pred = model.predict_total_fz(pairs[-1])
    assert pred >= 0
    pin_fz = model.predict_pin_fz(pairs[-1])
    assert pin_fz.sum() == pytest.approx(pred, rel=1e-6)
