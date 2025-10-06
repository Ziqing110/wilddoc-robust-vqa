from __future__ import annotations

import numpy as np
import pytest

from wilddoc.robustness import (
    apply_gaussian_blur,
    adjust_brightness,
    apply_perspective_distortion,
    apply_degradation,
    evaluate_robustness_rows,
)


def _dummy_image() -> np.ndarray:
    # Small 3-channel image with nontrivial values.
    return np.array(
        [
            [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
            [[100, 110, 120], [130, 140, 150], [160, 170, 180]],
            [[190, 200, 210], [220, 230, 240], [250, 250, 250]],
        ],
        dtype=np.uint8,
    )


def test_image_degradation_shape_preserved():
    img = _dummy_image()
    out = apply_degradation(
        img, blur_sigma=1.0, brightness_factor=0.8, perspective_strength=0.5
    )
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_adjust_brightness_invalid_factor():
    img = _dummy_image()
    with pytest.raises(ValueError):
        adjust_brightness(img, factor=0.0)


def test_noop_paths_return_copy():
    img = _dummy_image()
    b = apply_gaussian_blur(img, sigma=0.0)
    p = apply_perspective_distortion(img, strength=0.0)
    assert np.array_equal(b, img)
    assert np.array_equal(p, img)
    assert b is not img
    assert p is not img


def test_evaluate_robustness_rows_grouped():
    rows = [
        {"condition": "clean", "pred_answer": "Yes", "answer": "Yes"},
        {"condition": "blur", "pred_answer": "No", "answer": "Yes"},
        {"condition": "blur", "pred_answer": "A", "answer": "A"},
    ]
    report = evaluate_robustness_rows(rows)

    assert set(report.keys()) == {"overall", "by_condition"}
    assert set(report["by_condition"].keys()) == {"blur", "clean"}
    assert report["overall"]["em"] == pytest.approx(2.0 / 3.0, rel=1e-6)
    assert report["by_condition"]["clean"]["em"] == 1.0
    assert report["by_condition"]["blur"]["em"] == pytest.approx(0.5, rel=1e-6)

