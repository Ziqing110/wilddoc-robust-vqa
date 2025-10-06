from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np

from .vqa import evaluate_vqa_predictions


def apply_gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Apply Gaussian blur; returns image unchanged when sigma <= 0.
    """
    if sigma <= 0:
        return image.copy()
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """
    Adjust brightness by scaling pixel intensities.
    """
    if factor <= 0:
        raise ValueError("brightness factor must be > 0")
    out = image.astype(np.float32) * factor
    out = np.clip(out, 0, 255)
    return out.astype(np.uint8)


def apply_perspective_distortion(image: np.ndarray, strength: float) -> np.ndarray:
    """
    Apply a deterministic perspective distortion.

    strength in [0, 1] where 0 means no distortion.
    """
    if strength <= 0:
        return image.copy()
    h, w = image.shape[:2]
    margin_x = int(w * 0.15 * min(strength, 1.0))
    margin_y = int(h * 0.15 * min(strength, 1.0))

    src = np.float32(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
    )
    dst = np.float32(
        [
            [margin_x, margin_y],
            [w - 1 - margin_x, 0],
            [w - 1, h - 1 - margin_y],
            [0, h - 1],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h))


def apply_degradation(
    image: np.ndarray,
    blur_sigma: float = 0.0,
    brightness_factor: float = 1.0,
    perspective_strength: float = 0.0,
) -> np.ndarray:
    """
    Apply degradations in sequence: perspective -> blur -> brightness.
    """
    out = apply_perspective_distortion(image, strength=perspective_strength)
    out = apply_gaussian_blur(out, sigma=blur_sigma)
    out = adjust_brightness(out, factor=brightness_factor)
    return out


def evaluate_robustness_rows(
    rows: Iterable[dict[str, Any]],
    condition_key: str = "condition",
) -> dict[str, Any]:
    """
    Evaluate EM/F1 overall and per condition from prediction rows.

    Expected columns per row:
    - `answer`
    - `pred_answer`
    - condition column (default `condition`)
    """
    row_list = list(rows)
    overall = evaluate_vqa_predictions(row_list)

    by_condition: dict[str, dict[str, float]] = {}
    conditions = sorted(
        {str(r.get(condition_key, "clean")) for r in row_list}
    )
    for c in conditions:
        sub = [r for r in row_list if str(r.get(condition_key, "clean")) == c]
        by_condition[c] = evaluate_vqa_predictions(sub)

    return {"overall": overall, "by_condition": by_condition}


def run_robustness_experiment(
    model: Any,
    retriever: Any,
    dataset: Any,
    blur_levels: list[float] | None = None,
    brightness_factors: list[float] | None = None,
    perspective_strengths: list[float] | None = None,
) -> Any:
    """
    Placeholder pipeline entrypoint for full robustness experiments.

    This function is intentionally lightweight for now. The current repository
    supports CSV-based robustness evaluation through `evaluate_robustness_rows`.
    """
    raise NotImplementedError(
        "Use evaluate_robustness_rows for CSV-based evaluation in this version."
    )

