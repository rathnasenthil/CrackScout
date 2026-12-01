"""Pixel scores for binary crack masks.

Foreground is 255 and background is 0, the same encoding as DeepCrack.
These functions do not change the arrays they receive.

CS-007 scoring convention (Phase 1 repair):

- F1 = 2TP / (2TP + FP + FN). When the denominator is zero, F1 is 0.
- IoU = TP / (TP + FP + FN). When the union is empty, IoU is 0.
- Precision is undefined (None) when TP + FP = 0.
- Recall is undefined (None) when TP + FN = 0 (empty ground truth).
- Empty prediction with ground-truth cracks: F1 = 0, IoU = 0,
  precision undefined, recall = 0.
- Both masks empty: F1 = 0, IoU = 0, precision and recall undefined.
  The row is marked both_empty. Historical CS-003 outputs used a different
  both-empty convention (scores of 1); those files are left unchanged.

Undefined scores stay blank in CSVs. Macro means skip them and report how
many images were skipped. They are not replaced with 0 unless a documented
aggregation policy requires it.
"""

import numpy as np

FOREGROUND = 255


def binary_counts(ground_truth: np.ndarray, prediction: np.ndarray) -> dict[str, int]:
    """Count true positives, false positives, and false negatives.

    Both arrays must be single-channel uint8 masks of equal shape, containing
    only 0 and 255. The arrays are not resized or inverted.
    """
    _require_binary_mask(ground_truth, "ground truth")
    _require_binary_mask(prediction, "prediction")
    if ground_truth.shape != prediction.shape:
        raise ValueError(
            "Ground truth and prediction dimensions differ: "
            f"ground truth {ground_truth.shape}, prediction {prediction.shape}"
        )
    gt_crack = ground_truth == FOREGROUND
    pred_crack = prediction == FOREGROUND
    tp = int(np.count_nonzero(gt_crack & pred_crack))
    fp = int(np.count_nonzero(~gt_crack & pred_crack))
    fn = int(np.count_nonzero(gt_crack & ~pred_crack))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_crack_pixels": tp + fn,
        "pred_crack_pixels": tp + fp,
    }


def scores_from_counts(tp: int, fp: int, fn: int) -> dict[str, float | str | None]:
    """Turn pixel counts into precision, recall, F1, and IoU."""
    both_empty = tp == 0 and fp == 0 and fn == 0
    f1_den = 2 * tp + fp + fn
    f1 = 0.0 if f1_den == 0 else (2.0 * tp) / f1_den
    union = tp + fp + fn
    iou = 0.0 if union == 0 else tp / union
    precision = None if (tp + fp) == 0 else tp / (tp + fp)
    recall = None if (tp + fn) == 0 else tp / (tp + fn)

    undefined = []
    if precision is None:
        undefined.append("precision")
    if recall is None:
        undefined.append("recall")
    if both_empty:
        zero_denominator = "both_empty"
    elif not undefined:
        zero_denominator = "none"
    else:
        zero_denominator = "undefined:" + "+".join(undefined)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "zero_denominator": zero_denominator,
    }


def _require_binary_mask(mask: np.ndarray, name: str) -> None:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(f"Expected a single-channel uint8 {name} mask")
    values = np.unique(mask)
    if not set(int(value) for value in values.tolist()).issubset({0, FOREGROUND}):
        shown = ", ".join(str(int(value)) for value in values.tolist())
        raise ValueError(f"{name.capitalize()} mask contains values other than 0 and 255: {shown}")
