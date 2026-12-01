"""CS-007 Phase 1 methodological repair.

Historical CS-003 through CS-006 outputs are left unchanged. This module writes
only to a new CS-007 directory. DeepCrack test numbers remain exploratory.

Repairs:
- Recompute F1/IoU from stored TP/FP/FN with the CS-007 empty-prediction rule.
- Training-only method-specific Q25 failure cutoffs with failure = (F1 <= Q25).
- Nested image-grouped cross-validation for abstention (Protocol v1.1).
- Selection-aware bootstrap (threshold re-selected inside each replicate).
- Train/test duplicate and near-duplicate audit.
- Ground-truth crack-fraction stratification (evaluation only).

Risk-model outputs are labelled predicted failure risk scores, not calibrated
probabilities.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

from crackscout.deepcrack_dataset import default_dataset_root, list_pairs
from crackscout.failure_analysis import linear_percentile
from crackscout.image_quality import FEATURE_NAMES
from crackscout.metrics import scores_from_counts
from crackscout.reliability_prediction import (
    METHODS,
    RANDOM_SEED,
    apply_medians,
    apply_scaler,
    assign_folds,
    fit_logistic,
    fit_medians,
    fit_scaler,
    label_failure,
    predict_logistic,
    predictor_matrix,
)

MINIMUM_COVERAGE = 0.70
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
N_BOOTSTRAP_DEFAULT = 50
N_RANDOM_TRIALS = 1000
MATCHED_COVERAGES = (0.70, 0.80, 0.90, 1.00)
CRACK_FRACTION_LABELS = ("q1_low", "q2", "q3", "q4_high")
NEAR_DUP_HAMMING_MAX = 5
AHASH_SIZE = 8

PROTOCOL = (
    "CS-007 Phase 1 repair. Segmentation defaults are unchanged. "
    "Per-image F1 and IoU are recomputed from stored TP/FP/FN with "
    "F1 = 2TP/(2TP+FP+FN) (0 if the denominator is zero) and "
    "IoU = TP/(TP+FP+FN) (0 if the union is empty). "
    "Failure = (F1 <= training-partition Q25) with linear interpolation; "
    "ties at the cutoff are counted as failures, so prevalence need not be "
    "exactly 25%. Nested image-grouped 5x5 CV: outer fold held out; "
    "inner OOF risk scores from the CS-005 logistic specification; "
    "imputation and scaling fit on each inner training fold only; "
    "failure cutoffs computed on each fitting partition only. "
    "Operating point: among thresholds with coverage >= 0.70, choose the "
    "lowest accepted-image mean loss (loss = 1 - F1); ties prefer higher "
    "coverage then lower threshold; if none qualify, report ineligible. "
    "Accept when risk score is strictly below the threshold. "
    "Primary outer outcome is mean loss; secondary is quartile failure risk. "
    "Selection-aware bootstrap resamples training image identities and "
    "re-runs nested selection. Oracle ranking by true loss is unattainable. "
    "Ground-truth crack fraction is an evaluation variable only. "
    "DeepCrack test results are exploratory."
)


def recompute_scores_from_counts(tp: int, fp: int, fn: int) -> dict[str, float | str | None]:
    """Apply the CS-007 metric convention to stored confusion counts."""
    return scores_from_counts(int(tp), int(fp), int(fn))


def training_q25_cutoff(f1_values: list[float]) -> float:
    """Linear 25th percentile of defined F1 on the permitted training partition."""
    defined = [float(value) for value in f1_values if value is not None]
    if len(defined) < 4:
        raise ValueError("Need at least four defined F1 scores for a Q25 cutoff.")
    return float(linear_percentile(defined, 25))


def label_failures_with_cutoff(f1_values: list[float], cutoff: float) -> list[int]:
    """failure = (F1 <= cutoff). Under CS-007, F1 is always defined after repair."""
    labels = []
    for value in f1_values:
        failure, _reason = label_failure(float(value), cutoff)
        labels.append(int(failure))
    return labels


def image_loss(f1: float) -> float:
    """Continuous selective-prediction loss: 1 - F1."""
    return 1.0 - float(f1)


def load_historical_per_image(path: str | Path) -> list[dict[str, object]]:
    """Load CS-003 per-image rows and recompute scores; leave the file unchanged."""
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            tp = int(raw["tp"])
            fp = int(raw["fp"])
            fn = int(raw["fn"])
            scores = recompute_scores_from_counts(tp, fp, fn)
            height = int(raw["height"])
            width = int(raw["width"])
            gt = int(raw["gt_crack_pixels"])
            rows.append(
                {
                    "split": raw["split"].strip(),
                    "stem": raw["stem"].strip(),
                    "method": raw["method"].strip(),
                    "parameters": raw["parameters"].strip(),
                    "height": height,
                    "width": width,
                    "status": raw["status"].strip(),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "gt_crack_pixels": gt,
                    "pred_crack_pixels": int(raw["pred_crack_pixels"]),
                    "precision": scores["precision"],
                    "recall": scores["recall"],
                    "f1": float(scores["f1"]),
                    "iou": float(scores["iou"]),
                    "zero_denominator": scores["zero_denominator"],
                    "loss": image_loss(float(scores["f1"])),
                    "ground_truth_crack_fraction": gt / float(height * width),
                    "historical_f1": None if raw["f1"].strip() == "" else float(raw["f1"]),
                }
            )
    return rows


def load_quality_features(path: str | Path) -> dict[tuple[str, str], dict[str, float | None]]:
    """Map (split, stem) to the six quality features (one row per image)."""
    by_key: dict[tuple[str, str], dict[str, float | None]] = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            key = (raw["split"].strip(), raw["stem"].strip())
            if key in by_key:
                continue
            features: dict[str, float | None] = {}
            for name in FEATURE_NAMES:
                text = raw[name].strip()
                features[name] = None if text == "" else float(text)
            by_key[key] = features
    return by_key


def join_features(
    metric_rows: list[dict[str, object]],
    features: dict[tuple[str, str], dict[str, float | None]],
) -> list[dict[str, object]]:
    joined = []
    for row in metric_rows:
        key = (str(row["split"]), str(row["stem"]))
        if key not in features:
            raise ValueError(f"Missing quality features for {key}.")
        joined.append({**row, **features[key]})
    return joined


def _fit_logistic_on_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    """Fit the CS-005 logistic specification on failure labels already attached."""
    if any(str(row["split"]) != "train" for row in rows):
        raise ValueError("Logistic fitting received a non-training row.")
    ordered = sorted(rows, key=lambda row: str(row["stem"]))
    labels = np.asarray([int(row["failure"]) for row in ordered], dtype=np.int64)
    matrix = predictor_matrix(ordered)
    medians = fit_medians(matrix)
    imputed = apply_medians(matrix, medians)
    means, scale = fit_scaler(imputed)
    scaled = apply_scaler(imputed, means, scale)
    logistic = fit_logistic(scaled, labels)
    return {
        "medians": medians,
        "means": means,
        "scale": scale,
        "logistic": logistic,
        "stems": [str(row["stem"]) for row in ordered],
    }


def _score_rows(model: dict[str, object], rows: list[dict[str, object]]) -> np.ndarray:
    ordered = sorted(rows, key=lambda row: str(row["stem"]))
    matrix = predictor_matrix(ordered)
    imputed = apply_medians(matrix, np.asarray(model["medians"]))
    scaled = apply_scaler(imputed, np.asarray(model["means"]), np.asarray(model["scale"]))
    scores = predict_logistic(model["logistic"], scaled)
    by_stem = {
        str(row["stem"]): float(score)
        for row, score in zip(ordered, scores.tolist())
    }
    return np.asarray([by_stem[str(row["stem"])] for row in rows], dtype=np.float64)


def attach_partition_failures(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], float]:
    """Compute Q25 on these rows only and attach failure labels."""
    cutoff = training_q25_cutoff([float(row["f1"]) for row in rows])
    labelled = []
    for row in rows:
        failure, reason = label_failure(float(row["f1"]), cutoff)
        labelled.append({**row, "failure": int(failure), "failure_reason": reason, "failure_cutoff": cutoff})
    return labelled, cutoff


def inner_oof_risk_scores(
    rows: list[dict[str, object]],
    n_folds: int = N_INNER_FOLDS,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Out-of-fold risk scores with fold-local failure cutoffs and preprocessing.

    Folds are assigned by group_key so bootstrap clones of the same source image
    stay on one side of an inner split.
    """
    groups = sorted({group_key(row) for row in rows})
    folds = assign_folds(groups, n_folds, seed)
    scores: dict[str, float] = {}
    for fold in range(n_folds):
        train = [row for row in rows if folds[group_key(row)] != fold]
        held = [row for row in rows if folds[group_key(row)] == fold]
        labelled_train, _cutoff = attach_partition_failures(train)
        model = _fit_logistic_on_rows(labelled_train)
        # Score held rows without using their labels for fitting.
        held_for_score = [{**row, "failure": 0} for row in held]
        probabilities = _score_rows(model, held_for_score)
        for row, probability in zip(held, probabilities.tolist()):
            scores[str(row["stem"])] = float(probability)
    return scores


def outcome_at_threshold(
    rows: list[dict[str, object]],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Selective metrics at one threshold. Accept when score < threshold."""
    if len(rows) != len(scores):
        raise ValueError("Rows and scores have different lengths.")
    accepted = scores < float(threshold)
    n = len(rows)
    n_accepted = int(np.sum(accepted))
    losses = np.asarray([float(row["loss"]) for row in rows], dtype=np.float64)
    failures = np.asarray([int(row.get("failure", 0)) for row in rows], dtype=np.int64)
    always_loss = float(np.mean(losses)) if n else None
    always_fail = float(np.mean(failures)) if n else None
    if n_accepted == 0:
        accepted_loss = None
        accepted_fail = None
        loss_reduction = None
        fail_reduction = None
    else:
        accepted_loss = float(np.mean(losses[accepted]))
        accepted_fail = float(np.mean(failures[accepted]))
        loss_reduction = None if always_loss is None else always_loss - accepted_loss
        fail_reduction = None if always_fail is None else always_fail - accepted_fail
    n_failures = int(np.sum(failures))
    accepted_failures = int(np.sum(accepted & (failures == 1)))
    return {
        "threshold": float(threshold),
        "n": n,
        "n_accepted": n_accepted,
        "n_abstained": n - n_accepted,
        "coverage": n_accepted / n if n else None,
        "mean_loss_accepted": accepted_loss,
        "mean_loss_always": always_loss,
        "absolute_loss_reduction": loss_reduction,
        "failure_risk_accepted": accepted_fail,
        "failure_risk_always": always_fail,
        "absolute_failure_reduction": fail_reduction,
        "n_failures": n_failures,
        "n_accepted_failures": accepted_failures,
        "n_abstained_failures": n_failures - accepted_failures,
        "justified": n_accepted > 0 and (n_accepted / n) + 1e-15 >= MINIMUM_COVERAGE,
    }


def group_key(row: dict[str, object]) -> str:
    """Image identity for grouping. Bootstrap clones share source_stem."""
    if row.get("source_stem") is not None:
        return str(row["source_stem"])
    return str(row["stem"])


def select_threshold_min_loss(
    rows: list[dict[str, object]],
    scores: np.ndarray,
    minimum_coverage: float = MINIMUM_COVERAGE,
) -> dict[str, object]:
    """Exploratory secondary rule: min accepted mean loss among coverage >= minimum_coverage.

    This is NOT research_protocol.md §7. The protocol-conforming primary rule is
    select_threshold_min_failure_risk.
    """
    if any(str(row["split"]) != "train" for row in rows):
        raise ValueError("Threshold selection received a non-training row.")
    candidates = sorted(set(float(value) for value in scores.tolist()))
    best: dict[str, object] | None = None
    best_key: tuple[float, float, float] | None = None
    eligible = 0
    for threshold in candidates:
        stats = outcome_at_threshold(rows, scores, threshold)
        if stats["coverage"] is None or float(stats["coverage"]) + 1e-15 < minimum_coverage:
            continue
        if stats["mean_loss_accepted"] is None:
            continue
        eligible += 1
        # Minimize loss; then maximize coverage; then prefer lower threshold.
        key = (
            -float(stats["mean_loss_accepted"]),
            float(stats["coverage"]),
            -float(threshold),
        )
        if best_key is None or key > best_key:
            best_key = key
            best = stats
    return {
        "justified": best is not None,
        "threshold": None if best is None else float(best["threshold"]),
        "training_outcome": best,
        "candidates_examined": len(candidates),
        "candidates_eligible": eligible,
        "minimum_coverage": minimum_coverage,
        "selection_objective": "mean_loss",
        "notes": (
            "No eligible threshold at the pre-specified coverage."
            if best is None
            else "Selected by minimum accepted mean loss; ties prefer higher coverage then lower threshold. Exploratory secondary objective."
        ),
    }


def select_threshold_min_failure_risk(
    rows: list[dict[str, object]],
    scores: np.ndarray,
    minimum_coverage: float = MINIMUM_COVERAGE,
) -> dict[str, object]:
    """research_protocol.md §7: min accepted failure proportion, coverage >= 70%.

    Ties prefer greater coverage, then lower threshold. Inner labels only.
    """
    if any(str(row["split"]) != "train" for row in rows):
        raise ValueError("Threshold selection received a non-training row.")
    candidates = sorted(set(float(value) for value in scores.tolist()))
    best: dict[str, object] | None = None
    best_key: tuple[float, float, float] | None = None
    eligible = 0
    for threshold in candidates:
        stats = outcome_at_threshold(rows, scores, threshold)
        if stats["coverage"] is None or float(stats["coverage"]) + 1e-15 < minimum_coverage:
            continue
        if stats["failure_risk_accepted"] is None:
            continue
        eligible += 1
        key = (
            -float(stats["failure_risk_accepted"]),
            float(stats["coverage"]),
            -float(threshold),
        )
        if best_key is None or key > best_key:
            best_key = key
            best = stats
    return {
        "justified": best is not None,
        "threshold": None if best is None else float(best["threshold"]),
        "training_outcome": best,
        "candidates_examined": len(candidates),
        "candidates_eligible": eligible,
        "minimum_coverage": minimum_coverage,
        "selection_objective": "failure_proportion",
        "notes": (
            "No eligible threshold at the pre-specified coverage."
            if best is None
            else "Selected by minimum accepted failure proportion (protocol §7); ties prefer higher coverage then lower threshold."
        ),
    }


def evaluate_outer_fold(
    inner_rows: list[dict[str, object]],
    outer_rows: list[dict[str, object]],
    *,
    n_inner_folds: int = N_INNER_FOLDS,
    seed: int = RANDOM_SEED,
    selection_fn=select_threshold_min_loss,
) -> dict[str, object]:
    """Select on inner complement only; score the outer fold without using its labels for selection."""
    if any(str(row["split"]) != "train" for row in [*inner_rows, *outer_rows]):
        raise ValueError("Outer-fold validation received a non-training row.")
    inner_groups = {group_key(row) for row in inner_rows}
    outer_groups = {group_key(row) for row in outer_rows}
    if inner_groups & outer_groups:
        raise ValueError("An image identity appears on both sides of an outer fold.")
    oof = inner_oof_risk_scores(inner_rows, n_inner_folds, seed)
    scored_inner = [{**row, "risk_score": oof[str(row["stem"])]} for row in inner_rows]
    # Attach failures on the inner partition for secondary reporting during selection diagnostics.
    labelled_inner, inner_cutoff = attach_partition_failures(scored_inner)
    scores = np.asarray([float(row["risk_score"]) for row in labelled_inner], dtype=np.float64)
    selection = selection_fn(labelled_inner, scores)
    # Outer labels for evaluation use the inner-complement cutoff (no outer leakage into cutoff).
    outer_labelled = []
    for row in outer_rows:
        failure, reason = label_failure(float(row["f1"]), inner_cutoff)
        outer_labelled.append({**row, "failure": int(failure), "failure_reason": reason, "failure_cutoff": inner_cutoff})
    record: dict[str, object] = {
        "justified": bool(selection["justified"]),
        "threshold": selection["threshold"],
        "inner_failure_cutoff": inner_cutoff,
        "n_inner": len(inner_rows),
        "n_outer": len(outer_rows),
        "candidates_eligible": selection["candidates_eligible"],
        "selection_objective": selection.get("selection_objective", "mean_loss"),
        "status": "selected" if selection["justified"] else "ineligible",
        "notes": selection["notes"],
    }
    if not selection["justified"] or selection["threshold"] is None:
        always = outcome_at_threshold(
            outer_labelled,
            np.full(len(outer_labelled), 2.0),
            3.0,
        )
        record.update(
            {
                "coverage": None,
                "mean_loss_accepted": None,
                "mean_loss_always": always["mean_loss_always"],
                "absolute_loss_reduction": None,
                "failure_risk_accepted": None,
                "failure_risk_always": always["failure_risk_always"],
                "n_accepted": None,
                "n_accepted_failures": None,
            }
        )
        return record
    labelled_fit, _ = attach_partition_failures(inner_rows)
    model = _fit_logistic_on_rows(labelled_fit)
    outer_scores = _score_rows(model, [{**row, "failure": 0} for row in outer_labelled])
    outcome = outcome_at_threshold(outer_labelled, outer_scores, float(selection["threshold"]))
    # Keep the selection justification; outer coverage may fall below 0.70.
    outcome_justified = bool(outcome.pop("justified"))
    record.update(outcome)
    record["outer_coverage_meets_minimum"] = outcome_justified
    record["justified"] = True
    record["status"] = "selected"
    record["outer_scores"] = outer_scores
    record["outer_rows"] = outer_labelled
    return record


def nested_cv_validation(
    rows: list[dict[str, object]],
    fold_by_stem: dict[str, int] | None = None,
    *,
    methods: tuple[str, ...] = METHODS,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
    seed: int = RANDOM_SEED,
    selection_fn=select_threshold_min_loss,
) -> list[dict[str, object]]:
    """Full nested evaluation on training images only."""
    train = [row for row in rows if row["split"] == "train"]
    if fold_by_stem is None:
        stems = sorted({str(row["stem"]) for row in train})
        fold_by_stem = assign_folds(stems, n_outer, seed)
    results = []
    for method in methods:
        method_rows = [row for row in train if row["method"] == method]
        pooled_losses: list[float] = []
        pooled_accepted: list[bool] = []
        pooled_failures: list[int] = []
        for fold in range(n_outer):
            inner = [row for row in method_rows if fold_by_stem[str(row["stem"])] != fold]
            outer = [row for row in method_rows if fold_by_stem[str(row["stem"])] == fold]
            evaluated = evaluate_outer_fold(
                inner,
                outer,
                n_inner_folds=n_inner,
                seed=seed,
                selection_fn=selection_fn,
            )
            evaluated["method"] = method
            evaluated["fold"] = fold
            public = {
                key: value
                for key, value in evaluated.items()
                if key not in {"outer_scores", "outer_rows"}
            }
            results.append(public)
            if evaluated["justified"] and evaluated.get("outer_scores") is not None:
                scores = np.asarray(evaluated["outer_scores"], dtype=np.float64)
                accepted = scores < float(evaluated["threshold"])
                for row, keep in zip(evaluated["outer_rows"], accepted.tolist()):
                    pooled_losses.append(float(row["loss"]))
                    pooled_accepted.append(bool(keep))
                    pooled_failures.append(int(row["failure"]))
        results.append(
            _pooled_summary(method, pooled_losses, pooled_accepted, pooled_failures, len(method_rows))
        )
    return results


def count_outer_coverage_shortfalls(nested_results: list[dict[str, object]]) -> dict[str, object]:
    """Tally outer folds whose realized coverage is below the 70% inner constraint."""
    folds = [
        row
        for row in nested_results
        if row.get("fold") != "pooled" and row.get("coverage") is not None
    ]
    below = [row for row in folds if float(row["coverage"]) + 1e-15 < MINIMUM_COVERAGE]
    by_method: dict[str, list[dict[str, object]]] = {}
    for row in below:
        by_method.setdefault(str(row["method"]), []).append(row)
    pooled = [row for row in nested_results if row.get("fold") == "pooled"]
    return {
        "n_outer_folds": len(folds),
        "n_below_minimum_realized_coverage": len(below),
        "below_folds": [
            {
                "method": row["method"],
                "fold": row["fold"],
                "coverage": row["coverage"],
                "outer_coverage_meets_minimum": row.get("outer_coverage_meets_minimum"),
            }
            for row in below
        ],
        "pooled_coverages": {
            str(row["method"]): row.get("coverage") for row in pooled
        },
        "notes": (
            "The 70% rule is an inner-selection constraint. Outer realized coverage may fall below 0.70 "
            "even when the inner rule was eligible."
        ),
    }


def _pooled_summary(
    method: str,
    losses: list[float],
    accepted: list[bool],
    failures: list[int],
    n_training: int,
) -> dict[str, object]:
    if not losses:
        return {
            "method": method,
            "fold": "pooled",
            "status": "no_selected_folds",
            "justified": False,
            "n_outer": 0,
            "n_training_images": n_training,
            "coverage": None,
            "mean_loss_accepted": None,
            "mean_loss_always": None,
            "absolute_loss_reduction": None,
            "failure_risk_accepted": None,
            "failure_risk_always": None,
            "n_accepted": None,
            "n_accepted_failures": None,
            "notes": "No outer fold produced an eligible threshold.",
        }
    loss_arr = np.asarray(losses, dtype=np.float64)
    acc = np.asarray(accepted, dtype=bool)
    fail = np.asarray(failures, dtype=np.int64)
    n = len(loss_arr)
    n_accepted = int(np.sum(acc))
    always_loss = float(np.mean(loss_arr))
    always_fail = float(np.mean(fail))
    accepted_loss = float(np.mean(loss_arr[acc])) if n_accepted else None
    accepted_fail = float(np.mean(fail[acc])) if n_accepted else None
    return {
        "method": method,
        "fold": "pooled",
        "status": "pooled_selected_folds",
        "justified": True,
        "n_outer": n,
        "n_training_images": n_training,
        "coverage": n_accepted / n,
        "mean_loss_accepted": accepted_loss,
        "mean_loss_always": always_loss,
        "absolute_loss_reduction": None if accepted_loss is None else always_loss - accepted_loss,
        "failure_risk_accepted": accepted_fail,
        "failure_risk_always": always_fail,
        "absolute_failure_reduction": None if accepted_fail is None else always_fail - accepted_fail,
        "n_accepted": n_accepted,
        "n_accepted_failures": int(np.sum(acc & (fail == 1))),
        "n_failures": int(np.sum(fail)),
        "notes": "Each training image from an eligible outer fold is counted once. Fold estimates are dependent.",
    }


def risk_coverage_curve(
    rows: list[dict[str, object]],
    scores: np.ndarray,
) -> tuple[list[dict[str, object]], float | None]:
    """Build a risk-coverage curve and trapezoidal AURC over coverage in [0, 1].

    AURC integrates accepted mean loss against coverage for nested acceptance
    sets ordered by ascending risk score. Coverage 0 is omitted (undefined loss).
    Always-accept is included at coverage 1.
    """
    order = sorted(range(len(rows)), key=lambda index: (float(scores[index]), str(rows[index]["stem"])))
    points = []
    for n_accept in range(1, len(rows) + 1):
        chosen = set(order[:n_accept])
        decision = np.asarray([0.0 if index in chosen else 1.0 for index in range(len(rows))])
        stats = outcome_at_threshold(rows, decision, 0.5)
        points.append(
            {
                "n_accepted": n_accept,
                "coverage": n_accept / len(rows),
                "mean_loss_accepted": stats["mean_loss_accepted"],
                "failure_risk_accepted": stats["failure_risk_accepted"],
                "n_accepted_failures": stats["n_accepted_failures"],
            }
        )
    aurc = None
    if len(points) >= 2:
        xs = [float(point["coverage"]) for point in points]
        ys = [float(point["mean_loss_accepted"]) for point in points]
        aurc = float(np.trapezoid(ys, xs))
    return points, aurc


def oracle_at_coverage(rows: list[dict[str, object]], coverage: float) -> dict[str, object]:
    """Unattainable reference: accept the lowest-loss images first."""
    n_accept = int(np.floor(float(coverage) * len(rows) + 0.5))
    order = sorted(range(len(rows)), key=lambda index: (float(rows[index]["loss"]), str(rows[index]["stem"])))
    chosen = set(order[:n_accept])
    decision = np.asarray([0.0 if index in chosen else 1.0 for index in range(len(rows))])
    labelled = rows
    if any("failure" not in row for row in rows):
        labelled, _ = attach_partition_failures(rows)
    stats = outcome_at_threshold(labelled, decision, 0.5)
    stats["target_coverage"] = coverage
    stats["policy"] = "oracle_true_loss"
    stats["notes"] = "Unattainable reference using true loss. Not a deployable signal."
    return stats


def random_abstention_at_coverage(
    rows: list[dict[str, object]],
    n_accepted: int,
    *,
    n_trials: int,
    seed: int,
) -> dict[str, object]:
    generator = np.random.default_rng(seed)
    losses = np.asarray([float(row["loss"]) for row in rows], dtype=np.float64)
    trials = []
    for _ in range(n_trials):
        chosen = np.zeros(len(rows), dtype=bool)
        if n_accepted:
            picked = generator.choice(len(rows), size=n_accepted, replace=False)
            chosen[picked] = True
        risk = float(np.mean(losses[chosen])) if n_accepted else None
        trials.append(risk)
    defined = [value for value in trials if value is not None]
    return {
        "n_trials": n_trials,
        "n_accepted": n_accepted,
        "seed": seed,
        "mean_loss_mean": float(np.mean(defined)) if defined else None,
        "mean_loss_p2_5": linear_percentile(defined, 2.5) if defined else None,
        "mean_loss_median": linear_percentile(defined, 50) if defined else None,
        "mean_loss_p97_5": linear_percentile(defined, 97.5) if defined else None,
    }


def selection_aware_bootstrap(
    rows: list[dict[str, object]],
    *,
    method: str,
    n_replicates: int,
    seed: int,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
    selection_fn=select_threshold_min_loss,
    preserve_identity: bool = False,
    reduction_key: str = "absolute_loss_reduction",
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Resample training images and re-run nested threshold selection each replicate.

    Resampling unit: image stem. When preserve_identity is True, clones keep
    source_stem and fold assignment is by source identity, so the same original
    image never sits on both sides of an outer or inner split. Clones are not
    independent images.
    """
    method_rows = [row for row in rows if row["split"] == "train" and row["method"] == method]
    stems = sorted({str(row["stem"]) for row in method_rows})
    by_stem = {str(row["stem"]): row for row in method_rows}
    generator = np.random.default_rng(seed)
    replicates = []
    reductions = []
    undefined = 0
    for replicate in range(n_replicates):
        drawn = generator.choice(stems, size=len(stems), replace=True)
        sample = []
        for index, stem in enumerate(drawn.tolist()):
            clone = dict(by_stem[stem])
            clone["stem"] = f"{stem}__boot{index}"
            if preserve_identity:
                clone["source_stem"] = stem
            sample.append(clone)
        try:
            if preserve_identity:
                unique_sources = sorted({group_key(row) for row in sample})
                fold_map = assign_folds(unique_sources, n_outer, seed)
                def _fold_of(row: dict[str, object]) -> int:
                    return fold_map[group_key(row)]
            else:
                fold_map = assign_folds([str(row["stem"]) for row in sample], n_outer, seed)

                def _fold_of(row: dict[str, object]) -> int:
                    return fold_map[str(row["stem"])]

            fold_reductions = []
            for fold in range(n_outer):
                inner = [row for row in sample if _fold_of(row) != fold]
                outer = [row for row in sample if _fold_of(row) == fold]
                n_inner_groups = len({group_key(row) for row in inner})
                if n_inner_groups < n_inner:
                    continue
                evaluated = evaluate_outer_fold(
                    inner,
                    outer,
                    n_inner_folds=n_inner,
                    seed=seed,
                    selection_fn=selection_fn,
                )
                if evaluated["justified"] and evaluated.get(reduction_key) is not None:
                    fold_reductions.append(float(evaluated[reduction_key]))
            if not fold_reductions:
                undefined += 1
                replicates.append(
                    {
                        "replicate": replicate,
                        "method": method,
                        "defined": False,
                        reduction_key: None,
                    }
                )
                continue
            value = float(np.mean(fold_reductions))
            reductions.append(value)
            replicates.append(
                {
                    "replicate": replicate,
                    "method": method,
                    "defined": True,
                    reduction_key: value,
                    "n_justified_folds": len(fold_reductions),
                }
            )
        except (ValueError, np.linalg.LinAlgError):
            undefined += 1
            replicates.append(
                {
                    "replicate": replicate,
                    "method": method,
                    "defined": False,
                    reduction_key: None,
                }
            )
    summary = {
        "method": method,
        "n_replicates": n_replicates,
        "n_defined": len(reductions),
        "n_undefined": undefined,
        "seed": seed,
        "resampling_unit": "training_image_stem",
        "threshold_selection_repeated": True,
        "preserve_identity": preserve_identity,
        "reduction_key": reduction_key,
        "interval": "percentile_2.5_97.5",
        "confidence_level": 0.95,
        "p2_5": linear_percentile(reductions, 2.5) if reductions else None,
        "median": linear_percentile(reductions, 50) if reductions else None,
        "p97_5": linear_percentile(reductions, 97.5) if reductions else None,
        "notes": (
            "Each replicate re-runs nested selection on a bootstrap sample of training images. "
            "Cloned copies are not independent images. "
            + (
                "Fold assignment preserves original image identity across partitions."
                if preserve_identity
                else "Legacy mode may place clones of the same image on both sides of a split."
            )
        ),
    }
    return replicates, summary


def average_hash(image_bgr: np.ndarray, size: int = AHASH_SIZE) -> int:
    """8x8 average hash for near-duplicate screening."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    mean = float(np.mean(small))
    bits = (small.astype(np.float64) >= mean).astype(np.uint8).flatten()
    value = 0
    for bit in bits.tolist():
        value = (value << 1) | int(bit)
    return int(value)


def hamming_distance(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def duplicate_audit(dataset_root: str | Path | None = None) -> dict[str, object]:
    """Exact hashes, shared stems, and aHash near-duplicate candidates across splits."""
    root = Path(dataset_root) if dataset_root is not None else default_dataset_root()
    train = list_pairs(root, "train")
    test = list_pairs(root, "test")
    records = []
    hashes: dict[str, list[dict[str, object]]] = {}
    ahashes: dict[str, list[dict[str, object]]] = {}
    for split, pairs in (("train", train), ("test", test)):
        for pair in pairs:
            data = pair.image_path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            image = cv2.imread(str(pair.image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not read {pair.image_path}")
            ahash = average_hash(image)
            record = {
                "split": split,
                "stem": pair.stem,
                "image_path": str(pair.image_path),
                "sha256": digest,
                "ahash": f"{ahash:016x}",
                "height": int(image.shape[0]),
                "width": int(image.shape[1]),
            }
            records.append(record)
            hashes.setdefault(digest, []).append(record)
            ahashes.setdefault(f"{ahash:016x}", []).append(record)
    exact_collisions = [group for group in hashes.values() if len(group) > 1]
    shared_stems = sorted(set(pair.stem for pair in train) & set(pair.stem for pair in test))
    near = []
    train_records = [row for row in records if row["split"] == "train"]
    test_records = [row for row in records if row["split"] == "test"]
    for left in train_records:
        left_hash = int(left["ahash"], 16)
        for right in test_records:
            distance = hamming_distance(left_hash, int(right["ahash"], 16))
            if distance <= NEAR_DUP_HAMMING_MAX:
                near.append(
                    {
                        "train_stem": left["stem"],
                        "test_stem": right["stem"],
                        "train_image_path": left["image_path"],
                        "test_image_path": right["image_path"],
                        "train_sha256": left["sha256"],
                        "test_sha256": right["sha256"],
                        "train_ahash": left["ahash"],
                        "test_ahash": right["ahash"],
                        "hamming_distance": distance,
                        "same_bytes": left["sha256"] == right["sha256"],
                        "same_stem": left["stem"] == right["stem"],
                    }
                )
    near = sorted(near, key=lambda row: (row["hamming_distance"], row["train_stem"], row["test_stem"]))
    return {
        "n_train": len(train),
        "n_test": len(test),
        "n_shared_stem_strings": len(shared_stems),
        "shared_stems": shared_stems,
        "exact_sha256_collisions": exact_collisions,
        "n_exact_sha256_collision_groups": len(exact_collisions),
        "near_duplicate_candidates": near,
        "n_near_duplicate_candidates": len(near),
        "ahash_hamming_max": NEAR_DUP_HAMMING_MAX,
        "notes": (
            "Shared stem strings across splits are different files unless SHA-256 matches. "
            "Near-duplicate aHash matches are candidates for review only; images were not moved or relabelled."
        ),
        "records": records,
    }


def crack_fraction_bins(train_fractions: list[float]) -> list[float]:
    """Training quartiles as cut points. Applied unchanged to held-out samples."""
    return [
        float(linear_percentile(train_fractions, 25)),
        float(linear_percentile(train_fractions, 50)),
        float(linear_percentile(train_fractions, 75)),
    ]


def assign_crack_stratum(fraction: float, cuts: list[float]) -> str:
    if fraction <= cuts[0]:
        return CRACK_FRACTION_LABELS[0]
    if fraction <= cuts[1]:
        return CRACK_FRACTION_LABELS[1]
    if fraction <= cuts[2]:
        return CRACK_FRACTION_LABELS[2]
    return CRACK_FRACTION_LABELS[3]


def stratified_loss_table(rows: list[dict[str, object]], cuts: list[float]) -> list[dict[str, object]]:
    table = []
    for split in ("train", "test"):
        for method in METHODS:
            selected = [row for row in rows if row["split"] == split and row["method"] == method]
            for label in CRACK_FRACTION_LABELS:
                members = [
                    row
                    for row in selected
                    if assign_crack_stratum(float(row["ground_truth_crack_fraction"]), cuts) == label
                ]
                losses = [float(row["loss"]) for row in members]
                table.append(
                    {
                        "split": split,
                        "method": method,
                        "stratum": label,
                        "n": len(members),
                        "mean_loss": float(np.mean(losses)) if losses else None,
                        "mean_f1": float(np.mean([float(row["f1"]) for row in members])) if members else None,
                        "insufficient": len(members) < 10,
                        "notes": (
                            "Ground-truth crack fraction is an evaluation variable only; "
                            "not a deployable confidence signal."
                        ),
                    }
                )
    return table


def full_training_cutoffs(rows: list[dict[str, object]]) -> dict[str, dict[str, float | int]]:
    cutoffs = {}
    for method in METHODS:
        values = [float(row["f1"]) for row in rows if row["split"] == "train" and row["method"] == method]
        cutoff = training_q25_cutoff(values)
        labels = label_failures_with_cutoff(values, cutoff)
        cutoffs[method] = {
            "failure_cutoff": cutoff,
            "n_defined_f1": len(values),
            "n_failures": int(sum(labels)),
            "prevalence": float(np.mean(labels)),
            "rule": "failure = (f1 <= training_q25)",
            "tie_policy": "values exactly equal to the cutoff are failures",
        }
    return cutoffs


def laplacian_direction(rows: list[dict[str, object]]) -> str:
    """Training-only direction for the §9 Laplacian comparator. Not added to the six-feature model."""
    from crackscout.image_quality import pearson_correlation

    features = [float(row["laplacian_variance"]) for row in rows]
    labels = [float(row["failure"]) for row in rows]
    correlation, _count = pearson_correlation(features, labels)
    if correlation is None or correlation >= 0.0:
        return "high_predicts_failure"
    return "low_predicts_failure"


def directed_laplacian_score(row: dict[str, object], direction: str) -> float:
    value = float(row["laplacian_variance"])
    if direction == "high_predicts_failure":
        return value
    return -value


def inner_oof_laplacian_scores(
    rows: list[dict[str, object]],
    n_folds: int = N_INNER_FOLDS,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """OOF Laplacian risk scores; direction fit on each inner-training partition only."""
    groups = sorted({group_key(row) for row in rows})
    folds = assign_folds(groups, n_folds, seed)
    scores: dict[str, float] = {}
    for fold in range(n_folds):
        train = [row for row in rows if folds[group_key(row)] != fold]
        held = [row for row in rows if folds[group_key(row)] == fold]
        labelled_train, _ = attach_partition_failures(train)
        direction = laplacian_direction(labelled_train)
        for row in held:
            scores[str(row["stem"])] = directed_laplacian_score(row, direction)
    return scores


def evaluate_outer_fold_laplacian(
    inner_rows: list[dict[str, object]],
    outer_rows: list[dict[str, object]],
    *,
    n_inner_folds: int = N_INNER_FOLDS,
    seed: int = RANDOM_SEED,
    selection_fn=select_threshold_min_failure_risk,
) -> dict[str, object]:
    """§9 Laplacian-only comparator with the same nested leakage controls."""
    if any(str(row["split"]) != "train" for row in [*inner_rows, *outer_rows]):
        raise ValueError("Laplacian outer-fold validation received a non-training row.")
    if {group_key(row) for row in inner_rows} & {group_key(row) for row in outer_rows}:
        raise ValueError("An image identity appears on both sides of a Laplacian outer fold.")
    oof = inner_oof_laplacian_scores(inner_rows, n_inner_folds, seed)
    scored_inner = [{**row, "risk_score": oof[str(row["stem"])]} for row in inner_rows]
    labelled_inner, inner_cutoff = attach_partition_failures(scored_inner)
    scores = np.asarray([float(row["risk_score"]) for row in labelled_inner], dtype=np.float64)
    selection = selection_fn(labelled_inner, scores)
    outer_labelled = []
    for row in outer_rows:
        failure, reason = label_failure(float(row["f1"]), inner_cutoff)
        outer_labelled.append({**row, "failure": int(failure), "failure_reason": reason, "failure_cutoff": inner_cutoff})
    record: dict[str, object] = {
        "justified": bool(selection["justified"]),
        "threshold": selection["threshold"],
        "inner_failure_cutoff": inner_cutoff,
        "n_inner": len(inner_rows),
        "n_outer": len(outer_rows),
        "candidates_eligible": selection["candidates_eligible"],
        "selection_objective": selection.get("selection_objective", "failure_proportion"),
        "comparator": "laplacian_variance_only",
        "status": "selected" if selection["justified"] else "ineligible",
        "notes": selection["notes"],
    }
    if not selection["justified"] or selection["threshold"] is None:
        always = outcome_at_threshold(outer_labelled, np.full(len(outer_labelled), 2.0), 3.0)
        record.update(
            {
                "coverage": None,
                "mean_loss_accepted": None,
                "mean_loss_always": always["mean_loss_always"],
                "failure_risk_accepted": None,
                "failure_risk_always": always["failure_risk_always"],
                "absolute_failure_reduction": None,
                "n_accepted": None,
                "n_accepted_failures": None,
            }
        )
        return record
    labelled_fit, _ = attach_partition_failures(inner_rows)
    direction = laplacian_direction(labelled_fit)
    outer_scores = np.asarray(
        [directed_laplacian_score(row, direction) for row in outer_labelled],
        dtype=np.float64,
    )
    outcome = outcome_at_threshold(outer_labelled, outer_scores, float(selection["threshold"]))
    outcome_justified = bool(outcome.pop("justified"))
    record.update(outcome)
    record["outer_coverage_meets_minimum"] = outcome_justified
    record["justified"] = True
    record["status"] = "selected"
    record["laplacian_direction"] = direction
    return record


def nested_cv_laplacian(
    rows: list[dict[str, object]],
    fold_by_stem: dict[str, int],
    *,
    methods: tuple[str, ...] = METHODS,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[dict[str, object]]:
    """Nested CV for the §9 Laplacian-only comparator (failure-proportion selection)."""
    train = [row for row in rows if row["split"] == "train"]
    results = []
    for method in methods:
        method_rows = [row for row in train if row["method"] == method]
        for fold in range(n_outer):
            inner = [row for row in method_rows if fold_by_stem[str(row["stem"])] != fold]
            outer = [row for row in method_rows if fold_by_stem[str(row["stem"])] == fold]
            evaluated = evaluate_outer_fold_laplacian(
                inner, outer, n_inner_folds=n_inner, seed=seed
            )
            evaluated["method"] = method
            evaluated["fold"] = fold
            results.append(evaluated)
    return results


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["empty"], extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            stored = {}
            for field in fieldnames:
                value = row.get(field)
                if value is None:
                    stored[field] = ""
                elif isinstance(value, float):
                    stored[field] = f"{value:.10f}" if "cutoff" in field or "threshold" in field else f"{value:.6f}"
                elif isinstance(value, (list, dict)):
                    stored[field] = json.dumps(value)
                else:
                    stored[field] = value
            writer.writerow(stored)


def runtime_metadata() -> dict[str, object]:
    import subprocess

    commit = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "cv2_version": cv2.__version__,
        "git_commit": commit,
    }


def build_report(result: dict[str, object]) -> str:
    lines = [
        "CS-007 Phase 1 methodological repair",
        "",
        "Historical CS-003 through CS-006 outputs were not modified.",
        "DeepCrack test comparisons below are exploratory.",
        "",
        "Protocol",
        PROTOCOL,
        "",
        "Metric convention change",
        "Empty prediction with ground-truth cracks now yields F1 = 0 and IoU = 0.",
        "Both-empty masks yield F1 = 0 and IoU = 0 (historical CS-003 used 1).",
        "",
        "Training failure cutoffs (full training partition; exploratory reference)",
    ]
    for method, info in result["cutoffs"].items():
        lines.append(
            f"  {method}: Q25={info['failure_cutoff']:.10f}, "
            f"failures {info['n_failures']}/{info['n_defined_f1']} "
            f"(prevalence {info['prevalence']:.4f}). "
            f"Ties at the cutoff count as failures."
        )
    lines.extend(["", "Nested CV (training only; primary = mean loss)"])
    for row in result["nested_results"]:
        lines.append(
            f"  {row['method']} fold {row['fold']}: status {row.get('status')}, "
            f"threshold {row.get('threshold')}, coverage {row.get('coverage')}, "
            f"accepted mean loss {row.get('mean_loss_accepted')}, "
            f"always loss {row.get('mean_loss_always')}, "
            f"loss reduction {row.get('absolute_loss_reduction')}, "
            f"accepted failure risk {row.get('failure_risk_accepted')}."
        )
    lines.extend(["", "Selection-aware bootstrap (training image stems)"])
    for summary in result["bootstrap_summaries"]:
        lines.append(
            f"  {summary['method']}: defined {summary['n_defined']}/{summary['n_replicates']}, "
            f"2.5/median/97.5 {summary['p2_5']} / {summary['median']} / {summary['p97_5']}. "
            f"Threshold selection repeated: {summary['threshold_selection_repeated']}."
        )
    lines.extend(["", "Duplicate audit"])
    audit = result["duplicate_audit"]
    lines.append(
        f"  Shared stem strings: {audit['n_shared_stem_strings']}. "
        f"Exact SHA-256 collision groups: {audit['n_exact_sha256_collision_groups']}. "
        f"Near-duplicate aHash candidates (Hamming <= {audit['ahash_hamming_max']}): "
        f"{audit['n_near_duplicate_candidates']}."
    )
    lines.append(f"  {audit['notes']}")
    lines.extend(
        [
            "",
            "Terminology",
            "Model outputs are predicted failure risk scores from class-weighted "
            "logistic regression. They are not evaluated as calibrated probabilities.",
            "",
            "Limitations",
            "The DeepCrack test split was previously examined; test numbers are exploratory.",
            "Nested fold estimates share training images and are not independent experiments.",
            "Oracle ranking uses true loss and is not deployable.",
            "Crack-fraction strata use ground-truth masks available only in evaluation.",
            "Primary selection uses mean loss (1 - F1) per the CS-007 repair brief;",
            "research_protocol.md v1.1 wording refers to failure proportion. Failure risk is reported as secondary.",
            "Selection-aware bootstrap default is 50 replicates; increase --n-bootstrap for denser intervals.",
            "No structural-safety claim is made.",
            "",
        ]
    )
    return "\n".join(lines)


def run_cs007_repair(
    per_image_csv: str | Path,
    features_csv: str | Path,
    output_dir: str | Path,
    *,
    n_bootstrap: int = N_BOOTSTRAP_DEFAULT,
    n_random_trials: int = N_RANDOM_TRIALS,
    seed: int = RANDOM_SEED,
    dataset_root: str | Path | None = None,
    methods: tuple[str, ...] = METHODS,
) -> dict[str, object]:
    """Execute the repair pipeline and write outputs to a new directory."""
    destination = Path(output_dir)
    planned = [
        destination / name
        for name in (
            "report.txt",
            "config.json",
            "per_image_repaired.csv",
            "failure_cutoffs.json",
            "nested_cv_results.csv",
            "risk_coverage.csv",
            "bootstrap_summary.csv",
            "duplicate_audit.json",
            "near_duplicate_candidates.csv",
            "crack_fraction_strata.csv",
            "experiment_log.md",
        )
    ]
    existing = [path for path in planned if path.exists()]
    if existing:
        listed = "\n".join(f"  {path}" for path in existing)
        raise FileExistsError(
            "Refusing to overwrite CS-007 repair outputs:\n"
            f"{listed}\n"
            "Historical experiment directories were not changed."
        )

    metric_rows = load_historical_per_image(per_image_csv)
    features = load_quality_features(features_csv)
    rows = join_features(metric_rows, features)
    cutoffs = full_training_cutoffs(rows)

    # Attach full-training cutoffs for descriptive columns (nested uses fold-local cutoffs).
    for row in rows:
        if row["split"] != "train":
            continue
        cutoff = float(cutoffs[str(row["method"])]["failure_cutoff"])
        failure, reason = label_failure(float(row["f1"]), cutoff)
        row["failure_full_train"] = int(failure)
        row["failure_reason_full_train"] = reason
        row["failure_cutoff_full_train"] = cutoff

    stems = sorted({str(row["stem"]) for row in rows if row["split"] == "train"})
    fold_by_stem = assign_folds(stems, N_OUTER_FOLDS, seed)
    nested = nested_cv_validation(rows, fold_by_stem, methods=methods, seed=seed)

    # Risk-coverage + AURC on training with full-training OOF scores (descriptive; not used for selection).
    risk_coverage_rows = []
    for method in methods:
        train_rows = [row for row in rows if row["split"] == "train" and row["method"] == method]
        labelled, cutoff = attach_partition_failures(train_rows)
        oof = inner_oof_risk_scores(labelled, N_INNER_FOLDS, seed)
        scores = np.asarray([oof[str(row["stem"])] for row in labelled], dtype=np.float64)
        for row in labelled:
            row["risk_score"] = oof[str(row["stem"])]
        points, aurc = risk_coverage_curve(labelled, scores)
        selection = select_threshold_min_loss(
            labelled,
            scores,
        )
        for point in points:
            risk_coverage_rows.append({"method": method, "split": "train", "aurc": aurc, **point})
        for coverage in MATCHED_COVERAGES:
            n_accept = int(np.floor(coverage * len(labelled) + 0.5))
            order = sorted(range(len(labelled)), key=lambda index: (float(scores[index]), str(labelled[index]["stem"])))
            chosen = set(order[:n_accept])
            decision = np.asarray([0.0 if index in chosen else 1.0 for index in range(len(labelled))])
            stats = outcome_at_threshold(labelled, decision, 0.5)
            risk_coverage_rows.append(
                {
                    "method": method,
                    "split": "train",
                    "policy": "matched_coverage",
                    "target_coverage": coverage,
                    **{key: stats[key] for key in stats},
                }
            )
            oracle = oracle_at_coverage(labelled, coverage)
            risk_coverage_rows.append({"method": method, "split": "train", **oracle})
            if selection["justified"] and selection["training_outcome"] is not None:
                random = random_abstention_at_coverage(
                    labelled,
                    int(selection["training_outcome"]["n_accepted"]),
                    n_trials=n_random_trials,
                    seed=seed + sum(ord(char) for char in method),
                )
                risk_coverage_rows.append(
                    {
                        "method": method,
                        "split": "train",
                        "policy": "random_at_selected_coverage",
                        "selected_threshold": selection["threshold"],
                        **random,
                    }
                )

    bootstrap_rows = []
    bootstrap_summaries = []
    for method in methods:
        replicates, summary = selection_aware_bootstrap(
            rows,
            method=method,
            n_replicates=n_bootstrap,
            seed=seed,
        )
        bootstrap_rows.extend(replicates)
        bootstrap_summaries.append(summary)

    audit = duplicate_audit(dataset_root)
    train_fractions = [
        float(row["ground_truth_crack_fraction"])
        for row in rows
        if row["split"] == "train" and row["method"] == methods[0]
    ]
    cuts = crack_fraction_bins(train_fractions)
    strata = stratified_loss_table(rows, cuts)

    result = {
        "protocol": PROTOCOL,
        "cutoffs": cutoffs,
        "nested_results": nested,
        "bootstrap_summaries": bootstrap_summaries,
        "duplicate_audit": {
            key: value
            for key, value in audit.items()
            if key != "records"
        },
        "n_bootstrap": n_bootstrap,
        "n_random_trials": n_random_trials,
        "seed": seed,
        "fold_by_training_stem": fold_by_stem,
        "crack_fraction_cuts": cuts,
        "runtime": runtime_metadata(),
        "rows": rows,
        "risk_coverage_rows": risk_coverage_rows,
        "bootstrap_rows": bootstrap_rows,
        "strata": strata,
        "near_duplicates": audit["near_duplicate_candidates"],
        "minimum_coverage": MINIMUM_COVERAGE,
        "methods": list(methods),
    }
    result["report"] = build_report(result)

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "report.txt").write_text(result["report"], encoding="utf-8")
    _write_csv(destination / "per_image_repaired.csv", rows)
    (destination / "failure_cutoffs.json").write_text(
        json.dumps(cutoffs, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(destination / "nested_cv_results.csv", nested)
    _write_csv(destination / "risk_coverage.csv", risk_coverage_rows)
    _write_csv(destination / "bootstrap_summary.csv", bootstrap_summaries + bootstrap_rows)
    (destination / "duplicate_audit.json").write_text(
        json.dumps(result["duplicate_audit"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(destination / "near_duplicate_candidates.csv", audit["near_duplicate_candidates"])
    _write_csv(destination / "crack_fraction_strata.csv", strata)
    config = {
        "protocol": PROTOCOL,
        "minimum_coverage": MINIMUM_COVERAGE,
        "n_outer_folds": N_OUTER_FOLDS,
        "n_inner_folds": N_INNER_FOLDS,
        "n_bootstrap": n_bootstrap,
        "n_random_trials": n_random_trials,
        "seed": seed,
        "matched_coverages": list(MATCHED_COVERAGES),
        "methods": list(methods),
        "failure_rule": "failure = (f1 <= training_partition_q25)",
        "loss": "1 - f1",
        "risk_score_label": "predicted_failure_risk_score_not_calibrated_probability",
        "test_split_previously_examined": True,
        "historical_outputs_modified": False,
        "threshold_selection_repeated_in_bootstrap": True,
        "fold_by_training_stem": fold_by_stem,
        "failure_cutoffs_full_train": cutoffs,
        "crack_fraction_cuts_train": cuts,
        "runtime": result["runtime"],
        "ahash_hamming_max": NEAR_DUP_HAMMING_MAX,
    }
    (destination / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log = "\n".join(
        [
            "# Experiment log — CS-007 Phase 1 repair",
            "",
            f"- Date context: runtime recorded in config.json ({result['runtime']})",
            f"- Git commit: {result['runtime'].get('git_commit')}",
            f"- Output directory: {destination}",
            "- Historical directories preserved: deepcrack_evaluation, deepcrack_quality_analysis,",
            "  deepcrack_reliability_prediction, deepcrack_abstention_evaluation, deepcrack_robustness_evaluation.",
            f"- Bootstrap replicates: {n_bootstrap} (selection repeated each replicate).",
            f"- Random abstention trials: {n_random_trials}.",
            f"- Seed: {seed}.",
            "- Deviations: metrics.py now uses the CS-007 empty-prediction convention;",
            "  historical CS-003 CSV files were not rewritten.",
            "- Existing robustness_evaluation.py remains the prior CS-006 validation;",
            "  it is not this Protocol v1.1 repair.",
            "",
        ]
    )
    (destination / "experiment_log.md").write_text(log, encoding="utf-8")
    return result


def build_protocol_conforming_report(result: dict[str, object]) -> str:
    shortfalls = result["coverage_shortfalls"]
    lines = [
        "CS-007 protocol-conforming nested analysis (research_protocol.md section 7)",
        "",
        "Primary selection objective: minimize accepted-image FAILURE PROPORTION,",
        "subject to inner coverage >= 0.70. Ties prefer higher coverage, then lower threshold.",
        "The earlier mean-loss analysis in outputs/deepcrack_cs007_repair/ is preserved",
        "as a secondary exploratory analysis and was not overwritten.",
        "",
        "Training nested CV only below. DeepCrack test numbers, if any, are exploratory.",
        "No independent section 11 confirmatory dataset is evaluated here.",
        "",
        "Inner eligibility vs outer realized coverage",
        shortfalls["notes"],
        (
            f"Outer folds with realized coverage < 0.70: "
            f"{shortfalls['n_below_minimum_realized_coverage']} of {shortfalls['n_outer_folds']}."
        ),
    ]
    for item in shortfalls["below_folds"]:
        lines.append(
            f"  {item['method']} fold {item['fold']}: coverage {item['coverage']}"
        )
    for method, coverage in shortfalls["pooled_coverages"].items():
        flag = ""
        if coverage is not None and float(coverage) + 1e-15 < MINIMUM_COVERAGE:
            flag = "  <-- below 0.70 pooled realized coverage"
        lines.append(f"  pooled {method}: coverage {coverage}{flag}")
    lines.extend(["", "Primary nested CV (failure proportion)"])
    for row in result["nested_failure"]:
        lines.append(
            f"  {row['method']} fold {row['fold']}: status {row.get('status')}, "
            f"threshold {row.get('threshold')}, coverage {row.get('coverage')}, "
            f"accepted failure risk {row.get('failure_risk_accepted')}, "
            f"always failure risk {row.get('failure_risk_always')}, "
            f"failure reduction {row.get('absolute_failure_reduction')}, "
            f"accepted mean loss {row.get('mean_loss_accepted')}, "
            f"outer_coverage_meets_minimum {row.get('outer_coverage_meets_minimum')}."
        )
    lines.extend(["", "Secondary exploratory nested CV (mean loss; not protocol section 7 primary)"])
    for row in result["nested_mean_loss"]:
        note = ""
        if row.get("fold") == "pooled" and row.get("coverage") is not None and float(row["coverage"]) + 1e-15 < MINIMUM_COVERAGE:
            note = "  [HIGHLIGHT: pooled realized coverage below 0.70]"
        lines.append(
            f"  {row['method']} fold {row['fold']}: coverage {row.get('coverage')}, "
            f"loss reduction {row.get('absolute_loss_reduction')}, "
            f"failure reduction {row.get('absolute_failure_reduction')}.{note}"
        )
    lines.extend(["", "Section 9 Laplacian-only comparator (failure-proportion selection; not in the six-feature model)"])
    for row in result["nested_laplacian"]:
        lines.append(
            f"  {row['method']} fold {row['fold']}: status {row.get('status')}, "
            f"threshold {row.get('threshold')}, coverage {row.get('coverage')}, "
            f"accepted failure risk {row.get('failure_risk_accepted')}, "
            f"direction {row.get('laplacian_direction')}."
        )
    lines.extend(["", "Identity-preserving selection-aware bootstrap (failure-proportion reduction)"])
    for summary in result["bootstrap_summaries"]:
        lines.append(
            f"  {summary['method']}: defined {summary['n_defined']}/{summary['n_replicates']}, "
            f"2.5/median/97.5 {summary['p2_5']} / {summary['median']} / {summary['p97_5']}. "
            f"preserve_identity={summary.get('preserve_identity')}."
        )
        lines.append(f"  notes: {summary.get('notes')}")
    audit = result["duplicate_audit"]
    lines.extend(
        [
            "",
            "Duplicate audit",
            f"  Shared stem strings: {audit['n_shared_stem_strings']}.",
            f"  Exact SHA-256 collision groups: {audit['n_exact_sha256_collision_groups']}.",
            f"  Near-duplicate aHash candidates: {audit['n_near_duplicate_candidates']}.",
            f"  {audit['notes']}",
            "",
            "Terminology",
            "Risk scores are uncalibrated predicted failure-risk scores, not calibrated probabilities.",
            "",
            "Limitations",
            "Mean-loss results remain exploratory secondary analyses.",
            "Section 11 independent confirmatory validation is not claimed.",
            "Bootstrap clones are not independent images; identity preservation keeps a source image on one side of each split.",
            "No structural-safety claim is made.",
            "",
        ]
    )
    return "\n".join(lines)


def run_cs007_protocol_conforming(
    per_image_csv: str | Path,
    features_csv: str | Path,
    output_dir: str | Path,
    *,
    n_bootstrap: int = N_BOOTSTRAP_DEFAULT,
    n_random_trials: int = N_RANDOM_TRIALS,
    seed: int = RANDOM_SEED,
    dataset_root: str | Path | None = None,
    methods: tuple[str, ...] = METHODS,
) -> dict[str, object]:
    """Protocol §7 primary analysis plus secondary mean-loss and §9 Laplacian comparator."""
    destination = Path(output_dir)
    planned = [
        destination / name
        for name in (
            "report.txt",
            "config.json",
            "nested_cv_failure_proportion.csv",
            "nested_cv_mean_loss_secondary.csv",
            "nested_cv_laplacian.csv",
            "coverage_shortfalls.json",
            "bootstrap_summary.csv",
            "duplicate_audit.json",
            "near_duplicate_candidates.csv",
            "experiment_log.md",
            "failure_cutoffs.json",
        )
    ]
    existing = [path for path in planned if path.exists()]
    if existing:
        listed = "\n".join(f"  {path}" for path in existing)
        raise FileExistsError(
            "Refusing to overwrite protocol-conforming outputs:\n"
            f"{listed}\n"
            "Existing mean-loss CS-007 and historical directories were not changed."
        )

    metric_rows = load_historical_per_image(per_image_csv)
    features = load_quality_features(features_csv)
    rows = join_features(metric_rows, features)
    cutoffs = full_training_cutoffs(rows)
    stems = sorted({str(row["stem"]) for row in rows if row["split"] == "train"})
    fold_by_stem = assign_folds(stems, N_OUTER_FOLDS, seed)

    nested_failure = nested_cv_validation(
        rows,
        fold_by_stem,
        methods=methods,
        seed=seed,
        selection_fn=select_threshold_min_failure_risk,
    )
    nested_mean_loss = nested_cv_validation(
        rows,
        fold_by_stem,
        methods=methods,
        seed=seed,
        selection_fn=select_threshold_min_loss,
    )
    nested_laplacian = nested_cv_laplacian(rows, fold_by_stem, methods=methods, seed=seed)
    shortfalls = count_outer_coverage_shortfalls(nested_failure)

    bootstrap_rows = []
    bootstrap_summaries = []
    for method in methods:
        replicates, summary = selection_aware_bootstrap(
            rows,
            method=method,
            n_replicates=n_bootstrap,
            seed=seed,
            selection_fn=select_threshold_min_failure_risk,
            preserve_identity=True,
            reduction_key="absolute_failure_reduction",
        )
        bootstrap_rows.extend(replicates)
        bootstrap_summaries.append(summary)

    audit = duplicate_audit(dataset_root)
    result = {
        "nested_failure": nested_failure,
        "nested_mean_loss": nested_mean_loss,
        "nested_laplacian": nested_laplacian,
        "coverage_shortfalls": shortfalls,
        "bootstrap_summaries": bootstrap_summaries,
        "bootstrap_rows": bootstrap_rows,
        "duplicate_audit": {key: value for key, value in audit.items() if key != "records"},
        "near_duplicates": audit["near_duplicate_candidates"],
        "cutoffs": cutoffs,
        "n_bootstrap": n_bootstrap,
        "n_random_trials": n_random_trials,
        "seed": seed,
        "fold_by_training_stem": fold_by_stem,
        "runtime": runtime_metadata(),
        "methods": list(methods),
        "primary_objective": "failure_proportion",
        "secondary_objective": "mean_loss",
    }
    result["report"] = build_protocol_conforming_report(result)

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "report.txt").write_text(result["report"], encoding="utf-8")
    _write_csv(destination / "nested_cv_failure_proportion.csv", nested_failure)
    _write_csv(destination / "nested_cv_mean_loss_secondary.csv", nested_mean_loss)
    _write_csv(destination / "nested_cv_laplacian.csv", nested_laplacian)
    (destination / "coverage_shortfalls.json").write_text(
        json.dumps(shortfalls, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(destination / "bootstrap_summary.csv", bootstrap_summaries + bootstrap_rows)
    (destination / "duplicate_audit.json").write_text(
        json.dumps(result["duplicate_audit"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(destination / "near_duplicate_candidates.csv", audit["near_duplicate_candidates"])
    (destination / "failure_cutoffs.json").write_text(
        json.dumps(cutoffs, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    config = {
        "analysis": "cs007_protocol_conforming",
        "primary_selection_objective": "failure_proportion",
        "secondary_selection_objective": "mean_loss",
        "protocol_section": "research_protocol.md §7",
        "laplacian_comparator": "research_protocol.md §9",
        "minimum_coverage": MINIMUM_COVERAGE,
        "n_outer_folds": N_OUTER_FOLDS,
        "n_inner_folds": N_INNER_FOLDS,
        "n_bootstrap": n_bootstrap,
        "n_random_trials": n_random_trials,
        "seed": seed,
        "bootstrap_preserve_identity": True,
        "bootstrap_reduction_key": "absolute_failure_reduction",
        "risk_score_label": "predicted_failure_risk_score_not_calibrated_probability",
        "mean_loss_outputs_preserved": "outputs/deepcrack_cs007_repair",
        "historical_outputs_modified": False,
        "test_split_previously_examined": True,
        "section_11_independent_validation": False,
        "fold_by_training_stem": fold_by_stem,
        "failure_cutoffs_full_train": cutoffs,
        "runtime": result["runtime"],
        "ahash_hamming_max": NEAR_DUP_HAMMING_MAX,
        "methods": list(methods),
    }
    (destination / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log = "\n".join(
        [
            "# Experiment log — CS-007 protocol-conforming analysis",
            "",
            f"- Git commit: {result['runtime'].get('git_commit')}",
            f"- Output directory: {destination}",
            "- Primary objective: accepted-image failure proportion (research_protocol.md §7).",
            "- Secondary exploratory: accepted-image mean loss (preserved prior run under outputs/deepcrack_cs007_repair).",
            "- §9 Laplacian-only comparator included; feature not added to the six-feature predictor.",
            f"- Bootstrap: {n_bootstrap} replicates, identity-preserving, reduction=absolute_failure_reduction.",
            f"- Seed: {seed}.",
            "- Historical CS-003–CS-006 and mean-loss CS-007 directories were not modified.",
            "- §11 confirmatory validation: not claimed.",
            "",
        ]
    )
    (destination / "experiment_log.md").write_text(log, encoding="utf-8")
    return result
