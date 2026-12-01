"""Tests for protocol §7 failure-proportion selection and related CS-007 repairs."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crackscout.cs007_repair import (
    MINIMUM_COVERAGE,
    count_outer_coverage_shortfalls,
    directed_laplacian_score,
    evaluate_outer_fold,
    group_key,
    image_loss,
    laplacian_direction,
    select_threshold_min_failure_risk,
    select_threshold_min_loss,
    selection_aware_bootstrap,
)
from crackscout.image_quality import FEATURE_NAMES
from crackscout.reliability_prediction import assign_folds


def _features(value: float) -> dict[str, float]:
    feats = {name: value + index / 10.0 for index, name in enumerate(FEATURE_NAMES)}
    feats["laplacian_variance"] = value
    return feats


def _row(stem: str, method: str, f1: float, value: float, failure: int | None = None) -> dict[str, object]:
    row = {
        "split": "train",
        "stem": stem,
        "method": method,
        "f1": f1,
        "loss": image_loss(f1),
        **_features(value),
    }
    if failure is not None:
        row["failure"] = failure
    return row


class FailureProportionSelectionTests(unittest.TestCase):
    def test_selects_lowest_failure_risk_with_coverage_and_ties(self) -> None:
        rows = []
        scores = []
        # Low scores = accepted first. Make low-score images mostly non-failures.
        for index in range(20):
            failure = 1 if index >= 16 else 0
            f1 = 0.1 if failure else 0.9
            rows.append(_row(f"s{index:02d}", "otsu", f1, float(index), failure=failure))
            scores.append(0.05 * index)
        selected = select_threshold_min_failure_risk(rows, np.asarray(scores, dtype=np.float64))
        self.assertTrue(selected["justified"])
        self.assertEqual(selected["selection_objective"], "failure_proportion")
        self.assertGreaterEqual(float(selected["training_outcome"]["coverage"]), MINIMUM_COVERAGE)
        # Mean-loss selector is a different objective.
        loss_selected = select_threshold_min_loss(rows, np.asarray(scores, dtype=np.float64))
        self.assertEqual(loss_selected["selection_objective"], "mean_loss")

    def test_ineligible_when_coverage_cannot_be_met(self) -> None:
        rows = [_row(f"s{index}", "otsu", 0.8, float(index), failure=0) for index in range(10)]
        scores = np.asarray([0.1 * index for index in range(10)], dtype=np.float64)
        selected = select_threshold_min_failure_risk(rows, scores, minimum_coverage=1.01)
        self.assertFalse(selected["justified"])
        self.assertIsNone(selected["threshold"])

    def test_outer_labels_do_not_change_threshold(self) -> None:
        inner = [
            _row(f"inner-{index}", "otsu", 0.2 if index < 4 else 0.85, float(index))
            for index in range(12)
        ]
        outer = [_row(f"outer-{index}", "otsu", 0.9, float(index)) for index in range(6)]
        first = evaluate_outer_fold(
            inner, outer, n_inner_folds=2, seed=0, selection_fn=select_threshold_min_failure_risk
        )
        changed = [dict(row) for row in outer]
        for row in changed:
            row["f1"] = 0.0
            row["loss"] = 1.0
        second = evaluate_outer_fold(
            inner, changed, n_inner_folds=2, seed=0, selection_fn=select_threshold_min_failure_risk
        )
        self.assertEqual(first["threshold"], second["threshold"])
        self.assertEqual(first["selection_objective"], "failure_proportion")


class BootstrapIdentityTests(unittest.TestCase):
    def test_identity_preserving_bootstrap_keeps_source_on_one_side(self) -> None:
        stems = [f"image-{index:02d}" for index in range(16)]
        rows = [
            _row(stem, "otsu", 0.15 if index > 11 else 0.85, float(index))
            for index, stem in enumerate(stems)
        ]
        _replicates, summary = selection_aware_bootstrap(
            rows,
            method="otsu",
            n_replicates=2,
            seed=0,
            n_outer=2,
            n_inner=2,
            selection_fn=select_threshold_min_failure_risk,
            preserve_identity=True,
            reduction_key="absolute_failure_reduction",
        )
        self.assertTrue(summary["preserve_identity"])
        self.assertIn("not independent", summary["notes"])
        # Group key prefers source_stem.
        clone = dict(rows[0])
        clone["stem"] = "image-00__boot3"
        clone["source_stem"] = "image-00"
        self.assertEqual(group_key(clone), "image-00")


class LaplacianAndCoverageTests(unittest.TestCase):
    def test_laplacian_direction_and_score(self) -> None:
        rows = [
            _row("a", "otsu", 0.1, 10.0, failure=1),
            _row("b", "otsu", 0.2, 12.0, failure=1),
            _row("c", "otsu", 0.8, 1.0, failure=0),
            _row("d", "otsu", 0.9, 2.0, failure=0),
        ]
        direction = laplacian_direction(rows)
        self.assertIn(direction, {"high_predicts_failure", "low_predicts_failure"})
        high = directed_laplacian_score(rows[0], "high_predicts_failure")
        low = directed_laplacian_score(rows[0], "low_predicts_failure")
        self.assertEqual(high, 10.0)
        self.assertEqual(low, -10.0)

    def test_coverage_shortfall_counter(self) -> None:
        nested = [
            {"method": "otsu", "fold": 0, "coverage": 0.8, "outer_coverage_meets_minimum": True},
            {"method": "otsu", "fold": 1, "coverage": 0.6, "outer_coverage_meets_minimum": False},
            {"method": "adaptive", "fold": "pooled", "coverage": 0.6967},
        ]
        summary = count_outer_coverage_shortfalls(nested)
        self.assertEqual(summary["n_outer_folds"], 2)
        self.assertEqual(summary["n_below_minimum_realized_coverage"], 1)
        self.assertAlmostEqual(float(summary["pooled_coverages"]["adaptive"]), 0.6967)


if __name__ == "__main__":
    unittest.main()
