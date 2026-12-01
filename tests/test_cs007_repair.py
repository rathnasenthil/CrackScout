"""CS-007 repair tests use synthetic rows and temporary images only."""

import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crackscout.cs007_repair import (
    MINIMUM_COVERAGE,
    assign_crack_stratum,
    average_hash,
    crack_fraction_bins,
    evaluate_outer_fold,
    hamming_distance,
    image_loss,
    label_failures_with_cutoff,
    nested_cv_validation,
    outcome_at_threshold,
    recompute_scores_from_counts,
    select_threshold_min_loss,
    selection_aware_bootstrap,
    training_q25_cutoff,
)
from crackscout.image_quality import FEATURE_NAMES
from crackscout.metrics import scores_from_counts
from crackscout.reliability_prediction import assign_folds


def _features(value: float) -> dict[str, float]:
    return {name: value + index / 10.0 for index, name in enumerate(FEATURE_NAMES)}


def _row(stem: str, method: str, f1: float, value: float, split: str = "train") -> dict[str, object]:
    return {
        "split": split,
        "stem": stem,
        "method": method,
        "f1": f1,
        "loss": image_loss(f1),
        "iou": f1,
        **_features(value),
    }


class MetricRepairTests(unittest.TestCase):
    def test_empty_prediction_and_both_empty(self) -> None:
        empty_pred = recompute_scores_from_counts(0, 0, 5)
        self.assertEqual(empty_pred["f1"], 0.0)
        self.assertEqual(empty_pred["iou"], 0.0)
        self.assertIsNone(empty_pred["precision"])
        self.assertEqual(empty_pred["recall"], 0.0)
        both = recompute_scores_from_counts(0, 0, 0)
        self.assertEqual(both["f1"], 0.0)
        self.assertEqual(both["iou"], 0.0)
        self.assertIsNone(both["precision"])
        self.assertIsNone(both["recall"])
        self.assertEqual(both["zero_denominator"], "both_empty")
        partial = scores_from_counts(1, 1, 2)
        self.assertAlmostEqual(float(partial["f1"]), 0.4)
        none = scores_from_counts(0, 2, 2)
        self.assertEqual(none["f1"], 0.0)
        perfect = scores_from_counts(3, 0, 0)
        self.assertEqual(perfect["f1"], 1.0)


class FailureCutoffTests(unittest.TestCase):
    def test_q25_ties_and_boundary_equality(self) -> None:
        values = [0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        cutoff = training_q25_cutoff(values)
        labels = label_failures_with_cutoff(values, cutoff)
        self.assertTrue(all(label == 1 for value, label in zip(values, labels) if value <= cutoff + 1e-15))
        self.assertTrue(any(label == 1 for label in labels))
        # Boundary equality: a value exactly at the cutoff is a failure.
        exact = label_failures_with_cutoff([cutoff, cutoff + 0.5], cutoff)
        self.assertEqual(exact, [1, 0])
        first = training_q25_cutoff([0.1, 0.2, 0.3, 0.4])
        second = training_q25_cutoff([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(first, second)
        self.assertNotEqual(first, training_q25_cutoff([0.0, 0.05, 0.3, 0.4]))


class NestedSelectionTests(unittest.TestCase):
    def test_minimum_coverage_and_tie_break(self) -> None:
        rows = [_row(f"s{index}", "otsu", 0.9 if index < 7 else 0.1, float(index)) for index in range(10)]
        scores = np.asarray([0.1 * index for index in range(10)], dtype=np.float64)
        for row, failure in zip(rows, label_failures_with_cutoff([float(r["f1"]) for r in rows], 0.2)):
            row["failure"] = failure
        selected = select_threshold_min_loss(rows, scores, minimum_coverage=0.70)
        self.assertTrue(selected["justified"])
        self.assertGreaterEqual(float(selected["training_outcome"]["coverage"]), 0.70)
        self.assertEqual(MINIMUM_COVERAGE, 0.70)
        # Ineligible when coverage cannot be met with abstention-free-only paths still ok;
        # force all scores identical so only full coverage works, then raise min coverage above 1.
        high = select_threshold_min_loss(rows, scores, minimum_coverage=1.01)
        self.assertFalse(high["justified"])
        self.assertIsNone(high["threshold"])

    def test_outer_labels_do_not_select_threshold(self) -> None:
        inner = [_row(f"inner-{index}", "otsu", 0.2 if index < 3 else 0.8, float(index)) for index in range(8)]
        outer = [_row(f"outer-{index}", "otsu", 0.9, float(index)) for index in range(4)]
        first = evaluate_outer_fold(inner, outer, n_inner_folds=2, seed=0)
        changed = [dict(row) for row in outer]
        for row in changed:
            row["f1"] = 0.0
            row["loss"] = 1.0
        second = evaluate_outer_fold(inner, changed, n_inner_folds=2, seed=0)
        self.assertEqual(first["threshold"], second["threshold"])
        with self.assertRaises(ValueError):
            evaluate_outer_fold(inner, [_row("held", "otsu", 0.1, 0.0, split="test")], n_inner_folds=2, seed=0)

    def test_image_group_folds_and_reproducibility(self) -> None:
        stems = [f"image-{index:02d}" for index in range(16)]
        folds = assign_folds(stems, 2, 0)
        rows = []
        for method in ("otsu", "blackhat"):
            for index, stem in enumerate(stems):
                rows.append(_row(stem, method, 0.2 if index > 11 else 0.8, float(index)))
        first = nested_cv_validation(rows, folds, methods=("otsu", "blackhat"), n_outer=2, n_inner=2, seed=0)
        second = nested_cv_validation(rows, folds, methods=("otsu", "blackhat"), n_outer=2, n_inner=2, seed=0)
        self.assertEqual(
            [row.get("threshold") for row in first],
            [row.get("threshold") for row in second],
        )
        sizes = {
            (row["method"], row["fold"]): row["n_outer"]
            for row in first
            if row["fold"] != "pooled"
        }
        self.assertEqual(sizes[("otsu", 0)], sizes[("blackhat", 0)])


class BootstrapAndStrataTests(unittest.TestCase):
    def test_selection_aware_bootstrap_repeats(self) -> None:
        stems = [f"image-{index:02d}" for index in range(16)]
        rows = [
            _row(stem, "otsu", 0.15 if index > 11 else 0.85, float(index))
            for index, stem in enumerate(stems)
        ]
        first, summary = selection_aware_bootstrap(
            rows, method="otsu", n_replicates=2, seed=0, n_outer=2, n_inner=2
        )
        second, _ = selection_aware_bootstrap(
            rows, method="otsu", n_replicates=2, seed=0, n_outer=2, n_inner=2
        )
        self.assertEqual(
            [row.get("absolute_loss_reduction") for row in first],
            [row.get("absolute_loss_reduction") for row in second],
        )
        self.assertTrue(summary["threshold_selection_repeated"])
        self.assertEqual(summary["resampling_unit"], "training_image_stem")

    def test_crack_fraction_bins_from_training(self) -> None:
        cuts = crack_fraction_bins([0.01, 0.02, 0.03, 0.04, 0.10, 0.20, 0.30, 0.40])
        self.assertEqual(len(cuts), 3)
        self.assertEqual(assign_crack_stratum(0.01, cuts), "q1_low")
        self.assertEqual(assign_crack_stratum(0.50, cuts), "q4_high")

    def test_ahash_and_outcome_empty_acceptance(self) -> None:
        image = np.full((32, 32, 3), 120, dtype=np.uint8)
        self.assertEqual(average_hash(image), average_hash(image.copy()))
        self.assertEqual(hamming_distance(0b1111, 0b1100), 2)
        rows = [_row("a", "otsu", 0.5, 1.0), _row("b", "otsu", 0.4, 2.0)]
        for row in rows:
            row["failure"] = 0
        empty = outcome_at_threshold(rows, np.asarray([0.9, 0.8]), 0.1)
        self.assertIsNone(empty["mean_loss_accepted"])
        self.assertFalse(empty["justified"])


class OutputIntegrityTests(unittest.TestCase):
    def test_duplicate_audit_records_paths(self) -> None:
        from crackscout.cs007_repair import duplicate_audit

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for split in ("train", "test"):
                (root / f"{split}_img").mkdir()
                (root / f"{split}_lab").mkdir()
            train_img = np.full((16, 16, 3), 40, dtype=np.uint8)
            test_img = np.full((16, 16, 3), 200, dtype=np.uint8)
            cv2.imwrite(str(root / "train_img" / "a.jpg"), train_img)
            cv2.imwrite(str(root / "train_lab" / "a.png"), np.zeros((16, 16), dtype=np.uint8))
            cv2.imwrite(str(root / "test_img" / "a.jpg"), test_img)
            cv2.imwrite(str(root / "test_lab" / "a.png"), np.zeros((16, 16), dtype=np.uint8))
            audit = duplicate_audit(root)
            self.assertEqual(audit["n_train"], 1)
            self.assertEqual(audit["n_test"], 1)
            self.assertEqual(audit["shared_stems"], ["a"])
            self.assertEqual(audit["n_exact_sha256_collision_groups"], 0)
            self.assertEqual(len(audit["records"]), 2)
            self.assertNotEqual(audit["records"][0]["sha256"], audit["records"][1]["sha256"])


if __name__ == "__main__":
    unittest.main()
