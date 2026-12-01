"""Run the CS-007 Phase 1 methodological repair pipeline."""

import argparse
import sys
from pathlib import Path

from crackscout.cs007_repair import N_BOOTSTRAP_DEFAULT, N_RANDOM_TRIALS, run_cs007_repair


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute metrics, nested abstention, selection-aware bootstrap, "
            "duplicate audit, and crack-fraction strata. Writes only to a new "
            "CS-007 directory. Historical CS-003 through CS-006 outputs stay unchanged."
        )
    )
    parser.add_argument(
        "--per-image-csv",
        default="outputs/deepcrack_evaluation/per_image.csv",
        help="Historical CS-003 per-image counts (not overwritten).",
    )
    parser.add_argument(
        "--features-csv",
        default="outputs/deepcrack_quality_analysis/joined_features.csv",
    )
    parser.add_argument(
        "--dataset-root",
        default="data/DeepCrack/dataset",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/deepcrack_cs007_repair",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=N_BOOTSTRAP_DEFAULT,
        help="Selection-aware bootstrap replicates (use a small value for smoke tests).",
    )
    parser.add_argument(
        "--n-random-trials",
        type=int,
        default=N_RANDOM_TRIALS,
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_cs007_repair(
            args.per_image_csv,
            args.features_csv,
            args.output_dir,
            n_bootstrap=args.n_bootstrap,
            n_random_trials=args.n_random_trials,
            seed=args.seed,
            dataset_root=args.dataset_root,
        )
    except (FileNotFoundError, FileExistsError, ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(result["report"])
    destination = Path(args.output_dir)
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
    ):
        print(f"{name}: {destination / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
