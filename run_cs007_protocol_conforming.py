"""Protocol-conforming CS-007 nested analysis (research_protocol.md §7)."""

import argparse
import sys
from pathlib import Path

from crackscout.cs007_repair import N_BOOTSTRAP_DEFAULT, N_RANDOM_TRIALS, run_cs007_protocol_conforming


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run nested CV with failure-proportion selection (§7), secondary mean-loss, "
            "§9 Laplacian comparator, and identity-preserving bootstrap. "
            "Writes a new directory; does not overwrite mean-loss CS-007 outputs."
        )
    )
    parser.add_argument(
        "--per-image-csv",
        default="outputs/deepcrack_evaluation/per_image.csv",
    )
    parser.add_argument(
        "--features-csv",
        default="outputs/deepcrack_quality_analysis/joined_features.csv",
    )
    parser.add_argument("--dataset-root", default="data/DeepCrack/dataset")
    parser.add_argument(
        "--output-dir",
        default="outputs/deepcrack_cs007_protocol_conforming",
    )
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP_DEFAULT)
    parser.add_argument("--n-random-trials", type=int, default=N_RANDOM_TRIALS)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_cs007_protocol_conforming(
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
        "nested_cv_failure_proportion.csv",
        "nested_cv_mean_loss_secondary.csv",
        "nested_cv_laplacian.csv",
        "coverage_shortfalls.json",
        "bootstrap_summary.csv",
        "duplicate_audit.json",
        "near_duplicate_candidates.csv",
        "experiment_log.md",
    ):
        print(f"{name}: {destination / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
