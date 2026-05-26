from __future__ import annotations

import argparse
import gc
import os
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

from sklearn.model_selection import train_test_split

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "crf5_pipeline"

from .crf5_config import (
    ANNOTATION_COL,
    DEFAULT_CRF_CONFIG,
    DEFAULT_DEV_MAX_ROWS,
    DEFAULT_DEV_N_SPLITS,
    DEFAULT_MAX_ESTIMATED_BUILD_GB,
    DEFAULT_MAX_ROWS,
    DEFAULT_MEMORY_ESTIMATE_SAMPLE_ROWS,
    DEFAULT_N_JOBS,
    DEFAULT_N_SPLITS,
    DEFAULT_TEST_SIZE,
    DEV_CRF_CONFIG,
    PARQUET_PATH,
    RANDOM_STATE,
    TEXT_COL,
)
from .crf5_dataset import build_crf_dataset, has_severe_alignment_issues, load_filtered_dataframe, select_dataframe_rows
from .crf5_metrics import evaluate_entities, evaluate_token_labels, summarize_cv_results
from .crf5_reporting import (
    print_dataframe_profile,
    print_entity_distribution,
    print_example_predictions,
    print_issue_summary,
    print_metrics_block,
    print_sample_quality,
)
from .crf5_training import estimate_dataset_build_bytes, format_bytes, save_model, train_crf_model
from .crf5_validation import run_multilabel_cross_validation


MODEL_OUTPUT_PATH = "crf_pii_model_v5.pkl"
DEFAULT_SAMPLE_MODE = "random"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CRF_5edition: cleaner CRF workflow with random sampling and dataset diagnostics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--parquet-path", default=PARQUET_PATH)
    parser.add_argument("--model-output-path", default=MODEL_OUTPUT_PATH)
    parser.add_argument("--dev-mode", action="store_true", help="Use faster development defaults.")
    parser.add_argument("--max-rows", type=int, default=None, help="Use <=0 for all rows.")
    parser.add_argument(
        "--sample-mode",
        choices=["random", "head"],
        default=DEFAULT_SAMPLE_MODE,
        help="How max_rows is selected from the filtered parquet data.",
    )
    parser.add_argument(
        "--sample-random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed used when sample-mode=random.",
    )
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS)
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--skip-final-train", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--diagnostics-only", action="store_true", help="Stop after dataset diagnostics.")
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--memory-estimate-sample-rows", type=int, default=DEFAULT_MEMORY_ESTIMATE_SAMPLE_ROWS)
    parser.add_argument("--max-estimated-build-gb", type=float, default=DEFAULT_MAX_ESTIMATED_BUILD_GB)
    parser.add_argument("--allow-large-memory-build", action="store_true")
    parser.add_argument("--drop-noisy-dev-samples", action="store_true")
    parser.add_argument("--c1", type=float, default=None)
    parser.add_argument("--c2", type=float, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--all-possible-transitions", action="store_true", default=None)
    parser.add_argument("--no-all-possible-transitions", action="store_false", dest="all_possible_transitions")
    return parser.parse_args()


def make_runtime_config(args: argparse.Namespace) -> Tuple[Optional[int], int, Dict[str, Any]]:
    max_rows = args.max_rows
    if max_rows is None:
        max_rows = DEFAULT_DEV_MAX_ROWS if args.dev_mode else DEFAULT_MAX_ROWS
    if max_rows is not None and max_rows <= 0:
        max_rows = None

    n_splits = args.n_splits
    if n_splits is None:
        n_splits = DEFAULT_DEV_N_SPLITS if args.dev_mode else DEFAULT_N_SPLITS

    crf_config = dict(DEV_CRF_CONFIG if args.dev_mode else DEFAULT_CRF_CONFIG)
    if args.c1 is not None:
        crf_config["c1"] = args.c1
    if args.c2 is not None:
        crf_config["c2"] = args.c2
    if args.max_iterations is not None:
        crf_config["max_iterations"] = args.max_iterations
    if args.all_possible_transitions is not None:
        crf_config["all_possible_transitions"] = args.all_possible_transitions

    return max_rows, n_splits, crf_config


def filter_clean_subset(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
    samples: Sequence[Any],
) -> Tuple[list[Sequence[str]], list[Sequence[str]], list[Any], list[int]]:
    clean_indices = [index for index, sample in enumerate(samples) if not has_severe_alignment_issues(sample.issues)]
    return (
        [y_true[index] for index in clean_indices],
        [y_pred[index] for index in clean_indices],
        [samples[index] for index in clean_indices],
        clean_indices,
    )


def main() -> None:
    args = parse_args()
    max_rows, n_splits, crf_config = make_runtime_config(args)

    print("=" * 80)
    print("CRF_5 CONFIGURATION")
    print("=" * 80)
    print(f"dev_mode: {args.dev_mode}")
    print(f"max_rows: {max_rows if max_rows is not None else 'all'}")
    print(f"sample_mode: {args.sample_mode}")
    print(f"sample_random_state: {args.sample_random_state}")
    print(f"test_size: {args.test_size}")
    print(f"n_splits: {n_splits}")
    print(f"n_jobs: {args.n_jobs}")
    print(f"run_cv: {not args.skip_cv}")
    print(f"train_final: {not args.skip_final_train}")
    print(f"run_test: {not args.skip_test}")
    print(f"save_model: {not args.no_save}")
    print(f"diagnostics_only: {args.diagnostics_only}")
    print(f"drop_noisy_dev_samples: {args.drop_noisy_dev_samples}")
    print(f"crf_config: {crf_config}")

    full_df = load_filtered_dataframe(args.parquet_path)
    print(f"\nRows after filtering: {len(full_df)}")
    print_dataframe_profile("Full filtered dataframe", full_df)

    selected_df = select_dataframe_rows(
        full_df,
        max_rows=max_rows,
        sample_mode=args.sample_mode,
        sample_random_state=args.sample_random_state,
    )
    print_dataframe_profile("Selected training pool", selected_df)

    dev_df, test_df = train_test_split(
        selected_df,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    print("\nData split:")
    print(f"  Dev:  {len(dev_df)} ({len(dev_df) / len(selected_df):.2%})")
    print(f"  Test: {len(test_df)} ({len(test_df) / len(selected_df):.2%})")
    print_dataframe_profile("Dev split", dev_df)
    print_dataframe_profile("Test split", test_df)

    if args.diagnostics_only:
        print("\nDiagnostics-only mode: stopping before dataset build and training.")
        return

    if args.memory_estimate_sample_rows > 0:
        print("\nEstimating RAM needed for dev dataset build...")
        estimate = estimate_dataset_build_bytes(
            dev_df,
            sample_rows=args.memory_estimate_sample_rows,
            skip_noisy_samples=args.drop_noisy_dev_samples,
        )
        estimated_total_gb = estimate["estimated_total_bytes"] / (1024 ** 3)
        print(f"  Sample rows: {int(estimate['sample_rows'])}")
        print(f"  Sample build size: {format_bytes(estimate['sample_total_bytes'])}")
        print(f"  Approx bytes per row: {format_bytes(estimate['bytes_per_row'])}")
        print(f"  Estimated full dev build size: {format_bytes(estimate['estimated_total_bytes'])}")

        if estimated_total_gb > args.max_estimated_build_gb and not args.allow_large_memory_build:
            print("\nError: estimated dev dataset build is too large for a safe in-memory run.")
            print(
                f"Estimated build size is about {estimated_total_gb:.1f} GB, which exceeds the "
                f"configured limit of {args.max_estimated_build_gb:.1f} GB."
            )
            print("This usually causes the process to stall or die during 'Building dev dataset once...'.")
            print("Try one of these:")
            print("  1. Use a smaller --max-rows value.")
            print("  2. Use --dev-mode for faster iteration.")
            print("  3. Raise --max-estimated-build-gb if you intentionally want to risk a very large run.")
            print("  4. Use --allow-large-memory-build to continue anyway.")
            sys.exit(1)

    print("\nBuilding dev dataset once for CV and final training...")
    X_dev, y_dev, dev_samples, dev_issues = build_crf_dataset(
        dev_df,
        description="Dev dataset",
        skip_noisy_samples=args.drop_noisy_dev_samples,
    )
    print(f"Dev sequences: {len(X_dev)}")
    print_issue_summary("Dev", dev_issues)
    print_entity_distribution(dev_samples)
    print_sample_quality("Dev", dev_samples)

    if not X_dev:
        print("Error: no usable dev sequences.")
        sys.exit(1)

    if not args.skip_cv:
        print("\nStarting multilabel-aware cross-validation...")
        cv_results = run_multilabel_cross_validation(
            X_dev=X_dev,
            y_dev=y_dev,
            dev_samples=dev_samples,
            n_splits=n_splits,
            crf_config=crf_config,
            n_jobs=args.n_jobs,
        )
        summary = summarize_cv_results(cv_results)

        print("\n" + "=" * 80)
        print("CROSS-VALIDATION SUMMARY")
        print("=" * 80)
        for key, value in summary.items():
            print(f"{key}: {value}")

    if args.skip_final_train:
        print("\nFinal training skipped.")
        return

    print("\nTraining final model on full dev set...")
    final_model = train_crf_model(
        X_dev,
        y_dev,
        crf_config,
        timer_message="Final training",
    )

    metadata = {
        "text_col": TEXT_COL,
        "annotation_col": ANNOTATION_COL,
        "random_state": RANDOM_STATE,
        "max_rows": max_rows,
        "sample_mode": args.sample_mode,
        "sample_random_state": args.sample_random_state,
        "test_size": args.test_size,
        "n_splits": n_splits,
        "crf_config": crf_config,
        "feature_version": "CRF_5edition_random_sampling_v1",
    }

    if not args.no_save:
        save_model(final_model, args.model_output_path, metadata)

    if args.skip_test:
        print("\nHold-out test skipped.")
        return

    print("\nBuilding hold-out test dataset...")
    X_test, y_test, test_samples, test_issues = build_crf_dataset(test_df, description="Test dataset")
    print(f"Test sequences: {len(X_test)}")
    print_issue_summary("Test", test_issues)
    print_entity_distribution(test_samples)
    print_sample_quality("Test", test_samples)

    if not X_test:
        print("Error: no usable test sequences.")
        return

    print("\nRunning hold-out test...")
    y_test_pred = final_model.predict(X_test)
    token_metrics = evaluate_token_labels(y_test, y_test_pred)
    entity_metrics = evaluate_entities(test_samples, y_test_pred)
    print_metrics_block("HOLD-OUT TEST (ALL SAMPLES)", token_metrics, entity_metrics)
    print_example_predictions(test_samples, y_test, y_test_pred, args.examples)

    y_test_clean, y_pred_clean, clean_samples, clean_indices = filter_clean_subset(y_test, y_test_pred, test_samples)
    if clean_indices and len(clean_indices) < len(test_samples):
        print(
            f"\nClean-only evaluation keeps {len(clean_indices)}/{len(test_samples)} "
            "test samples without severe alignment issues."
        )
        clean_token_metrics = evaluate_token_labels(y_test_clean, y_pred_clean)
        clean_entity_metrics = evaluate_entities(clean_samples, y_pred_clean)
        print_metrics_block("HOLD-OUT TEST (CLEAN SAMPLES ONLY)", clean_token_metrics, clean_entity_metrics)
    elif not clean_indices:
        print("\nClean-only evaluation skipped because every test sample has severe alignment issues.")
    else:
        print("\nClean-only evaluation skipped because all test samples are already clean.")

    del final_model, X_dev, y_dev, dev_samples, X_test, y_test, test_samples, y_test_pred, full_df, selected_df
    gc.collect()


if __name__ == "__main__":
    main()
