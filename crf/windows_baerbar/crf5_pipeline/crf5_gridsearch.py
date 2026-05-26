from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List

from sklearn.model_selection import train_test_split

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "crf5_pipeline"

from .crf5_config import DEFAULT_N_JOBS, DEFAULT_TEST_SIZE, PARQUET_PATH, RANDOM_STATE
from .crf5_dataset import build_crf_dataset, load_filtered_dataframe, select_dataframe_rows
from .crf5_gridsearch_shared import (
    DEFAULT_MAX_ROWS,
    DEFAULT_PRIMARY_METRIC,
    build_param_grid,
    evaluate_stage_configs,
    parse_int_list,
    ranking_key,
    save_results,
    stage_summary,
)
from .crf5_reporting import print_issue_summary
from .crf5_validation import (
    build_multilabel_stratified_folds,
    build_sample_label_sets,
    compute_label_counts,
    print_fold_label_coverage,
    print_label_coverage_warnings,
)

DEFAULT_SAMPLE_MODE = "random"
DEFAULT_FINAL_FOLDS = 3
DEFAULT_STAGE_FOLDS = [1, 2, 3]
DEFAULT_STAGE_TOP_K = [20, 6, 2]
DEFAULT_RESULTS_CSV = "crf_5edition_gridsearch_results.csv"
DEFAULT_BEST_JSON = "crf_5edition_gridsearch_best.json"
DEFAULT_PARALLEL_BACKEND = "threading"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Budgeted grid search for CRF_5edition hyperparameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--parquet-path", default=PARQUET_PATH)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help="Rows loaded before dev/test split.")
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
    parser.add_argument("--final-folds", type=int, default=DEFAULT_FINAL_FOLDS, help="Folds for final stage.")
    parser.add_argument(
        "--stage-folds",
        default="1,2,3",
        help="Comma-separated folds used in each search stage.",
    )
    parser.add_argument(
        "--stage-top-k",
        default="20,6,2",
        help="Comma-separated survivor counts after each stage.",
    )
    parser.add_argument(
        "--primary-metric",
        choices=["entity_f1", "token_macro_f1"],
        default=DEFAULT_PRIMARY_METRIC,
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=DEFAULT_N_JOBS,
        help="Parallel configs per stage. Use -1 for all logical CPUs.",
    )
    parser.add_argument(
        "--parallel-backend",
        choices=["threading", "loky"],
        default=DEFAULT_PARALLEL_BACKEND,
        help="Threading shares memory better on Windows; loky uses separate processes.",
    )
    parser.add_argument(
        "--drop-noisy-dev-samples",
        action="store_true",
        help="Drop dev samples with severe alignment issues before grid search.",
    )
    parser.add_argument("--results-csv", default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--best-json", default=DEFAULT_BEST_JSON)
    return parser.parse_args()




def main() -> None:
    args = parse_args()
    if args.max_rows is not None and args.max_rows <= 0:
        args.max_rows = None
    stage_folds = parse_int_list(args.stage_folds)
    stage_top_k = parse_int_list(args.stage_top_k)

    if len(stage_folds) != len(stage_top_k):
        raise ValueError("stage-folds and stage-top-k must have the same length.")

    if stage_folds[-1] != args.final_folds:
        raise ValueError("The last stage-folds value must match --final-folds.")

    print("=" * 80)
    print("CRF_5 GRID SEARCH CONFIGURATION")
    print("=" * 80)
    print(f"max_rows: {args.max_rows}")
    print(f"sample_mode: {args.sample_mode}")
    print(f"sample_random_state: {args.sample_random_state}")
    print(f"test_size: {args.test_size}")
    print(f"final_folds: {args.final_folds}")
    print(f"stage_folds: {stage_folds}")
    print(f"stage_top_k: {stage_top_k}")
    print(f"primary_metric: {args.primary_metric}")
    print(f"n_jobs: {args.n_jobs}")
    print(f"parallel_backend: {args.parallel_backend}")
    print(f"drop_noisy_dev_samples: {args.drop_noisy_dev_samples}")
    print(f"full_grid_size: {len(build_param_grid())}")

    full_df = load_filtered_dataframe(args.parquet_path)
    selected_df = select_dataframe_rows(
        full_df,
        max_rows=args.max_rows,
        sample_mode=args.sample_mode,
        sample_random_state=args.sample_random_state,
    )
    dev_df, _ = train_test_split(
        selected_df,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    dev_df = dev_df.reset_index(drop=True)

    print(f"\nRows after filtering: {len(full_df)}")
    print(f"Rows selected for search pool: {len(selected_df)}")
    print(f"Dev rows used for search: {len(dev_df)}")

    X_dev, y_dev, dev_samples, dev_issues = build_crf_dataset(
        dev_df,
        description="CRF_5 gridsearch dev dataset",
        skip_noisy_samples=args.drop_noisy_dev_samples,
    )
    print(f"Dev sequences built: {len(X_dev)}")
    print_issue_summary("Gridsearch dev", dev_issues, limit=10)

    if len(X_dev) < args.final_folds:
        raise ValueError("Not enough sequences for the requested number of folds.")

    label_sets = build_sample_label_sets(dev_samples)
    label_counts = compute_label_counts(label_sets)
    print_label_coverage_warnings(label_counts, args.final_folds)

    folds = build_multilabel_stratified_folds(label_sets, n_splits=args.final_folds)
    print_fold_label_coverage(folds, label_sets)

    current_pool = build_param_grid()
    all_results: List[Dict[str, Any]] = []
    started = time.time()

    for stage_no, (fold_count, survivor_count) in enumerate(zip(stage_folds, stage_top_k), start=1):
        print("\n" + "-" * 80)
        print(f"Evaluating stage {stage_no}: {len(current_pool)} configs, {fold_count} fold(s)")
        print("-" * 80)

        fold_indices = list(range(fold_count))
        stage_results = evaluate_stage_configs(
            stage_no=stage_no,
            configs=current_pool,
            fold_indices=fold_indices,
            folds=folds,
            X_dev=X_dev,
            y_dev=y_dev,
            dev_samples=dev_samples,
            n_jobs=args.n_jobs,
            parallel_backend=args.parallel_backend,
        )

        all_results.extend(stage_results)
        ranked = sorted(stage_results, key=lambda result: ranking_key(result, args.primary_metric), reverse=True)
        current_pool = [result["config"] for result in ranked[:survivor_count]]
        stage_summary(stage_no, fold_count, survivor_count, stage_results, args.primary_metric)

    final_stage = [result for result in all_results if result["stage"] == len(stage_folds)]
    final_ranked = sorted(final_stage, key=lambda result: ranking_key(result, args.primary_metric), reverse=True)
    best_result = final_ranked[0]

    print("\n" + "=" * 80)
    print("BEST CONFIGURATION")
    print("=" * 80)
    print(best_result["config_id"])
    print(f"entity_f1_mean: {best_result['entity_f1_mean']:.4f}")
    print(f"token_macro_f1_mean: {best_result['token_macro_f1_mean']:.4f}")
    print(f"runtime_seconds: {best_result['runtime_seconds']:.2f}")
    print(f"total_search_time_seconds: {time.time() - started:.2f}")

    save_results(all_results, args.results_csv, args.best_json, args.primary_metric)


if __name__ == "__main__":
    main()
