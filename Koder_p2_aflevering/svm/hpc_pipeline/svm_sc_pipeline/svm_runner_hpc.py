from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
try:
    import resource
except ImportError:  # pragma: no cover
    resource = None
import sys
from typing import Any, Dict, Optional, Sequence

DEFAULT_INNER_THREADS = os.getenv("SVM_HPC_INNER_THREADS", "1")
for _env_name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_name, DEFAULT_INNER_THREADS)

SUPERCOMPUTER_ROOT = Path(__file__).resolve().parent.parent

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "svm_sc_pipeline"

from .svm_config import (
    DEFAULT_CALIBRATION_CV,
    DEFAULT_C_VALUES,
    DEFAULT_DEV_MAX_FEATURES,
    DEFAULT_DEV_MAX_ROWS,
    DEFAULT_MAX_ESTIMATED_FEATURE_GB,
    DEFAULT_MAX_FEATURES,
    DEFAULT_MAX_ITER,
    DEFAULT_MIN_DF,
    DEFAULT_MAX_ROWS,
    DEFAULT_MAX_WORKERS,
    DEFAULT_MEMORY_ESTIMATE_SAMPLE_ROWS,
    DEFAULT_MEMORY_LIMIT_GB,
    DEFAULT_MODEL_FILENAME,
    DEFAULT_NGRAM_RANGE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SAMPLE_MODE,
    DEFAULT_TEST_SIZE,
    FAST_FULL_MAX_FEATURES,
    FAST_FULL_MIN_DF,
    PARQUET_PATH,
    RANDOM_STATE,
    TARGET_LABELS,
)
from .svm_dataset import build_hybrid_examples, load_filtered_dataframe, select_dataframe_rows
from .svm_training import (
    build_feature_matrix,
    estimate_feature_build_bytes,
    format_bytes,
    make_hybrid_classifier,
    save_model,
    select_c_by_validation,
    sparse_matrix_nbytes,
    train_calibrated_linear_svm,
    train_linear_svm,
)


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def default_n_jobs() -> int:
    for env_name in ("SLURM_CPUS_PER_TASK", "PBS_NP", "NSLOTS"):
        value = os.getenv(env_name)
        if not value:
            continue
        try:
            parsed = int(value)
        except ValueError:
            continue
        if parsed > 0:
            return parsed
    return os.cpu_count() or 1


def resolve_max_workers(default_jobs: int) -> int:
    env_limit = env_int("SVM_HPC_MAX_WORKERS", DEFAULT_MAX_WORKERS)
    return max(1, min(default_jobs, env_limit))


def resolve_memory_limit_gb() -> float:
    return env_float("SVM_HPC_MEMORY_LIMIT_GB", DEFAULT_MEMORY_LIMIT_GB)


def apply_memory_limit(memory_limit_gb: float) -> str:
    if memory_limit_gb <= 0:
        return "disabled"
    if resource is None or not hasattr(resource, "RLIMIT_AS"):
        return "unsupported_on_this_platform"

    limit_bytes = int(memory_limit_gb * (1024 ** 3))
    soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_AS)
    infinite_values = {-1}
    if hasattr(resource, "RLIM_INFINITY"):
        infinite_values.add(resource.RLIM_INFINITY)

    effective_limit = limit_bytes
    if hard_limit not in infinite_values:
        effective_limit = min(limit_bytes, hard_limit)

    resource.setrlimit(resource.RLIMIT_AS, (effective_limit, hard_limit))
    return f"active:{effective_limit}"


def parse_c_values(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HPC-oriented hybrid SVM workflow for TARGET_LABELS + NON_PII.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--parquet-path", default=str(PARQUET_PATH))
    parser.add_argument(
        "--model-output-path",
        default="",
        help="Optional explicit model path. If omitted, the model is saved inside the HPC output directory.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run-name", default="", help="Optional run label. If omitted, a timestamp-based name is generated.")
    parser.add_argument(
        "--execution-profile",
        choices=["fast_full", "balanced", "three_way"],
        default="three_way",
        help="three_way uses explicit train/validation/test splits for hybrid model selection.",
    )
    parser.add_argument("--dev-mode", action="store_true", help="Use faster development defaults.")
    parser.add_argument("--max-rows", type=int, default=None, help="Use <=0 for all rows.")
    parser.add_argument(
        "--sample-mode",
        choices=["random", "head"],
        default=DEFAULT_SAMPLE_MODE,
        help="How max_rows is selected from the filtered parquet data.",
    )
    parser.add_argument("--sample-random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--max-features", type=int, default=None)
    parser.add_argument("--min-df", type=int, default=None)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--grid-c-values", default=",".join(str(value) for value in DEFAULT_C_VALUES))
    parser.add_argument("--calibration-cv", type=int, default=DEFAULT_CALIBRATION_CV)
    parser.add_argument("--c", type=float, default=None, help="Explicit C value used when selection is skipped.")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=default_n_jobs(),
        help="Worker processes available on the current node.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=resolve_max_workers(default_n_jobs()),
        help="Hard cap on worker processes to avoid RAM pressure per node.",
    )
    parser.add_argument(
        "--memory-limit-gb",
        type=float,
        default=resolve_memory_limit_gb(),
        help="Hard per-process memory limit in GB on Linux. Use <=0 to disable.",
    )
    parser.add_argument("--skip-cv", action="store_true", help="Skip validation-based C selection.")
    parser.add_argument("--skip-final-train", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--memory-estimate-sample-rows", type=int, default=DEFAULT_MEMORY_ESTIMATE_SAMPLE_ROWS)
    parser.add_argument(
        "--max-estimated-feature-gb",
        type=float,
        default=min(DEFAULT_MAX_ESTIMATED_FEATURE_GB, resolve_memory_limit_gb()),
    )
    parser.add_argument("--allow-large-memory-build", action="store_true")
    return parser.parse_args()


def resolve_max_rows(args: argparse.Namespace) -> Optional[int]:
    max_rows = args.max_rows
    if max_rows is None:
        max_rows = DEFAULT_DEV_MAX_ROWS if args.dev_mode else DEFAULT_MAX_ROWS
    if max_rows is not None and max_rows <= 0:
        return None
    return max_rows


def resolve_max_features(args: argparse.Namespace) -> int:
    if args.max_features is not None and args.max_features > 0:
        return args.max_features
    if args.dev_mode:
        return DEFAULT_DEV_MAX_FEATURES
    if args.execution_profile == "fast_full":
        return FAST_FULL_MAX_FEATURES
    return DEFAULT_MAX_FEATURES


def resolve_min_df(args: argparse.Namespace) -> int:
    if args.min_df is not None and args.min_df > 0:
        return args.min_df
    if args.execution_profile == "fast_full" and not args.dev_mode:
        return FAST_FULL_MIN_DF
    return DEFAULT_MIN_DF


def use_three_way_split(args: argparse.Namespace) -> bool:
    return args.execution_profile == "three_way"


def should_run_test(args: argparse.Namespace) -> bool:
    if args.skip_test:
        return False
    return args.execution_profile != "fast_full" or args.dev_mode


def validate_split_sizes(args: argparse.Namespace) -> None:
    if not use_three_way_split(args):
        return
    if not (0.0 < args.test_size < 1.0):
        raise ValueError("--test-size must be between 0 and 1.")
    if not (0.0 < args.validation_size < 1.0):
        raise ValueError("--validation-size must be between 0 and 1.")
    if args.test_size + args.validation_size >= 1.0:
        raise ValueError("--test-size + --validation-size must be less than 1.")


def make_run_name(run_name: str) -> str:
    if run_name:
        return run_name
    return f"svm_hybrid_hpc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def prepare_output_paths(output_dir: str, run_name: str, explicit_model_path: str) -> Dict[str, Path]:
    base_dir = Path(output_dir).resolve() / run_name
    base_dir.mkdir(parents=True, exist_ok=True)
    if explicit_model_path:
        model_path = Path(explicit_model_path).resolve()
        model_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        model_path = base_dir / DEFAULT_MODEL_FILENAME

    return {
        "base_dir": base_dir,
        "model_path": model_path,
        "meta_json": base_dir / "svm_training_run_meta.json",
        "results_csv": base_dir / "svm_results_summary.csv",
    }


def save_metadata(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def flatten_report(prefix: str, report: Dict[str, Any] | None) -> Dict[str, Any]:
    if not report:
        return {}

    row: Dict[str, Any] = {}
    for label_name in ("NON_PII", *sorted(TARGET_LABELS), "macro avg", "weighted avg"):
        metrics = report.get(label_name, {})
        normalized_label = label_name.replace(" ", "_").lower()
        for metric_name in ("precision", "recall", "f1-score", "support"):
            value = metrics.get(metric_name)
            if value is not None:
                row[f"{prefix}_{normalized_label}_{metric_name.replace('-', '_')}"] = value

    accuracy = report.get("accuracy")
    if accuracy is not None:
        row[f"{prefix}_accuracy"] = accuracy

    return row


def save_results_csv(
    path: Path,
    *,
    run_name: str,
    max_rows: Optional[int],
    max_features: int,
    c_values: Sequence[float],
    selected_c: Optional[float],
    validation_report: Dict[str, Any] | None,
    test_report: Dict[str, Any] | None,
) -> None:
    row: Dict[str, Any] = {
        "run_name": run_name,
        "max_rows": "all" if max_rows is None else max_rows,
        "max_features": max_features,
        "grid_c_values": ",".join(str(value) for value in c_values),
        "selected_c": selected_c,
    }
    row.update(flatten_report("validation", validation_report))
    row.update(flatten_report("test", test_report))

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def print_target_distribution(title: str, labels: Sequence[str]) -> None:
    counts = Counter(label for label in labels if label != "NON_PII")
    print(f"\n{title}")
    for label in sorted(TARGET_LABELS):
        print(f"  {label}: {counts.get(label, 0)}")


def print_pool_profile(dataframe_rows: int, stats: Counter) -> None:
    print("\nHybrid example pool")
    print(f"  Rows: {dataframe_rows}")
    print(f"  Extracted pairs: {stats.get('pairs_total', 0)}")
    print(f"  Binary class balance: NON_PII={stats.get('binary::NON_PII', 0)}, PII={stats.get('binary::PII', 0)}")
    print(f"  Rows without usable annotations: {stats.get('rows_without_usable_annotations', 0)}")
    print_target_distribution("Target label distribution", [key.replace('target::', '') for key, count in stats.items() for _ in range(count) if key.startswith('target::')])


def classification_report_dict(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> Dict[str, Any]:
    labels = ["NON_PII", *sorted(TARGET_LABELS)]
    return classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=labels,
        digits=4,
        output_dict=True,
        zero_division=0,
    )


def print_hybrid_report(title: str, report: Dict[str, Any]) -> None:
    print(f"\n{title}")
    for label in ["NON_PII", *sorted(TARGET_LABELS)]:
        metrics = report.get(label)
        if metrics is None:
            continue
        print(
            f"  {label}: precision={metrics.get('precision', 0.0):.4f}, "
            f"recall={metrics.get('recall', 0.0):.4f}, "
            f"f1={metrics.get('f1-score', 0.0):.4f}, "
            f"support={int(metrics.get('support', 0))}"
        )
    macro = report.get("macro avg", {})
    weighted = report.get("weighted avg", {})
    print(f"  accuracy={report.get('accuracy', 0.0):.4f}")
    print(f"  macro_f1={macro.get('f1-score', 0.0):.4f}")
    print(f"  weighted_f1={weighted.get('f1-score', 0.0):.4f}")


def extract_label_summary(report: Dict[str, Any] | None) -> Dict[str, Any]:
    if not report:
        return {}
    summary = {
        "accuracy": float(report.get("accuracy", 0.0)),
        "macro_f1": float(report.get("macro avg", {}).get("f1-score", 0.0)),
        "weighted_f1": float(report.get("weighted avg", {}).get("f1-score", 0.0)),
        "labels": {},
    }
    for label in sorted(TARGET_LABELS):
        metrics = report.get(label, {})
        summary["labels"][label] = {
            "precision": float(metrics.get("precision", 0.0)),
            "recall": float(metrics.get("recall", 0.0)),
            "f1": float(metrics.get("f1-score", 0.0)),
            "support": int(metrics.get("support", 0)),
        }
    return summary


def evaluate_hybrid_model(model, texts: Sequence[str], y_true: Sequence[str]) -> Dict[str, Any]:
    predictions = model.predict(list(texts))
    y_pred = [result["label"] for result in predictions]
    report = classification_report_dict(y_true, y_pred)
    return {
        "report": report,
        "predictions": predictions,
        "y_pred": y_pred,
    }


def main() -> None:
    args = parse_args()
    validate_split_sizes(args)
    memory_limit_status = apply_memory_limit(args.memory_limit_gb)
    max_rows = resolve_max_rows(args)
    max_features = resolve_max_features(args)
    min_df = resolve_min_df(args)
    c_values = parse_c_values(args.grid_c_values)
    run_name = make_run_name(args.run_name)
    paths = prepare_output_paths(args.output_dir, run_name, args.model_output_path)
    effective_worker_cap = max(1, args.max_workers)
    requested_n_jobs = max(1, args.n_jobs)
    capped_n_jobs = min(requested_n_jobs, effective_worker_cap)
    run_test = should_run_test(args)
    is_three_way = use_three_way_split(args)

    print("=" * 80)
    print("HYBRID SVM TRAINING CONFIGURATION")
    print("=" * 80)
    print(f"run_name: {run_name}")
    print(f"output_dir: {paths['base_dir']}")
    print(f"model_output_path: {paths['model_path']}")
    print(f"execution_profile: {args.execution_profile}")
    print(f"max_rows: {max_rows if max_rows is not None else 'all'}")
    print(f"test_size: {args.test_size}")
    print(f"validation_size: {args.validation_size}")
    print(f"max_features: {max_features}")
    print(f"min_df: {min_df}")
    print(f"max_iter: {args.max_iter}")
    print(f"grid_c_values: {c_values}")
    print(f"calibration_cv: {args.calibration_cv}")
    print(f"n_jobs_requested: {requested_n_jobs}")
    print(f"max_workers: {effective_worker_cap}")
    print(f"n_jobs_after_cap: {capped_n_jobs}")
    print(f"memory_limit_gb: {args.memory_limit_gb}")
    print(f"memory_limit_status: {memory_limit_status}")
    print(f"run_test: {run_test}")
    print(f"diagnostics_only: {args.diagnostics_only}")

    full_df = load_filtered_dataframe(args.parquet_path)
    print(f"\nRows after filtering: {len(full_df)}")
    selected_df = select_dataframe_rows(
        full_df,
        max_rows=max_rows,
        sample_mode=args.sample_mode,
        sample_random_state=args.sample_random_state,
    )
    print(f"Rows selected for run: {len(selected_df)}")

    texts, hybrid_labels, binary_labels, stats = build_hybrid_examples(selected_df, description="Build hybrid SVM examples")
    print_pool_profile(len(selected_df), stats)
    if not texts:
        print("Error: no usable examples extracted from the dataset.")
        sys.exit(1)

    if args.diagnostics_only:
        save_metadata(
            paths["meta_json"],
            {
                "run_name": run_name,
                "args": vars(args),
                "max_rows_resolved": max_rows,
                "max_features_resolved": max_features,
                "stats": dict(stats),
                "status": "diagnostics_only",
            },
        )
        print("\nDiagnostics-only mode: stopping before feature build and training.")
        print(f"Saved run metadata to: {paths['meta_json']}")
        return

    if is_three_way:
        train_val_texts, test_texts, train_val_hybrid, test_hybrid, train_val_binary, test_binary = train_test_split(
            texts,
            hybrid_labels,
            binary_labels,
            test_size=args.test_size,
            random_state=RANDOM_STATE,
            stratify=hybrid_labels,
        )
        val_share_within_train_val = args.validation_size / (1.0 - args.test_size)
        train_texts, val_texts, train_hybrid, val_hybrid, train_binary, val_binary = train_test_split(
            train_val_texts,
            train_val_hybrid,
            train_val_binary,
            test_size=val_share_within_train_val,
            random_state=RANDOM_STATE,
            stratify=train_val_hybrid,
        )
        print("\nData split:")
        print(f"  Train examples:      {len(train_texts)} ({len(train_texts) / len(texts):.2%})")
        print(f"  Validation examples: {len(val_texts)} ({len(val_texts) / len(texts):.2%})")
        print(f"  Test examples:       {len(test_texts)} ({len(test_texts) / len(texts):.2%})")
        print_target_distribution("Train target distribution", train_hybrid)
        print_target_distribution("Validation target distribution", val_hybrid)
        print_target_distribution("Test target distribution", test_hybrid)
    elif run_test:
        train_texts, test_texts, train_hybrid, test_hybrid, train_binary, test_binary = train_test_split(
            texts,
            hybrid_labels,
            binary_labels,
            test_size=args.test_size,
            random_state=RANDOM_STATE,
            stratify=hybrid_labels,
        )
        val_texts, val_hybrid, val_binary = [], [], []
        print("\nData split:")
        print(f"  Train examples: {len(train_texts)} ({len(train_texts) / len(texts):.2%})")
        print(f"  Test examples:  {len(test_texts)} ({len(test_texts) / len(texts):.2%})")
    else:
        train_texts, train_hybrid, train_binary = texts, hybrid_labels, binary_labels
        val_texts, val_hybrid, val_binary = [], [], []
        test_texts, test_hybrid, test_binary = [], [], []
        print("\nData split:")
        print(f"  Train examples: {len(train_texts)} (100.00%)")

    estimate_source = list(train_texts) + list(val_texts)
    if args.memory_estimate_sample_rows > 0:
        print("\nEstimating RAM needed for feature build...")
        estimate = estimate_feature_build_bytes(
            estimate_source,
            sample_rows=args.memory_estimate_sample_rows,
            max_features=max_features,
            ngram_range=DEFAULT_NGRAM_RANGE,
            min_df=min_df,
        )
        estimated_total_gb = estimate["estimated_total_bytes"] / (1024 ** 3)
        print(f"  Sample rows: {int(estimate['sample_rows'])}")
        print(f"  Sample feature size: {format_bytes(estimate['sample_total_bytes'])}")
        print(f"  Approx bytes per row: {format_bytes(estimate['bytes_per_row'])}")
        print(f"  Estimated full feature size: {format_bytes(estimate['estimated_total_bytes'])}")
        if estimated_total_gb > args.max_estimated_feature_gb and not args.allow_large_memory_build:
            print("\nError: estimated feature build is too large for a safe in-memory run.")
            sys.exit(1)

    binary_encoder = LabelEncoder().fit(["NON_PII", "PII"])
    target_encoder = LabelEncoder().fit(sorted(TARGET_LABELS))

    print("\nBuilding training feature matrices...")
    X_train, tfidf = build_feature_matrix(
        train_texts,
        max_features=max_features,
        ngram_range=DEFAULT_NGRAM_RANGE,
        min_df=min_df,
        fit=True,
    )
    print(f"Train matrix shape: {X_train.shape}")
    print(f"Train matrix size: {format_bytes(sparse_matrix_nbytes(X_train))}")

    target_train_indices = [index for index, label in enumerate(train_hybrid) if label != "NON_PII"]
    if not target_train_indices:
        print("Error: no target-label examples in the training split.")
        sys.exit(1)

    selected_c = float(args.c if args.c is not None else 1.0)
    validation_report: Dict[str, Any] | None = None

    if is_three_way and val_texts and not args.skip_cv:
        X_val, _ = build_feature_matrix(
            val_texts,
            tfidf=tfidf,
            max_features=max_features,
            ngram_range=DEFAULT_NGRAM_RANGE,
            min_df=min_df,
            fit=False,
        )
        target_val_indices = [index for index, label in enumerate(val_hybrid) if label != "NON_PII"]
        if target_val_indices:
            X_target_train = X_train[target_train_indices]
            y_target_train = target_encoder.transform([train_hybrid[index] for index in target_train_indices])
            X_target_val = X_val[target_val_indices]
            y_target_val = target_encoder.transform([val_hybrid[index] for index in target_val_indices])
            print("\nSelecting C on target-label validation macro-F1...")
            selection = select_c_by_validation(
                X_target_train,
                y_target_train,
                X_target_val,
                y_target_val,
                c_values=c_values,
                n_jobs=capped_n_jobs,
                random_state=RANDOM_STATE,
                max_iter=args.max_iter,
                timer_message="Validation sweep",
            )
            selected_c = float(selection["best_c"])
            print(f"Validation workers actually used: {selection['workers_used']}")
            print(f"Best C from validation: {selected_c}")
            print(f"Best target validation macro-F1: {selection['best_score']:.4f}")

    if args.skip_final_train:
        save_results_csv(
            paths["results_csv"],
            run_name=run_name,
            max_rows=max_rows,
            max_features=max_features,
            c_values=c_values,
            selected_c=selected_c,
            validation_report=None,
            test_report=None,
        )
        save_metadata(
            paths["meta_json"],
            {
                "run_name": run_name,
                "args": vars(args),
                "max_rows_resolved": max_rows,
                "max_features_resolved": max_features,
                "selected_c": selected_c,
                "stats": dict(stats),
                "status": "skip_final_train",
            },
        )
        print("\nFinal training skipped.")
        return

    final_train_texts = list(train_texts)
    final_train_hybrid = list(train_hybrid)
    final_train_binary = list(train_binary)
    if is_three_way:
        final_train_texts.extend(val_texts)
        final_train_hybrid.extend(val_hybrid)
        final_train_binary.extend(val_binary)

    print("\nBuilding final training matrix...")
    X_final, tfidf = build_feature_matrix(
        final_train_texts,
        max_features=max_features,
        ngram_range=DEFAULT_NGRAM_RANGE,
        min_df=min_df,
        fit=True,
    )
    print(f"Final train matrix shape: {X_final.shape}")
    print(f"Final train matrix size: {format_bytes(sparse_matrix_nbytes(X_final))}")

    y_binary_final = binary_encoder.transform(final_train_binary)
    target_final_indices = [index for index, label in enumerate(final_train_hybrid) if label != "NON_PII"]
    y_target_final = target_encoder.transform([final_train_hybrid[index] for index in target_final_indices])
    X_target_final = X_final[target_final_indices]

    print("\nTraining calibrated binary gate...")
    binary_model = train_calibrated_linear_svm(
        X_final,
        y_binary_final,
        c_value=selected_c,
        calibration_cv=args.calibration_cv,
        random_state=RANDOM_STATE,
        max_iter=args.max_iter,
        timer_message="Binary calibration",
    )
    print("\nTraining calibrated multiclass target model...")
    target_model = train_calibrated_linear_svm(
        X_target_final,
        y_target_final,
        c_value=selected_c,
        calibration_cv=args.calibration_cv,
        random_state=RANDOM_STATE,
        max_iter=args.max_iter,
        timer_message="Target calibration",
    )

    hybrid_model = make_hybrid_classifier(binary_model, target_model, tfidf, binary_encoder, target_encoder)

    if is_three_way and val_texts:
        validation_evaluation = evaluate_hybrid_model(hybrid_model, val_texts, val_hybrid)
        validation_report = validation_evaluation["report"]
        print_hybrid_report("Validation hybrid report", validation_report)

    test_report: Dict[str, Any] | None = None
    if run_test and test_texts:
        test_evaluation = evaluate_hybrid_model(hybrid_model, test_texts, test_hybrid)
        test_report = test_evaluation["report"]
        print_hybrid_report("Hold-out hybrid report", test_report)

    metadata = {
        "random_state": RANDOM_STATE,
        "max_rows": max_rows,
        "sample_mode": args.sample_mode,
        "sample_random_state": args.sample_random_state,
        "test_size": args.test_size,
        "validation_size": args.validation_size,
        "max_features": max_features,
        "min_df": min_df,
        "max_iter": args.max_iter,
        "grid_c_values": list(c_values),
        "selected_c": selected_c,
        "calibration_cv": args.calibration_cv,
        "execution_profile": args.execution_profile,
        "train_examples_final": len(final_train_texts),
        "target_labels": sorted(TARGET_LABELS),
        "n_jobs_requested": requested_n_jobs,
        "max_workers": effective_worker_cap,
        "n_jobs_after_cap": capped_n_jobs,
        "memory_limit_gb": args.memory_limit_gb,
        "memory_limit_status": memory_limit_status,
        "feature_version": "hybrid_target_svm_v1",
        "run_name": run_name,
    }

    if not args.no_save:
        save_model(hybrid_model, str(paths["model_path"]), metadata)

    save_metadata(
        paths["meta_json"],
        {
            "run_name": run_name,
            "args": vars(args),
            "max_rows_resolved": max_rows,
            "max_features_resolved": max_features,
            "selected_c": selected_c,
            "stats": dict(stats),
            "model_output_path": str(paths["model_path"]),
            "saved_model": not args.no_save,
            "validation_report": validation_report,
            "validation_summary": extract_label_summary(validation_report),
            "test_report": test_report,
            "test_summary": extract_label_summary(test_report),
            "status": "completed",
        },
    )
    save_results_csv(
        paths["results_csv"],
        run_name=run_name,
        max_rows=max_rows,
        max_features=max_features,
        c_values=c_values,
        selected_c=selected_c,
        validation_report=validation_report,
        test_report=test_report,
    )
    print(f"Saved run metadata to: {paths['meta_json']}")
    print(f"Saved results CSV to: {paths['results_csv']}")


if __name__ == "__main__":
    main()
