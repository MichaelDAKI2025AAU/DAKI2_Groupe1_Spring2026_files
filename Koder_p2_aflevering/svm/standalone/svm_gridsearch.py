from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

from pii_classifier import PIIClassifier, _RULES
from svm_runner import (
    DEFAULT_MODEL_PATH,
    DEFAULT_PARQUET_PATH,
    MAX_ITER,
    build_feature_matrix,
    filter_rare_classes,
    load_training_pairs,
)


DEFAULT_RESULTS_CSV = Path(__file__).resolve().parent / "svm_gridsearch_results.csv"
DEFAULT_BEST_JSON = Path(__file__).resolve().parent / "svm_gridsearch_best.json"

C_VALUES = [0.1, 1.0, 10.0]
NGRAM_RANGES = [(2, 4), (2, 5), (3, 5)]
MAX_FEATURES_VALUES = [40_000, 80_000, 120_000]
SUBLINEAR_TF_VALUES = [True, False]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid search for standalone TF-IDF + Linear SVM hyperparameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--parquet-path", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--model-output-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--best-json", type=Path, default=DEFAULT_BEST_JSON)
    parser.add_argument("--max-rows", type=int, default=5000, help="Use <=0 for all rows.")
    parser.add_argument("--sample-mode", choices=["random", "head"], default="random")
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-class-count", type=int, default=5)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--save-best-model", action="store_true")
    parser.add_argument("--skip-test-report", action="store_true")
    return parser.parse_args()


def build_param_grid() -> list[dict[str, Any]]:
    grid = []
    for c_value, ngram_range, max_features, sublinear_tf in product(
        C_VALUES,
        NGRAM_RANGES,
        MAX_FEATURES_VALUES,
        SUBLINEAR_TF_VALUES,
    ):
        grid.append({
            "C": c_value,
            "ngram_range": ngram_range,
            "max_features": max_features,
            "sublinear_tf": sublinear_tf,
        })
    return grid


def config_id(config: dict[str, Any]) -> str:
    return (
        f"C={config['C']}_"
        f"ngrams={config['ngram_range'][0]}-{config['ngram_range'][1]}_"
        f"maxfeat={config['max_features']}_"
        f"sublinear={config['sublinear_tf']}"
    )


def make_tfidf(config: dict[str, Any]):
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=config["ngram_range"],
        max_features=config["max_features"],
        sublinear_tf=config["sublinear_tf"],
    )


def evaluate_config(
    config: dict[str, Any],
    values: list[str],
    labels: list[str],
    cv_folds: int,
    random_state: int,
) -> dict[str, Any]:
    splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    macro_f1s: list[float] = []
    weighted_f1s: list[float] = []
    convergence_hits = 0
    started = time.time()

    for train_idx, val_idx in splitter.split(values, labels):
        X_train_raw = [values[index] for index in train_idx]
        X_val_raw = [values[index] for index in val_idx]
        y_train = [labels[index] for index in train_idx]
        y_val = [labels[index] for index in val_idx]

        tfidf = make_tfidf(config)
        X_train = build_feature_matrix(tfidf, X_train_raw, fit=True)
        X_val = build_feature_matrix(tfidf, X_val_raw, fit=False)

        model = LinearSVC(
            C=config["C"],
            max_iter=MAX_ITER,
            class_weight="balanced",
            dual="auto",
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)
            convergence_hits += sum(1 for warning in caught if issubclass(warning.category, ConvergenceWarning))

        y_pred = model.predict(X_val)
        macro_f1s.append(f1_score(y_val, y_pred, average="macro", zero_division=0))
        weighted_f1s.append(f1_score(y_val, y_pred, average="weighted", zero_division=0))

    return {
        "config": dict(config),
        "config_id": config_id(config),
        "macro_f1_mean": sum(macro_f1s) / len(macro_f1s),
        "weighted_f1_mean": sum(weighted_f1s) / len(weighted_f1s),
        "runtime_seconds": time.time() - started,
        "convergence_hits": convergence_hits,
    }


def save_results(results: list[dict[str, Any]], results_csv: Path, best_json: Path) -> dict[str, Any]:
    rows = []
    for result in results:
        row = {
            "config_id": result["config_id"],
            "macro_f1_mean": result["macro_f1_mean"],
            "weighted_f1_mean": result["weighted_f1_mean"],
            "runtime_seconds": result["runtime_seconds"],
            "convergence_hits": result["convergence_hits"],
        }
        row.update(result["config"])
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(
        by=["macro_f1_mean", "weighted_f1_mean", "runtime_seconds"],
        ascending=[False, False, True],
    )
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    best_json.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_csv, index=False)

    best_row = df.iloc[0].to_dict()
    with best_json.open("w", encoding="utf-8") as handle:
        json.dump(best_row, handle, indent=2)
    return best_row


def train_best_model(
    config: dict[str, Any],
    train_values: list[str],
    train_labels: list[str],
    cv_folds: int,
) -> PIIClassifier:
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_labels)
    tfidf = make_tfidf(config)
    X_train = build_feature_matrix(tfidf, train_values, fit=True)

    base_model = LinearSVC(
        C=config["C"],
        max_iter=MAX_ITER,
        class_weight="balanced",
        dual="auto",
    )
    calibrated = CalibratedClassifierCV(base_model, cv=cv_folds)
    calibrated.fit(X_train, y_train)
    return PIIClassifier(calibrated, tfidf, label_encoder, _RULES)


def evaluate_on_holdout(
    classifier: PIIClassifier,
    test_values: list[str],
    test_labels: list[str],
) -> str:
    predictions = classifier.predict(test_values)
    pred_labels = [prediction["label"] for prediction in predictions]
    return classification_report(test_labels, pred_labels, digits=4, zero_division=0)


def main() -> int:
    args = parse_args()
    max_rows = None if args.max_rows is None or args.max_rows <= 0 else args.max_rows

    print("=" * 80)
    print("SVM GRID SEARCH CONFIGURATION")
    print("=" * 80)
    print(f"parquet_path: {args.parquet_path}")
    print(f"results_csv: {args.results_csv}")
    print(f"best_json: {args.best_json}")
    print(f"model_output_path: {args.model_output_path}")
    print(f"max_rows: {max_rows if max_rows is not None else 'all'}")
    print(f"sample_mode: {args.sample_mode}")
    print(f"test_size: {args.test_size}")
    print(f"random_state: {args.random_state}")
    print(f"min_class_count: {args.min_class_count}")
    print(f"cv_folds: {args.cv_folds}")
    print(f"grid_size: {len(build_param_grid())}")

    values, labels = load_training_pairs(
        parquet_path=args.parquet_path,
        max_rows=max_rows,
        sample_mode=args.sample_mode,
        random_state=args.random_state,
    )
    values, labels, removed = filter_rare_classes(values, labels, args.min_class_count)
    if removed:
        print(f"Removed rare classes: {sorted(removed)}")

    if len(set(labels)) < 2:
        print("Error: grid search requires at least two classes after filtering.")
        return 1

    train_values, test_values, train_labels, test_labels = train_test_split(
        values,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels,
    )

    results = []
    full_grid = build_param_grid()
    started = time.time()
    for index, config in enumerate(full_grid, start=1):
        print(f"\n[{index}/{len(full_grid)}] {config_id(config)}")
        result = evaluate_config(
            config=config,
            values=train_values,
            labels=train_labels,
            cv_folds=args.cv_folds,
            random_state=args.random_state,
        )
        results.append(result)
        print(
            f"macro_f1={result['macro_f1_mean']:.4f} | "
            f"weighted_f1={result['weighted_f1_mean']:.4f} | "
            f"runtime={result['runtime_seconds']:.2f}s | "
            f"convergence_hits={result['convergence_hits']}"
        )

    best_row = save_results(results, args.results_csv, args.best_json)

    print("\n" + "=" * 80)
    print("BEST CONFIGURATION")
    print("=" * 80)
    print(best_row["config_id"])
    print(f"macro_f1_mean: {best_row['macro_f1_mean']:.4f}")
    print(f"weighted_f1_mean: {best_row['weighted_f1_mean']:.4f}")
    print(f"runtime_seconds: {best_row['runtime_seconds']:.2f}")
    print(f"total_search_time_seconds: {time.time() - started:.2f}")

    best_config = {
        "C": float(best_row["C"]),
        "ngram_range": (int(best_row["ngram_range"][0]), int(best_row["ngram_range"][1]))
        if isinstance(best_row["ngram_range"], (list, tuple))
        else tuple(int(part.strip()) for part in str(best_row["ngram_range"]).strip("()").split(",")),
        "max_features": int(best_row["max_features"]),
        "sublinear_tf": bool(best_row["sublinear_tf"]),
    }

    if args.save_best_model or not args.skip_test_report:
        classifier = train_best_model(
            config=best_config,
            train_values=train_values,
            train_labels=train_labels,
            cv_folds=args.cv_folds,
        )

        if not args.skip_test_report:
            print("\nHold-out test report")
            print("-" * 80)
            print(evaluate_on_holdout(classifier, test_values, test_labels))

        if args.save_best_model:
            args.model_output_path.parent.mkdir(parents=True, exist_ok=True)
            with args.model_output_path.open("wb") as handle:
                pickle.dump(classifier, handle)
            print(f"Saved best model to: {args.model_output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
