from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from pii_classifier import PIIClassifier, _RULES, build_hand_features, clean_text


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET_PATH = REPO_ROOT / "data" / "0000.parquet"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "svm_pii_model.pkl"

TEXT_COL = "source_text"
ANNOTATION_COL = "privacy"
RANDOM_STATE = 42
TEST_SIZE = 0.1
MAX_ITER = 10000
FIXED_C = 1.0
FIXED_NGRAM_RANGE = (2, 4)
FIXED_MAX_FEATURES = 80_000
FIXED_SUBLINEAR_TF = True

TARGET_LABELS = {
    "ACCOUNT_NUMBER",
    "API_KEY",
    "BANK_ACCOUNT_NUMBER",
    "CREDIT_CARD_CVV",
    "CREDIT_CARD_NUMBER",
    "CUSTOMER_ID",
    "DRIVER_LICENSE_NUMBER",
    "EMPLOYEE_ID",
    "IBAN",
    "ID_CARD_NUMBER",
    "IPV4",
    "IPV6",
    "PASSPORT_NUMBER",
    "PASSWORD",
    "PIN_NUMBER",
    "ROUTING_NUMBER",
    "SSN",
    "SWIFT_CODE",
    "TAX_NUMBER",
    "EMAIL",
    "PHONE_NUMBER",
    "STREET_ADDRESS",
    "COORDINATES",
}

LABEL_MAP = {
    "STREET": "STREET_ADDRESS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a standalone TF-IDF + Linear SVM PII classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--parquet-path", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--model-output-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--max-rows", type=int, default=None, help="Use <=0 for all rows.")
    parser.add_argument("--sample-mode", choices=["random", "head"], default="random")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--min-class-count", type=int, default=5)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--skip-save", action="store_true")
    parser.add_argument("--skip-demo", action="store_true")
    return parser.parse_args()


def normalize_annotation_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []

    items = value.tolist() if hasattr(value, "tolist") else value
    if isinstance(items, tuple):
        items = list(items)
    if isinstance(items, list):
        return items
    return []


def iter_labeled_values(annotation_value: Any) -> Iterable[tuple[str, str]]:
    for item in normalize_annotation_items(annotation_value):
        if not isinstance(item, dict):
            continue

        label_raw = item.get("label")
        value_raw = item.get("value")
        if not label_raw or value_raw is None:
            continue

        label = LABEL_MAP.get(str(label_raw).strip(), str(label_raw).strip())
        if label not in TARGET_LABELS:
            continue

        value = clean_text(value_raw)
        if value:
            yield label, value


def select_dataframe_rows(
    dataframe: pd.DataFrame,
    max_rows: int | None,
    sample_mode: str,
    random_state: int,
) -> pd.DataFrame:
    if max_rows is None or max_rows <= 0 or max_rows >= len(dataframe):
        if sample_mode == "random":
            return dataframe.sample(frac=1.0, random_state=random_state)
        return dataframe.copy()

    if sample_mode == "random":
        return dataframe.sample(n=max_rows, random_state=random_state)
    return dataframe.head(max_rows).copy()


def load_training_pairs(parquet_path: Path, max_rows: int | None, sample_mode: str, random_state: int) -> tuple[list[str], list[str]]:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pd.read_parquet(parquet_path, columns=[TEXT_COL, ANNOTATION_COL])
    df = df.dropna(subset=[TEXT_COL]).copy()
    df = df[df[TEXT_COL].astype(str).str.strip() != ""].copy()
    df = select_dataframe_rows(df, max_rows=max_rows, sample_mode=sample_mode, random_state=random_state)

    values: list[str] = []
    labels: list[str] = []

    for annotation_value in df[ANNOTATION_COL]:
        for label, value in iter_labeled_values(annotation_value):
            labels.append(label)
            values.append(value)

    return values, labels


def filter_rare_classes(values: list[str], labels: list[str], min_class_count: int) -> tuple[list[str], list[str], set[str]]:
    counts = Counter(labels)
    kept = {label for label, count in counts.items() if count >= min_class_count}
    if len(kept) == len(counts):
        return values, labels, set()

    filtered_pairs = [(value, label) for value, label in zip(values, labels) if label in kept]
    if not filtered_pairs:
        raise ValueError("All classes were filtered away by min_class_count.")

    filtered_values, filtered_labels = zip(*filtered_pairs)
    removed = set(counts) - kept
    return list(filtered_values), list(filtered_labels), removed


def build_feature_matrix(tfidf: TfidfVectorizer, texts: list[str], fit: bool):
    X_tfidf = tfidf.fit_transform(texts) if fit else tfidf.transform(texts)
    X_hand = csr_matrix(build_hand_features(texts))
    return hstack([X_tfidf, X_hand])


def choose_cv_folds(encoded_labels: list[int]) -> int:
    counts = Counter(encoded_labels)
    min_count = min(counts.values())
    return max(2, min(3, min_count))


def train_model(
    values: list[str],
    labels: list[str],
    test_size: float,
    random_state: int,
) -> tuple[PIIClassifier, dict[str, Any]]:
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        values,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=FIXED_NGRAM_RANGE,
        max_features=FIXED_MAX_FEATURES,
        sublinear_tf=FIXED_SUBLINEAR_TF,
    )
    X_train = build_feature_matrix(tfidf, X_train_raw, fit=True)
    X_test = build_feature_matrix(tfidf, X_test_raw, fit=False)

    cv_folds = choose_cv_folds(list(y_train))
    convergence_hits = 0
    base_model = LinearSVC(
        C=FIXED_C,
        max_iter=MAX_ITER,
        class_weight="balanced",
        dual="auto",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        base_model.fit(X_train, y_train)
        convergence_hits += sum(1 for warning in caught if issubclass(warning.category, ConvergenceWarning))

    calibrated = CalibratedClassifierCV(base_model, cv=cv_folds)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        calibrated.fit(X_train, y_train)
        convergence_hits += sum(1 for warning in caught if issubclass(warning.category, ConvergenceWarning))

    classifier = PIIClassifier(calibrated, tfidf, label_encoder, _RULES)
    metrics = {
        "fixed_c": float(FIXED_C),
        "cv_folds": cv_folds,
        "classification_report": classification_report(
            y_test,
            calibrated.predict(X_test),
            target_names=label_encoder.classes_,
            digits=4,
            zero_division=0,
        ),
        "train_size": len(X_train_raw),
        "test_size": len(X_test_raw),
        "class_names": list(label_encoder.classes_),
        "convergence_hits": convergence_hits,
    }
    return classifier, metrics


def print_label_distribution(labels: list[str]) -> None:
    counts = Counter(labels)
    print("\nLabel distribution")
    print("-" * 60)
    for label, count in sorted(counts.items()):
        print(f"{label:<24} {count:>8}")


def save_model(classifier: PIIClassifier, output_path: Path, metadata: dict[str, Any]) -> None:
    classifier.metadata = metadata
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(classifier, handle)


def run_demo(classifier: PIIClassifier, examples: int) -> None:
    demo_values = [
        "user@example.com",
        "+45 12 34 56 78",
        "4532015112830366",
        "myS3cur3P@ssw0rd!",
        "[40.7128, -74.0060]",
        "GB29NWBK60161331926819",
        "DEUTDEDB",
        "192.168.0.1",
        "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
        "123-45-6789",
        "123 Main Street",
        "123456789",
        "1234",
        "sk-abc123DEF456ghi789jkl0",
        "A1234567",
        "9706611478335",
        "466-22-6318",
        "343345698",
    ][:examples]

    print("\nDemo predictions")
    print("-" * 60)
    for value, prediction in zip(demo_values, classifier.predict(demo_values)):
        print(f"{value:<30} -> {prediction['label']:<22} {prediction['confidence']:.4f} ({prediction['source']})")


def main() -> int:
    args = parse_args()

    max_rows = None if args.max_rows is None or args.max_rows <= 0 else args.max_rows

    print("=" * 80)
    print("SVM CONFIGURATION")
    print("=" * 80)
    print(f"parquet_path: {args.parquet_path}")
    print(f"model_output_path: {args.model_output_path}")
    print(f"max_rows: {max_rows if max_rows is not None else 'all'}")
    print(f"sample_mode: {args.sample_mode}")
    print(f"test_size: {args.test_size}")
    print(f"random_state: {args.random_state}")
    print(f"min_class_count: {args.min_class_count}")
    print(f"fixed_c: {FIXED_C}")
    print(f"fixed_ngram_range: {FIXED_NGRAM_RANGE}")
    print(f"fixed_max_features: {FIXED_MAX_FEATURES}")
    print(f"fixed_sublinear_tf: {FIXED_SUBLINEAR_TF}")

    values, labels = load_training_pairs(
        parquet_path=args.parquet_path,
        max_rows=max_rows,
        sample_mode=args.sample_mode,
        random_state=args.random_state,
    )

    if not values:
        print("Error: no labeled values could be extracted from parquet.")
        return 1

    print(f"\nExtracted labeled values: {len(values):,}")
    print_label_distribution(labels)

    values, labels, removed_labels = filter_rare_classes(values, labels, args.min_class_count)
    if removed_labels:
        print(f"\nRemoved rare classes (< {args.min_class_count} samples): {sorted(removed_labels)}")
        print(f"Remaining labeled values: {len(values):,}")

    classifier, metrics = train_model(
        values=values,
        labels=labels,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print("\nClassification report")
    print("-" * 60)
    print(metrics["classification_report"])
    print(f"Fixed C: {metrics['fixed_c']}")
    print(f"Calibration CV folds: {metrics['cv_folds']}")
    print(f"Train size: {metrics['train_size']:,}")
    print(f"Test size: {metrics['test_size']:,}")
    if metrics["convergence_hits"]:
        print(f"Convergence warnings: {metrics['convergence_hits']} (LinearSVC hit the iteration cap during training)")

    metadata = {
        "parquet_path": str(args.parquet_path),
        "model_type": "tfidf_linear_svm_value_classifier",
        "random_state": args.random_state,
        "test_size": args.test_size,
        "min_class_count": args.min_class_count,
        "class_names": metrics["class_names"],
        "fixed_c": metrics["fixed_c"],
        "ngram_range": FIXED_NGRAM_RANGE,
        "max_features": FIXED_MAX_FEATURES,
        "sublinear_tf": FIXED_SUBLINEAR_TF,
        "feature_version": "svm_tfidf_value_v2_fixed_config",
    }

    if not args.skip_save:
        save_model(classifier, args.model_output_path, metadata)
        print(f"\nModel saved to: {args.model_output_path}")

    if not args.skip_demo:
        run_demo(classifier, args.examples)

    return 0


if __name__ == "__main__":
    sys.exit(main())
