from __future__ import annotations

import pickle
import threading
import time
from collections import Counter
from typing import Any, Dict, Optional, Sequence

import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack, spmatrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC

from pii_classifier import HybridPIIClassifier, PIIClassifier


def show_timer(stop_event: threading.Event, message: str) -> None:
    start_time = time.time()
    while not stop_event.is_set():
        elapsed = int(time.time() - start_time)
        minutes = elapsed // 60
        seconds = elapsed % 60
        print(f"\r{message}: {minutes:02d}:{seconds:02d}", end="", flush=True)
        time.sleep(1)


def _start_timer(timer_message: Optional[str]) -> tuple[Optional[threading.Event], Optional[threading.Thread], float]:
    stop_event: Optional[threading.Event] = None
    timer_thread: Optional[threading.Thread] = None

    if timer_message:
        stop_event = threading.Event()
        timer_thread = threading.Thread(target=show_timer, args=(stop_event, timer_message), daemon=True)
        timer_thread.start()

    return stop_event, timer_thread, time.time()


def _stop_timer(stop_event: Optional[threading.Event], timer_thread: Optional[threading.Thread], started_at: float) -> float:
    elapsed = time.time() - started_at
    if stop_event is not None and timer_thread is not None:
        stop_event.set()
        timer_thread.join()
        print()
    return elapsed


def build_hand_features(texts: Sequence[str]) -> np.ndarray:
    import math
    import re
    from collections import Counter

    rows = []
    for text in texts:
        value = str(text)
        length = max(len(value), 1)
        digit_ratio = sum(char.isdigit() for char in value) / length
        alpha_ratio = sum(char.isalpha() for char in value) / length
        space_ratio = value.count(" ") / length
        upper_ratio = sum(char.isupper() for char in value) / length
        hex_chars = sum(char in "0123456789abcdefABCDEF" for char in value) / length
        special_cnt = sum(not char.isalnum() and not char.isspace() for char in value)

        entropy = 0.0
        if value:
            counts = Counter(value)
            entropy = -sum((count / len(value)) * math.log2(count / len(value)) for count in counts.values())

        rows.append([
            len(value),
            digit_ratio,
            alpha_ratio,
            space_ratio,
            upper_ratio,
            special_cnt,
            hex_chars,
            entropy,
            float("@" in value),
            float(value.startswith("+")),
            float(value.startswith("[") and value.endswith("]")),
            float(bool(re.match(r"^[A-Z]{2}\d{2}", value))),
            float(bool(re.match(r"^[A-Z]{6}[A-Z0-9]{2}", value))),
            float(bool(re.match(r"^\d{9}$", value.replace(" ", "")))),
            float(bool(re.match(r"^\d{4,6}$", value))),
            float(bool(re.match(r"^\d{13,19}$", value.replace(" ", "")))),
            float(bool(re.match(r"^[\w.+-]+@[\w-]+\.[a-z]{2,}$", value, re.I))),
            float("-" in value),
            float("." in value),
            float("/" in value),
            value.count("-"),
            value.count("."),
            value.count(" "),
        ])
    return np.array(rows, dtype=float)


def build_feature_matrix(
    texts: Sequence[str],
    *,
    tfidf: Optional[TfidfVectorizer] = None,
    max_features: int = 80_000,
    ngram_range: tuple[int, int] = (2, 4),
    min_df: int = 1,
    fit: bool = False,
) -> tuple[spmatrix, TfidfVectorizer]:
    if tfidf is None:
        tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
            dtype=np.float32,
        )
        fit = True

    if fit:
        X_tfidf = tfidf.fit_transform(texts)
    else:
        X_tfidf = tfidf.transform(texts)

    X_hand = csr_matrix(build_hand_features(texts), dtype=np.float32)
    return hstack([X_tfidf, X_hand], format="csr"), tfidf


def sparse_matrix_nbytes(matrix: spmatrix) -> int:
    csr = matrix.tocsr()
    return int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)


def estimate_feature_build_bytes(
    texts: Sequence[str],
    sample_rows: int,
    max_features: int,
    ngram_range: tuple[int, int],
    min_df: int,
) -> Dict[str, float]:
    if not texts:
        return {
            "sample_rows": 0.0,
            "sample_total_bytes": 0.0,
            "bytes_per_row": 0.0,
            "estimated_total_bytes": 0.0,
        }

    actual_rows = min(sample_rows, len(texts))
    sample_texts = list(texts[:actual_rows])
    sample_matrix, _ = build_feature_matrix(
        sample_texts,
        tfidf=None,
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        fit=True,
    )
    sample_total_bytes = sparse_matrix_nbytes(sample_matrix)
    bytes_per_row = sample_total_bytes / max(actual_rows, 1)
    estimated_total_bytes = bytes_per_row * len(texts)
    return {
        "sample_rows": float(actual_rows),
        "sample_total_bytes": float(sample_total_bytes),
        "bytes_per_row": float(bytes_per_row),
        "estimated_total_bytes": float(estimated_total_bytes),
    }


def run_svm_grid_search(
    X_train: spmatrix,
    y_train: Sequence[int],
    *,
    c_values: Sequence[float],
    cv: int,
    n_jobs: int,
    random_state: int,
    max_iter: int,
    timer_message: Optional[str] = None,
) -> GridSearchCV:
    stop_event, timer_thread, started_at = _start_timer(timer_message)

    estimator = LinearSVC(
        class_weight="balanced",
        dual="auto",
        max_iter=max_iter,
        random_state=random_state,
    )
    grid = GridSearchCV(
        estimator=estimator,
        param_grid={"C": list(c_values)},
        scoring="f1_macro",
        cv=cv,
        n_jobs=n_jobs,
        verbose=1,
        refit=True,
    )
    grid.fit(X_train, y_train)

    elapsed = _stop_timer(stop_event, timer_thread, started_at)
    print(f"Grid search finished in {elapsed:.2f} seconds")
    return grid


def select_c_by_validation(
    X_train: spmatrix,
    y_train: Sequence[int],
    X_val: spmatrix,
    y_val: Sequence[int],
    *,
    c_values: Sequence[float],
    n_jobs: int,
    random_state: int,
    max_iter: int,
    timer_message: Optional[str] = None,
) -> Dict[str, Any]:
    stop_event, timer_thread, started_at = _start_timer(timer_message)

    def evaluate_c(c_value: float) -> Dict[str, float]:
        model = LinearSVC(
            C=c_value,
            class_weight="balanced",
            dual="auto",
            max_iter=max_iter,
            random_state=random_state,
        )
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        return {
            "C": float(c_value),
            "macro_f1": float(f1_score(y_val, y_val_pred, average="macro")),
        }

    worker_count = max(1, min(int(n_jobs), len(c_values)))
    if worker_count == 1:
        results = [evaluate_c(c_value) for c_value in c_values]
    else:
        try:
            results = Parallel(
                n_jobs=worker_count,
                backend="loky",
                batch_size=1,
                pre_dispatch=worker_count,
            )(
                delayed(evaluate_c)(c_value) for c_value in c_values
            )
        except Exception as exc:
            print(f"\nParallel validation sweep fallback to sequential mode: {exc}")
            worker_count = 1
            results = [evaluate_c(c_value) for c_value in c_values]

    best_result = max(results, key=lambda item: item["macro_f1"])
    best_c = float(best_result["C"])
    best_score = float(best_result["macro_f1"])

    elapsed = _stop_timer(stop_event, timer_thread, started_at)
    print(f"Validation sweep finished in {elapsed:.2f} seconds")

    return {
        "best_c": best_c,
        "best_score": best_score,
        "results": results,
        "workers_used": worker_count,
    }


def train_linear_svm(
    X_train: spmatrix,
    y_train: Sequence[int],
    *,
    c_value: float,
    random_state: int,
    max_iter: int,
    timer_message: Optional[str] = None,
) -> LinearSVC:
    stop_event, timer_thread, started_at = _start_timer(timer_message)

    model = LinearSVC(
        C=c_value,
        class_weight="balanced",
        dual="auto",
        max_iter=max_iter,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    elapsed = _stop_timer(stop_event, timer_thread, started_at)
    print(f"Final training finished in {elapsed:.2f} seconds")
    return model


def train_calibrated_linear_svm(
    X_train: spmatrix,
    y_train: Sequence[int],
    *,
    c_value: float,
    calibration_cv: int,
    random_state: int,
    max_iter: int,
    timer_message: Optional[str] = None,
) -> CalibratedClassifierCV:
    stop_event, timer_thread, started_at = _start_timer(timer_message)

    base_model = LinearSVC(
        C=c_value,
        class_weight="balanced",
        dual="auto",
        max_iter=max_iter,
        random_state=random_state,
    )
    label_counts = Counter(y_train)
    min_class_size = min(label_counts.values()) if label_counts else 0
    effective_cv = min(calibration_cv, min_class_size)

    if effective_cv < 2:
        base_model.fit(X_train, y_train)
        elapsed = _stop_timer(stop_event, timer_thread, started_at)
        print(f"Calibration skipped because the smallest class has only {min_class_size} sample(s).")
        print(f"Fallback linear SVM training finished in {elapsed:.2f} seconds")
        return base_model

    model = CalibratedClassifierCV(base_model, cv=effective_cv, method="sigmoid")
    model.fit(X_train, y_train)

    elapsed = _stop_timer(stop_event, timer_thread, started_at)
    print(f"Calibrated training finished in {elapsed:.2f} seconds")
    return model


def evaluate_classifier(
    model: Any,
    X_test: spmatrix,
    y_test: Sequence[int],
    target_names: Sequence[str],
) -> Dict[str, Any]:
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=list(target_names),
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, y_pred, labels=list(range(len(target_names))))
    return {
        "report": report,
        "y_pred": y_pred,
        "confusion_matrix": matrix.tolist(),
    }


def format_bytes(num_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    unit_index = 0
    while value >= 1024.0 and unit_index < len(units) - 1:
        value /= 1024.0
        unit_index += 1
    return f"{value:.2f} {units[unit_index]}"


def make_classifier(model: Any, tfidf: TfidfVectorizer, label_encoder: Any) -> PIIClassifier:
    return PIIClassifier(model, tfidf, label_encoder, [])


def save_model(classifier: PIIClassifier, output_path: str, metadata: Dict[str, Any]) -> None:
    setattr(classifier, "pii_metadata_", metadata)
    with open(output_path, "wb") as file:
        pickle.dump(classifier, file)
    print(f"Model saved to: {output_path}")


def make_hybrid_classifier(
    binary_model: Any,
    target_model: Any,
    tfidf: TfidfVectorizer,
    binary_label_encoder: Any,
    target_label_encoder: Any,
) -> HybridPIIClassifier:
    return HybridPIIClassifier(binary_model, target_model, tfidf, binary_label_encoder, target_label_encoder)
