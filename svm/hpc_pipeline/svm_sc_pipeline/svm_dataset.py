from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from pii_classifier import clean_text

from .svm_config import ANNOTATION_COL, LABEL_MAP, TARGET_LABELS, TEXT_COL

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


def _normalize_pair(label: Any, value: Any) -> tuple[str, str] | None:
    if value is None:
        return None

    normalized_label = LABEL_MAP.get(str(label), str(label))
    normalized_value = clean_text(str(value))
    if not normalized_value:
        return None
    return normalized_label, normalized_value


def extract_pairs(privacy_value: Any, include_non_target: bool = False) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []

    if isinstance(privacy_value, np.ndarray):
        privacy_value = privacy_value.tolist()

    if isinstance(privacy_value, tuple):
        privacy_value = list(privacy_value)

    if isinstance(privacy_value, list):
        for item in privacy_value:
            if not isinstance(item, dict):
                continue
            normalized = _normalize_pair(item.get("label", ""), item.get("value"))
            if normalized is None:
                continue
            label, value = normalized
            if include_non_target or label in TARGET_LABELS:
                pairs.append((label, value))

    return pairs


def load_filtered_dataframe(dataset_path: str | Path) -> pd.DataFrame:
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        print(f"Error: file not found: {dataset_path}")
        sys.exit(1)

    print(f"Loading data from: {dataset_path}")
    if dataset_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(dataset_path, columns=[TEXT_COL, ANNOTATION_COL])
    else:
        df = pd.read_csv(dataset_path, usecols=[TEXT_COL, ANNOTATION_COL])

    missing_columns = {TEXT_COL, ANNOTATION_COL} - set(df.columns)
    if missing_columns:
        print(f"Error: missing columns: {sorted(missing_columns)}")
        print(f"Available columns: {list(df.columns)}")
        sys.exit(1)

    df = df[[TEXT_COL, ANNOTATION_COL]].dropna(subset=[TEXT_COL]).copy()
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df = df[df[TEXT_COL].str.strip() != ""].copy()

    if len(df) < 10:
        print("Error: too few rows after filtering.")
        sys.exit(1)

    return df


def select_dataframe_rows(
    dataframe: pd.DataFrame,
    max_rows: Optional[int],
    sample_mode: str,
    sample_random_state: int,
) -> pd.DataFrame:
    if max_rows is None or max_rows >= len(dataframe):
        return dataframe.copy()

    if sample_mode == "random":
        return dataframe.sample(n=max_rows, random_state=sample_random_state)
    return dataframe.head(max_rows).copy()


def build_binary_examples(
    dataframe: pd.DataFrame,
    description: str,
) -> tuple[list[str], list[str], Counter]:
    iterator: Iterable[tuple[Any, Any]] = dataframe.itertuples(index=False, name=None)
    if tqdm is not None:
        iterator = tqdm(iterator, total=len(dataframe), desc=description, file=sys.stdout)

    texts: list[str] = []
    labels: list[str] = []
    stats: Counter = Counter()

    for raw_text, raw_annotations in iterator:
        del raw_text
        pairs = extract_pairs(raw_annotations, include_non_target=True)
        if not pairs:
            stats["rows_without_usable_annotations"] += 1
            continue

        stats["rows_with_annotations"] += 1
        for label, value in pairs:
            texts.append(value)
            labels.append("PII" if label in TARGET_LABELS else "NON_PII")
            stats["pairs_total"] += 1
            stats[f"class::{labels[-1]}"] += 1

    return texts, labels, stats


def build_hybrid_examples(
    dataframe: pd.DataFrame,
    description: str,
) -> tuple[list[str], list[str], list[str], Counter]:
    iterator: Iterable[tuple[Any, Any]] = dataframe.itertuples(index=False, name=None)
    if tqdm is not None:
        iterator = tqdm(iterator, total=len(dataframe), desc=description, file=sys.stdout)

    texts: list[str] = []
    hybrid_labels: list[str] = []
    binary_labels: list[str] = []
    stats: Counter = Counter()

    for raw_text, raw_annotations in iterator:
        del raw_text
        pairs = extract_pairs(raw_annotations, include_non_target=True)
        if not pairs:
            stats["rows_without_usable_annotations"] += 1
            continue

        stats["rows_with_annotations"] += 1
        for label, value in pairs:
            is_target = label in TARGET_LABELS
            hybrid_label = label if is_target else "NON_PII"
            binary_label = "PII" if is_target else "NON_PII"

            texts.append(value)
            hybrid_labels.append(hybrid_label)
            binary_labels.append(binary_label)

            stats["pairs_total"] += 1
            stats[f"binary::{binary_label}"] += 1
            stats[f"hybrid::{hybrid_label}"] += 1
            if is_target:
                stats[f"target::{label}"] += 1

    return texts, hybrid_labels, binary_labels, stats


def format_counter(counter: Counter, keys: Sequence[str]) -> str:
    parts: list[str] = []
    for key in keys:
        parts.append(f"{key}={counter.get(key, 0)}")
    return ", ".join(parts)
