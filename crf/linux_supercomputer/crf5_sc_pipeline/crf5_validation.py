from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

from joblib import Parallel, delayed

from .crf5_dataset import SequenceSample
from .crf5_training import run_single_fold


def build_sample_label_sets(dev_samples: Sequence[SequenceSample]) -> List[set[str]]:
    label_sets: List[set[str]] = []
    for sample in dev_samples:
        label_sets.append({entity.label for entity in sample.entities})
    return label_sets


def compute_label_counts(label_sets: Sequence[set[str]]) -> Counter:
    counts: Counter = Counter()
    for labels in label_sets:
        counts.update(labels)
    return counts


def print_label_coverage_warnings(label_counts: Counter, n_splits: int) -> None:
    rare_labels = sorted(label for label, count in label_counts.items() if count < n_splits)
    if rare_labels:
        print("\nWarning: these labels are too rare to appear in every validation fold:")
        print("  " + ", ".join(rare_labels))


def sample_priority(index: int, label_sets: Sequence[set[str]], label_counts: Counter) -> Tuple[float, int, int]:
    labels = label_sets[index]
    rarity_score = sum(1.0 / label_counts[label] for label in labels) if labels else 0.0
    return (-rarity_score, -len(labels), index)


def choose_fold_for_sample(
    labels: set[str],
    fold_label_counts: Sequence[Counter],
    fold_sizes: Sequence[int],
    target_fold_size: float,
) -> int:
    best_fold = 0
    best_score: Tuple[float, float, int] | None = None

    for fold_idx in range(len(fold_label_counts)):
        if labels:
            label_balance = sum(fold_label_counts[fold_idx][label] for label in labels) / len(labels)
        else:
            label_balance = 0.0

        size_balance = fold_sizes[fold_idx] / target_fold_size if target_fold_size else fold_sizes[fold_idx]
        score = (label_balance, size_balance, fold_sizes[fold_idx])

        if best_score is None or score < best_score:
            best_score = score
            best_fold = fold_idx

    return best_fold


def build_multilabel_stratified_folds(
    label_sets: Sequence[set[str]],
    n_splits: int,
) -> List[Tuple[List[int], List[int]]]:
    n_items = len(label_sets)
    indices = list(range(n_items))
    label_counts = compute_label_counts(label_sets)
    sorted_indices = sorted(indices, key=lambda index: sample_priority(index, label_sets, label_counts))

    fold_assignments: List[List[int]] = [[] for _ in range(n_splits)]
    fold_label_counts: List[Counter] = [Counter() for _ in range(n_splits)]
    fold_sizes = [0 for _ in range(n_splits)]
    target_fold_size = n_items / n_splits

    for index in sorted_indices:
        labels = label_sets[index]
        fold_idx = choose_fold_for_sample(labels, fold_label_counts, fold_sizes, target_fold_size)
        fold_assignments[fold_idx].append(index)
        fold_sizes[fold_idx] += 1
        fold_label_counts[fold_idx].update(labels)

    folds: List[Tuple[List[int], List[int]]] = []
    all_indices = set(indices)
    for val_indices in fold_assignments:
        val_indices = sorted(val_indices)
        train_indices = sorted(all_indices - set(val_indices))
        folds.append((train_indices, val_indices))

    return folds


def build_single_validation_split(
    label_sets: Sequence[set[str]],
    validation_size: float,
) -> Tuple[List[int], List[int]]:
    if not 0.0 < validation_size < 1.0:
        raise ValueError("validation_size must be between 0 and 1 for a single validation split.")

    n_items = len(label_sets)
    if n_items < 2:
        raise ValueError("Need at least two sequences for a validation split.")

    target_val_size = min(max(int(round(n_items * validation_size)), 1), n_items - 1)
    indices = list(range(n_items))
    label_counts = compute_label_counts(label_sets)
    sorted_indices = sorted(indices, key=lambda index: sample_priority(index, label_sets, label_counts))

    val_indices: List[int] = []
    train_indices: List[int] = []
    val_label_counts: Counter = Counter()

    for index in sorted_indices:
        labels = label_sets[index]
        remaining_items = n_items - (len(val_indices) + len(train_indices))
        remaining_val_slots = target_val_size - len(val_indices)

        if remaining_val_slots <= 0:
            train_indices.append(index)
            continue

        if remaining_items == remaining_val_slots:
            val_indices.append(index)
            val_label_counts.update(labels)
            continue

        if not labels:
            train_indices.append(index)
            continue

        label_balance = sum(val_label_counts[label] / label_counts[label] for label in labels) / len(labels)
        current_fill_ratio = len(val_indices) / target_val_size

        if label_balance <= current_fill_ratio:
            val_indices.append(index)
            val_label_counts.update(labels)
        else:
            train_indices.append(index)

    val_set = set(val_indices)
    train_indices = sorted(index for index in indices if index not in val_set)
    val_indices = sorted(val_indices)

    if not train_indices or not val_indices:
        raise ValueError("Single validation split must produce both train and validation items.")

    return train_indices, val_indices


def print_fold_label_coverage(folds: Sequence[Tuple[Sequence[int], Sequence[int]]], label_sets: Sequence[set[str]]) -> None:
    all_labels = sorted({label for labels in label_sets for label in labels})
    print("\nFold label coverage:")
    for fold_no, (_, val_indices) in enumerate(folds, start=1):
        fold_labels = set()
        for index in val_indices:
            fold_labels.update(label_sets[index])
        missing = [label for label in all_labels if label not in fold_labels]
        print(
            f"  Fold {fold_no}: {len(fold_labels)}/{len(all_labels)} labels covered, "
            f"{len(missing)} missing"
        )


def run_multilabel_cross_validation(
    X_dev: Sequence[Sequence[Dict[str, Any]]],
    y_dev: Sequence[Sequence[str]],
    dev_samples: Sequence[SequenceSample],
    n_splits: int,
    crf_config: Dict[str, Any],
    n_jobs: int,
    single_validation_size: float = 0.1,
) -> List[Dict[str, Any]]:
    if len(X_dev) < 2:
        raise ValueError("Need at least two sequences for cross-validation.")

    if n_splits <= 1:
        label_sets = build_sample_label_sets(dev_samples)
        train_idx, val_idx = build_single_validation_split(label_sets, single_validation_size)
        print(
            f"\nSingle validation split mode: using {len(train_idx)} training sequences and "
            f"{len(val_idx)} validation sequences ({len(val_idx) / len(X_dev):.2%} of dev set)."
        )
        print_fold_label_coverage([(train_idx, val_idx)], label_sets)
        return [
            run_single_fold(
                fold_no=1,
                total_folds=1,
                train_idx=train_idx,
                val_idx=val_idx,
                X=X_dev,
                y=y_dev,
                samples=dev_samples,
                crf_config=crf_config,
                use_timer=True,
            )
        ]

    actual_splits = min(n_splits, len(X_dev))
    if actual_splits < n_splits:
        print(f"Reducing n_splits from {n_splits} to {actual_splits} because the dataset is small.")

    label_sets = build_sample_label_sets(dev_samples)
    label_counts = compute_label_counts(label_sets)
    print_label_coverage_warnings(label_counts, actual_splits)

    folds = build_multilabel_stratified_folds(label_sets, actual_splits)
    print_fold_label_coverage(folds, label_sets)

    if n_jobs == 1:
        return [
            run_single_fold(
                fold_no=fold_no,
                total_folds=actual_splits,
                train_idx=train_idx,
                val_idx=val_idx,
                X=X_dev,
                y=y_dev,
                samples=dev_samples,
                crf_config=crf_config,
                use_timer=True,
            )
            for fold_no, (train_idx, val_idx) in enumerate(folds, start=1)
        ]

    return Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(run_single_fold)(
            fold_no,
            actual_splits,
            train_idx,
            val_idx,
            X_dev,
            y_dev,
            dev_samples,
            crf_config,
            False,
        )
        for fold_no, (train_idx, val_idx) in enumerate(folds, start=1)
    )
