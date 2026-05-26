from __future__ import annotations

import argparse
from collections.abc import Iterable

from datasets import DatasetDict, load_dataset

DATASET_ID = "nvidia/Nemotron-PII"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List unique labels from the spans column in the Nemotron-PII dataset."
    )
    parser.add_argument(
        "--column",
        default="spans",
        help="Column that contains entity annotations.",
    )
    return parser.parse_args()


def extract_label(span: object) -> str | None:
    if not isinstance(span, dict):
        return None
    label = span.get("label")
    return label if isinstance(label, str) and label else None


def iter_labels(spans: object) -> Iterable[str]:
    if spans is None:
        return
    if not isinstance(spans, Iterable) or isinstance(spans, (str, bytes, dict)):
        return
    for span in spans:
        label = extract_label(span)
        if label is not None:
            yield label


def collect_labels(dataset: DatasetDict, column: str) -> set[str]:
    unique_labels: set[str] = set()

    for split_name, split_dataset in dataset.items():
        if column not in split_dataset.column_names:
            available = ", ".join(split_dataset.column_names)
            raise KeyError(
                f"Kolonnen '{column}' findes ikke i split '{split_name}'. "
                f"Tilgaengelige kolonner: {available}"
            )

        for spans in split_dataset[column]:
            unique_labels.update(iter_labels(spans))

    return unique_labels


def main() -> None:
    args = parse_args()
    dataset = load_dataset(DATASET_ID)
    labels = sorted(collect_labels(dataset, args.column))

    print(f"Datasaet: {DATASET_ID}")
    print(f"Kolonne: {args.column}")
    print()
    print("Unikke labels:")
    for label in labels:
        print(f"- {label}")


if __name__ == "__main__":
    main()
