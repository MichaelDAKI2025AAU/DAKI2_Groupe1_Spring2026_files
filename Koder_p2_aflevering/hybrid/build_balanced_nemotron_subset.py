from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

TARGET_LABELS = {
    "account_number",
    "api_key",
    "bank_routing_number",
    "coordinate",
    "credit_debit_card",
    "customer_id",
    "cvv",
    "email",
    "employee_id",
    "ipv4",
    "ipv6",
    "password",
    "phone_number",
    "pin",
    "ssn",
    "street_address",
    "swift_bic",
    "tax_id",
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = REPO_ROOT / "data" / "Nemotron.parquet"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "Nemotron_balanced_18labels_min250.parquet"
DEFAULT_SUMMARY_PATH = REPO_ROOT / "data" / "Nemotron_balanced_18labels_min250_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a compact Nemotron subset with at least N rows per target label."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Path to the source parquet file. Default: {DEFAULT_INPUT_PATH}",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to the balanced parquet file. Default: {DEFAULT_OUTPUT_PATH}",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help=f"Path to the summary JSON file. Default: {DEFAULT_SUMMARY_PATH}",
    )
    parser.add_argument(
        "--min-rows-per-label",
        type=int,
        default=250,
        help="Minimum number of rows containing each target label.",
    )
    return parser.parse_args()


def parse_spans(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        parsed = ast.literal_eval(stripped)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


def extract_target_labels(spans: list[dict[str, Any]]) -> frozenset[str]:
    labels = {
        str(item.get("label", "")).strip().lower()
        for item in spans
        if isinstance(item, dict)
    }
    return frozenset(label for label in labels if label in TARGET_LABELS)


def score_candidate(
    labels: frozenset[str],
    deficits: dict[str, int],
    availability: dict[str, int],
) -> tuple[int, float, int]:
    covered = [label for label in labels if deficits[label] > 0]
    if not covered:
        return (0, 0.0, 0)
    rarity_score = sum(1.0 / availability[label] for label in covered)
    return (len(covered), rarity_score, -len(labels))


def trim_selection(
    rows: pd.DataFrame,
    selected_indices: list[int],
    min_rows_per_label: int,
) -> list[int]:
    counts = Counter()
    for idx in selected_indices:
        counts.update(rows.at[idx, "target_labels"])

    keep = set(selected_indices)
    for idx in reversed(selected_indices):
        labels = rows.at[idx, "target_labels"]
        if all(counts[label] - 1 >= min_rows_per_label for label in labels):
            keep.remove(idx)
            for label in labels:
                counts[label] -= 1

    return [idx for idx in selected_indices if idx in keep]


def main() -> int:
    args = parse_args()

    if not args.input_path.exists():
        raise FileNotFoundError(f"Input parquet not found: {args.input_path}")

    df = pd.read_parquet(args.input_path)
    df["parsed_spans"] = df["spans"].map(parse_spans)
    df["target_labels"] = df["parsed_spans"].map(extract_target_labels)
    rows = df[df["target_labels"].map(bool)].copy()

    availability = Counter()
    for labels in rows["target_labels"]:
        availability.update(labels)

    missing = sorted(label for label in TARGET_LABELS if availability[label] < args.min_rows_per_label)
    if missing:
        raise ValueError(
            "Cannot satisfy requested minimum for these labels: "
            + ", ".join(f"{label}={availability[label]}" for label in missing)
        )

    deficits = {label: args.min_rows_per_label for label in TARGET_LABELS}
    selected_indices: list[int] = []
    selected_set: set[int] = set()

    labels_by_rarity = sorted(TARGET_LABELS, key=lambda label: (availability[label], label))

    for label in labels_by_rarity:
        while deficits[label] > 0:
            best_index: int | None = None
            best_score: tuple[int, float, int] | None = None

            for idx in rows.index:
                if idx in selected_set:
                    continue
                labels = rows.at[idx, "target_labels"]
                if label not in labels:
                    continue
                candidate_score = score_candidate(labels, deficits, availability)
                if best_score is None or candidate_score > best_score:
                    best_score = candidate_score
                    best_index = idx

            if best_index is None:
                raise RuntimeError(f"Failed to find more rows for label: {label}")

            selected_indices.append(best_index)
            selected_set.add(best_index)
            for covered_label in rows.at[best_index, "target_labels"]:
                if deficits[covered_label] > 0:
                    deficits[covered_label] -= 1

    selected_indices = trim_selection(rows, selected_indices, args.min_rows_per_label)
    subset = rows.loc[selected_indices].copy()

    summary = {
        "input_path": str(args.input_path),
        "output_path": str(args.output_path),
        "summary_path": str(args.summary_path),
        "row_count": int(len(subset)),
        "min_rows_per_label": int(args.min_rows_per_label),
        "label_row_counts": {
            label: int(sum(label in labels for labels in subset["target_labels"]))
            for label in sorted(TARGET_LABELS)
        },
    }

    subset = subset.drop(columns=["parsed_spans", "target_labels"])
    subset.to_parquet(args.output_path, index=False)
    args.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved balanced parquet: {args.output_path}")
    print(f"Saved summary JSON: {args.summary_path}")
    print(f"Rows selected: {summary['row_count']}")
    for label, count in summary["label_row_counts"].items():
        print(f"- {label}: {count} rows")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
