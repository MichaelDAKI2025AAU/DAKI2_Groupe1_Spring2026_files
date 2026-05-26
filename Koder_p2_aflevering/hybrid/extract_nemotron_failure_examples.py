from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from evaluate_nemotron_overlap import (
    DEFAULT_DATASET_PATH,
    NEMOTRON_TO_MODEL_LABEL,
    TARGET_MODEL_LABELS,
    model_predictions,
    normalize_entity_value,
    parse_spans,
    relevant_ground_truth,
)
from predict_all_models import (
    DEFAULT_CRF_MODEL_PATH,
    DEFAULT_SVM_MODEL_PATH,
    load_pickle_model,
    load_svm_model,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "nemotron_overlap_eval"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract failure examples where none of regex, CRF or SVM predicts the correct label."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to the local Nemotron parquet file. Default: {DEFAULT_DATASET_PATH}",
    )
    parser.add_argument(
        "--examples-per-label",
        type=int,
        default=2,
        help="Number of examples to keep for each target label.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for JSON/Markdown outputs. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N candidate rows per label.",
    )
    parser.add_argument(
        "--max-candidate-rows-per-label",
        type=int,
        default=2000,
        help="Maximum number of candidate rows to scan for each label before giving up.",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Optional subset of target labels to process, e.g. IPV4 CREDIT_CARD_CVV.",
    )
    return parser.parse_args()


def predicted_labels_for_value(spans: list[dict[str, Any]], normalized_value: str) -> list[str]:
    labels = {
        str(span.get("label", "")).strip()
        for span in spans
        if normalize_entity_value(span.get("value", "")) == normalized_value
    }
    return sorted(label for label in labels if label in TARGET_MODEL_LABELS)


def row_target_labels(spans: list[dict[str, Any]]) -> frozenset[str]:
    labels = {
        NEMOTRON_TO_MODEL_LABEL.get(str(span.get("label", "")).strip().lower())
        for span in spans
        if isinstance(span, dict)
    }
    return frozenset(label for label in labels if label is not None)


def status_for_labels(predicted_labels: list[str], target_label: str) -> str:
    if target_label in predicted_labels:
        return "correct"
    if predicted_labels:
        return "wrong_label"
    return "missed"


def example_to_markdown(label: str, index: int, example: dict[str, Any]) -> str:
    lines = [
        f"### {label} example {index}",
        f"- `uid`: {example['uid']}",
        f"- `domain`: {example['domain']}",
        f"- `document_type`: {example['document_type']}",
        f"- `entity_text`: `{example['entity_text']}`",
        f"- `target_label`: `{example['target_label']}`",
        f"- `failure_kind`: `{example['failure_kind']}`",
        f"- `regex`: `{example['regex_status']}` -> {example['regex_labels']}",
        f"- `crf`: `{example['crf_status']}` -> {example['crf_labels']}",
        f"- `svm`: `{example['svm_status']}` -> {example['svm_labels']}",
        "",
        example["text"],
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if not args.dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {args.dataset_path}")

    print(f"Loading dataset: {args.dataset_path}")
    df = pd.read_parquet(
        args.dataset_path,
        columns=["uid", "domain", "document_type", "text", "spans"],
    )
    df["parsed_spans"] = df["spans"].map(parse_spans)
    df = df[df["parsed_spans"].map(relevant_ground_truth)].copy()
    df["target_labels"] = df["parsed_spans"].map(row_target_labels)

    print("Loading CRF model...")
    crf_model, _ = load_pickle_model(DEFAULT_CRF_MODEL_PATH)
    print("Loading SVM model...")
    svm_model, _ = load_svm_model(DEFAULT_SVM_MODEL_PATH)

    target_labels = TARGET_MODEL_LABELS
    if args.labels:
        requested = {label.strip().upper() for label in args.labels if label.strip()}
        target_labels = [label for label in TARGET_MODEL_LABELS if label in requested]
    examples_by_label: dict[str, list[dict[str, Any]]] = {label: [] for label in target_labels}
    seen_example_keys: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    predictions_cache: dict[int, dict[str, list[dict[str, Any]]]] = {}
    candidate_rows_by_label = {
        label: df.index[df["target_labels"].map(lambda labels, target=label: target in labels)].tolist()
        for label in target_labels
    }

    for label in target_labels:
        candidate_indices = candidate_rows_by_label[label][: args.max_candidate_rows_per_label]
        print(f"Searching {label}: {len(candidate_indices)} candidate rows")

        for position, idx in enumerate(candidate_indices, start=1):
            if len(examples_by_label[label]) >= args.examples_per_label:
                break
            if position % args.progress_every == 0:
                print(f"- {label}: scanned {position}/{len(candidate_indices)} candidate rows")

            row = df.loc[idx]
            if idx not in predictions_cache:
                predictions_cache[idx] = model_predictions(row["text"], crf_model, svm_model, "full")
            predictions = predictions_cache[idx]

            for span in row["parsed_spans"]:
                raw_label = str(span.get("label", "")).strip().lower()
                target_label = NEMOTRON_TO_MODEL_LABEL.get(raw_label)
                if target_label != label:
                    continue
                if len(examples_by_label[label]) >= args.examples_per_label:
                    break

                normalized_value = normalize_entity_value(span.get("text", ""))
                regex_labels = predicted_labels_for_value(predictions["regex"], normalized_value)
                crf_labels = predicted_labels_for_value(predictions["crf"], normalized_value)
                svm_labels = predicted_labels_for_value(predictions["svm"], normalized_value)

                regex_status = status_for_labels(regex_labels, target_label)
                crf_status = status_for_labels(crf_labels, target_label)
                svm_status = status_for_labels(svm_labels, target_label)

                if "correct" in {regex_status, crf_status, svm_status}:
                    continue

                failure_kind = "wrong_label" if any([regex_labels, crf_labels, svm_labels]) else "missed"
                example_key = (
                    str(row["uid"]),
                    target_label,
                    normalized_value,
                )
                if example_key in seen_example_keys[target_label]:
                    continue
                seen_example_keys[target_label].add(example_key)
                examples_by_label[label].append({
                    "uid": row["uid"],
                    "domain": row["domain"],
                    "document_type": row["document_type"],
                    "text": row["text"],
                    "entity_text": span.get("text", ""),
                    "target_label": target_label,
                    "source_label": raw_label,
                    "start": int(span.get("start", -1)),
                    "end": int(span.get("end", -1)),
                    "failure_kind": failure_kind,
                    "regex_status": regex_status,
                    "regex_labels": regex_labels,
                    "crf_status": crf_status,
                    "crf_labels": crf_labels,
                    "svm_status": svm_status,
                    "svm_labels": svm_labels,
                })

        print(f"- {label}: found {len(examples_by_label[label])}/{args.examples_per_label} examples")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    file_suffix = "all_labels" if set(target_labels) == set(TARGET_MODEL_LABELS) else "__".join(target_labels).lower()
    json_path = args.output_dir / f"nemotron_failure_examples_{file_suffix}.json"
    md_path = args.output_dir / f"nemotron_failure_examples_{file_suffix}.md"

    payload = {
        "dataset_path": str(args.dataset_path),
        "examples_per_label_requested": args.examples_per_label,
        "examples_by_label": examples_by_label,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    markdown_parts = ["# Nemotron failure examples where all models fail", ""]
    for label in target_labels:
        markdown_parts.append(f"## {label}")
        markdown_parts.append("")
        items = examples_by_label[label]
        if not items:
            markdown_parts.append("No examples found.")
            markdown_parts.append("")
            continue
        for index, example in enumerate(items, start=1):
            markdown_parts.append(example_to_markdown(label, index, example))
    md_path.write_text("\n".join(markdown_parts), encoding="utf-8")

    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")
    for label in target_labels:
        print(f"- {label}: {len(examples_by_label[label])} examples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
