from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from evaluate_nemotron_overlap import (
    DEFAULT_DATASET_PATH,
    MODEL_ALLOWED_LABELS,
    TARGET_MODEL_LABELS,
    best_model_rows,
    build_metric_row,
    filter_counter_by_labels,
    generate_plots,
    ground_truth_counter,
    matched_value_set,
    parse_spans,
    prediction_counter,
    relevant_ground_truth,
    safe_div,
    score_counters,
    wrong_label_breakdown,
)
from predict_all_models import (
    DEFAULT_CRF_MODEL_PATH,
    DEFAULT_SVM_MODEL_PATH,
    build_candidates,
    crf_inference,
    load_pickle_model,
    load_svm_model,
    normalize_crf_text,
    svm_inference,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "nemotron_overlap_eval_no_regex"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the hybrid PII pipeline on Nemotron labels with regex disabled."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to the local Nemotron parquet file. Default: {DEFAULT_DATASET_PATH}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for CSV/JSON outputs. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of relevant rows to evaluate after label filtering.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=250,
        help="Print progress every N evaluated rows.",
    )
    parser.add_argument(
        "--evaluation-mode",
        choices=("full",),
        default="full",
        help="Score regex, CRF and SVM on all 18 target labels.",
    )
    return parser.parse_args()


def empty_regex_result() -> dict[str, Any]:
    return {
        "text_pii_prob": 0.0,
        "label_probs": {},
        "spans": [],
    }


def model_predictions(
    text: str,
    crf_model: Any,
    svm_model: Any,
    evaluation_mode: str,
) -> dict[str, list[dict[str, Any]]]:
    normalized_text = normalize_crf_text(text)
    regex_result = empty_regex_result()
    crf_result = crf_inference(crf_model, normalized_text)
    candidates = build_candidates(regex_result, crf_result)
    svm_result = svm_inference(svm_model, candidates)

    regex_spans: list[dict[str, Any]] = []
    crf_spans = [span for span in crf_result["spans"] if str(span.get("label", "")).strip() in TARGET_MODEL_LABELS]
    svm_spans = [
        span
        for span in svm_result["spans"]
        if str(span.get("label")) != "NON_PII" and str(span.get("label", "")).strip() in TARGET_MODEL_LABELS
    ]

    if evaluation_mode == "full":
        combined_union_map: dict[tuple[str, str], dict[str, Any]] = {}
        for span in [*crf_spans, *svm_spans]:
            key = (str(span.get("label", "")).strip(), normalize_crf_text(str(span.get("value", ""))).lower())
            if key[0] and key[1] and key not in combined_union_map:
                combined_union_map[key] = span
        return {
            "regex": regex_spans,
            "crf": crf_spans,
            "svm": svm_spans,
            "combined_union": list(combined_union_map.values()),
        }

    raise ValueError(f"Unsupported evaluation mode: {evaluation_mode}")


def main() -> int:
    args = parse_args()
    started_at = time.time()

    if not args.dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {args.dataset_path}")

    print(f"Loading dataset: {args.dataset_path}")
    df = pd.read_parquet(args.dataset_path, columns=["text", "spans"])
    df["parsed_spans"] = df["spans"].map(parse_spans)
    df = df[df["parsed_spans"].map(relevant_ground_truth)].copy()

    if args.limit is not None:
        df = df.head(args.limit).copy()

    print(f"Relevant rows selected: {len(df)}")
    print(f"Target labels: {', '.join(TARGET_MODEL_LABELS)}")
    print(f"Evaluation mode: {args.evaluation_mode}")
    print("Regex configuration: disabled.")
    print("SVM note: the current pipeline only classifies CRF candidates in this variant.")

    print("Loading CRF model...")
    crf_model, crf_warnings = load_pickle_model(DEFAULT_CRF_MODEL_PATH)
    print("Loading SVM model...")
    svm_model, svm_warnings = load_svm_model(DEFAULT_SVM_MODEL_PATH)

    totals: dict[str, dict[str, Any]] = {
        model_name: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "wrong_label": 0,
            "per_label": defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "support": 0}),
            "wrong_label_pairs": Counter(),
        }
        for model_name in ("regex", "crf", "svm", "combined_union")
    }
    overlap_patterns: Counter[str] = Counter()

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        truth_counter = ground_truth_counter(row.parsed_spans)
        predictions = model_predictions(row.text, crf_model, svm_model, args.evaluation_mode)
        matched_by_model: dict[str, set[str]] = {}

        for model_name, spans in predictions.items():
            model_truth_counter = filter_counter_by_labels(
                truth_counter,
                MODEL_ALLOWED_LABELS[model_name],
            )
            pred_counter = prediction_counter(spans)
            tp, fp, fn, per_label = score_counters(model_truth_counter, pred_counter)
            wrong_label_total, wrong_label_pairs = wrong_label_breakdown(model_truth_counter, pred_counter)
            totals[model_name]["tp"] += tp
            totals[model_name]["fp"] += fp
            totals[model_name]["fn"] += fn
            totals[model_name]["wrong_label"] += wrong_label_total
            totals[model_name]["wrong_label_pairs"].update(wrong_label_pairs)
            if model_name in {"regex", "crf", "svm"}:
                matched_by_model[model_name] = matched_value_set(model_truth_counter, pred_counter)

            for label, counts in per_label.items():
                current = totals[model_name]["per_label"][label]
                current["tp"] += counts["tp"]
                current["fp"] += counts["fp"]
                current["fn"] += counts["fn"]
                current["support"] += counts["support"]

        overlap_values = set().union(*matched_by_model.values()) if matched_by_model else set()
        for value in overlap_values:
            pattern = "+".join(
                model_name
                for model_name in ("regex", "crf", "svm")
                if value in matched_by_model.get(model_name, set())
            )
            if pattern:
                overlap_patterns[pattern] += 1

        if idx % args.progress_every == 0:
            elapsed = time.time() - started_at
            rate = idx / elapsed if elapsed else 0.0
            print(f"Processed {idx}/{len(df)} rows ({rate:.2f} rows/sec)")

    summary_rows: list[dict[str, Any]] = []
    per_label_rows: list[dict[str, Any]] = []
    wrong_label_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []

    for model_name, values in totals.items():
        precision = safe_div(values["tp"], values["tp"] + values["fp"])
        recall = safe_div(values["tp"], values["tp"] + values["fn"])
        f1 = safe_div(2 * precision * recall, precision + recall)
        support = sum(counts["support"] for counts in values["per_label"].values())
        wrong_label_rate = safe_div(values["wrong_label"], support)
        found_any = values["tp"] + values["wrong_label"]
        found_any_rate = safe_div(found_any, support)

        summary_rows.append({
            "model": model_name,
            "tp": values["tp"],
            "fp": values["fp"],
            "fn": values["fn"],
            "wrong_label": values["wrong_label"],
            "found_any": found_any,
            "support": support,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "wrong_label_rate": round(wrong_label_rate, 6),
            "found_any_rate": round(found_any_rate, 6),
        })

        for label in TARGET_MODEL_LABELS:
            counts = values["per_label"][label]
            per_label_rows.append(build_metric_row(model_name, label, counts))

        for (true_label, predicted_label), count in values["wrong_label_pairs"].most_common():
            wrong_label_rows.append({
                "model": model_name,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "count": int(count),
            })

    best_rows = best_model_rows(per_label_rows)
    total_overlap = sum(overlap_patterns.values())
    ordered_patterns = [
        "regex",
        "crf",
        "svm",
        "regex+crf",
        "regex+svm",
        "crf+svm",
        "regex+crf+svm",
    ]
    for pattern in ordered_patterns:
        count = int(overlap_patterns.get(pattern, 0))
        overlap_rows.append({
            "pattern": pattern,
            "count": count,
            "share": round(safe_div(count, total_overlap), 6),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "nemotron_overlap_summary.csv"
    per_label_path = args.output_dir / "nemotron_overlap_per_label.csv"
    best_path = args.output_dir / "nemotron_overlap_best_model_per_label.csv"
    wrong_label_path = args.output_dir / "nemotron_overlap_wrong_label_counts.csv"
    overlap_path = args.output_dir / "nemotron_overlap_model_overlap.csv"
    json_path = args.output_dir / "nemotron_overlap_metrics.json"

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(per_label_rows).to_csv(per_label_path, index=False)
    pd.DataFrame(best_rows).to_csv(best_path, index=False)
    pd.DataFrame(wrong_label_rows).to_csv(wrong_label_path, index=False)
    pd.DataFrame(overlap_rows).to_csv(overlap_path, index=False)
    plot_paths = generate_plots(summary_rows, best_rows, args.output_dir, wrong_label_rows, overlap_rows)

    payload = {
        "dataset_path": str(args.dataset_path),
        "rows_evaluated": int(len(df)),
        "evaluation_mode": args.evaluation_mode,
        "regex_configuration": "disabled",
        "target_model_labels": TARGET_MODEL_LABELS,
        "warnings": {
            "crf": crf_warnings,
            "svm": svm_warnings,
        },
        "summary": summary_rows,
        "per_label": per_label_rows,
        "best_model_per_label": best_rows,
        "wrong_label_counts": wrong_label_rows,
        "model_overlap": overlap_rows,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("Overall metrics:")
    for row in summary_rows:
        print(
            f"- {row['model']}: "
            f"precision={row['precision']:.4f}, "
            f"recall={row['recall']:.4f}, "
            f"f1={row['f1']:.4f}, "
            f"support={row['support']}, "
            f"wrong_label={row['wrong_label']}, "
            f"found_any={row['found_any']}"
        )

    combined_row = next((row for row in summary_rows if row["model"] == "combined_union"), None)
    if combined_row is not None:
        print()
        print(
            "Combined unique PII found: "
            f"{combined_row['tp']} / {combined_row['support']} "
            f"({combined_row['recall']:.4f} recall)"
        )

    print()
    print(f"Saved summary CSV: {summary_path}")
    print(f"Saved per-label CSV: {per_label_path}")
    print(f"Saved best-model CSV: {best_path}")
    print(f"Saved wrong-label CSV: {wrong_label_path}")
    print(f"Saved overlap CSV: {overlap_path}")
    print(f"Saved JSON: {json_path}")
    for plot_path in plot_paths:
        print(f"Saved plot: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
