from __future__ import annotations

import argparse
import ast
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from crf5_pipeline.crf5_dataset import normalize_text
from predict_all_models import (
    DEFAULT_CRF_MODEL_PATH,
    DEFAULT_SVM_MODEL_PATH,
    build_candidates,
    crf_inference,
    load_pickle_model,
    load_svm_model,
    normalize_crf_text,
    regex_inference,
    svm_inference,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "Nemotron.parquet"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "nemotron_overlap_eval"

NEMOTRON_TO_MODEL_LABEL = {
    "account_number": "ACCOUNT_NUMBER",
    "api_key": "API_KEY",
    "bank_routing_number": "ROUTING_NUMBER",
    "coordinate": "COORDINATES",
    "credit_debit_card": "CREDIT_CARD_NUMBER",
    "customer_id": "CUSTOMER_ID",
    "cvv": "CREDIT_CARD_CVV",
    "email": "EMAIL",
    "employee_id": "EMPLOYEE_ID",
    "ipv4": "IPV4",
    "ipv6": "IPV6",
    "password": "PASSWORD",
    "phone_number": "PHONE_NUMBER",
    "pin": "PIN_NUMBER",
    "ssn": "SOCIAL_SECURITY_NUMBER",
    "street_address": "STREET_ADDRESS",
    "swift_bic": "SWIFT_CODE",
    "tax_id": "TAX_NUMBER",
}

TARGET_MODEL_LABELS = sorted(set(NEMOTRON_TO_MODEL_LABEL.values()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the hybrid PII pipeline on overlapping Nemotron labels."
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


def parse_spans(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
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


def normalize_entity_value(value: Any) -> str:
    return normalize_text(value).lower()


def ground_truth_counter(spans: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    counter: Counter[tuple[str, str]] = Counter()
    for span in spans:
        raw_label = str(span.get("label", "")).strip().lower()
        mapped_label = NEMOTRON_TO_MODEL_LABEL.get(raw_label)
        if mapped_label is None:
            continue
        normalized_value = normalize_entity_value(span.get("text", ""))
        if normalized_value:
            counter[(mapped_label, normalized_value)] += 1
    return counter


def filter_counter_by_labels(counter: Counter[tuple[str, str]], allowed_labels: set[str]) -> Counter[tuple[str, str]]:
    return Counter({key: count for key, count in counter.items() if key[0] in allowed_labels})


def prediction_counter(spans: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    counter: Counter[tuple[str, str]] = Counter()
    for span in spans:
        label = str(span.get("label", "")).strip()
        if label == "NON_PII" or label not in TARGET_MODEL_LABELS:
            continue
        normalized_value = normalize_entity_value(span.get("value", ""))
        if normalized_value:
            counter[(label, normalized_value)] += 1
    return counter


def wrong_label_breakdown(
    true_counter: Counter[tuple[str, str]],
    pred_counter: Counter[tuple[str, str]],
) -> tuple[int, Counter[tuple[str, str]]]:
    truth_by_value: dict[str, Counter[str]] = defaultdict(Counter)
    pred_by_value: dict[str, Counter[str]] = defaultdict(Counter)

    for (label, value), count in true_counter.items():
        truth_by_value[value][label] += count
    for (label, value), count in pred_counter.items():
        pred_by_value[value][label] += count

    confusion: Counter[tuple[str, str]] = Counter()
    wrong_label_total = 0

    for value in set(truth_by_value) & set(pred_by_value):
        truth_labels = truth_by_value[value].copy()
        pred_labels = pred_by_value[value].copy()

        # Remove exact matches first so only mislabeled overlaps remain.
        for label in list(set(truth_labels) & set(pred_labels)):
            matched = min(truth_labels[label], pred_labels[label])
            if matched:
                truth_labels[label] -= matched
                pred_labels[label] -= matched
                if truth_labels[label] <= 0:
                    del truth_labels[label]
                if pred_labels[label] <= 0:
                    del pred_labels[label]

        for pred_label in list(pred_labels):
            remaining_pred = pred_labels.get(pred_label, 0)
            if remaining_pred <= 0:
                continue
            for true_label in list(truth_labels):
                if true_label == pred_label:
                    continue
                remaining_true = truth_labels.get(true_label, 0)
                if remaining_true <= 0:
                    continue
                matched = min(remaining_pred, remaining_true)
                if matched <= 0:
                    continue
                confusion[(true_label, pred_label)] += matched
                wrong_label_total += matched
                remaining_pred -= matched
                truth_labels[true_label] -= matched
                if truth_labels[true_label] <= 0:
                    del truth_labels[true_label]
                if remaining_pred <= 0:
                    break
            if remaining_pred <= 0:
                pred_labels[pred_label] = 0

    return wrong_label_total, confusion


def value_counter_from_entity_counter(counter: Counter[tuple[str, str]]) -> Counter[str]:
    value_counter: Counter[str] = Counter()
    for (_, value), count in counter.items():
        value_counter[value] += count
    return value_counter


def matched_value_set(
    true_counter: Counter[tuple[str, str]],
    pred_counter: Counter[tuple[str, str]],
) -> set[str]:
    true_values = value_counter_from_entity_counter(true_counter)
    pred_values = value_counter_from_entity_counter(pred_counter)
    return {
        value
        for value in set(true_values) & set(pred_values)
        if min(true_values[value], pred_values[value]) > 0
    }


def score_counters(
    true_counter: Counter[tuple[str, str]],
    pred_counter: Counter[tuple[str, str]],
) -> tuple[int, int, int, dict[str, dict[str, int]]]:
    tp = fp = fn = 0
    per_label: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "support": 0})

    for (label, _), count in true_counter.items():
        per_label[label]["support"] += count

    for key in set(true_counter) | set(pred_counter):
        label, _ = key
        true_count = true_counter.get(key, 0)
        pred_count = pred_counter.get(key, 0)
        key_tp = min(true_count, pred_count)
        key_fp = max(0, pred_count - true_count)
        key_fn = max(0, true_count - pred_count)

        tp += key_tp
        fp += key_fp
        fn += key_fn

        per_label[label]["tp"] += key_tp
        per_label[label]["fp"] += key_fp
        per_label[label]["fn"] += key_fn

    return tp, fp, fn, per_label


def safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def build_metric_row(model_name: str, label: str, counts: dict[str, int]) -> dict[str, Any]:
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "model": model_name,
        "label": label,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": counts["support"],
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def relevant_ground_truth(spans: list[dict[str, Any]]) -> bool:
    return any(str(span.get("label", "")).strip().lower() in NEMOTRON_TO_MODEL_LABEL for span in spans)


def filter_spans_by_labels(spans: list[dict[str, Any]], allowed_labels: set[str]) -> list[dict[str, Any]]:
    return [span for span in spans if str(span.get("label", "")).strip() in allowed_labels]


def dedupe_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for span in spans:
        label = str(span.get("label", "")).strip()
        normalized_value = normalize_entity_value(span.get("value", ""))
        key = (label, normalized_value)
        if not label or not normalized_value or key in seen:
            continue
        seen.add(key)
        deduped.append(span)
    return deduped


def model_predictions(
    text: str,
    crf_model: Any,
    svm_model: Any,
    evaluation_mode: str,
) -> dict[str, list[dict[str, Any]]]:
    normalized_text = normalize_crf_text(text)
    regex_result = regex_inference(normalized_text)
    crf_result = crf_inference(crf_model, normalized_text)
    candidates = build_candidates(regex_result, crf_result)
    svm_result = svm_inference(svm_model, candidates)

    regex_spans = filter_spans_by_labels(regex_result["spans"], set(TARGET_MODEL_LABELS))
    crf_spans = filter_spans_by_labels(crf_result["spans"], set(TARGET_MODEL_LABELS))
    svm_spans = filter_spans_by_labels(
        [span for span in svm_result["spans"] if str(span.get("label")) != "NON_PII"],
        set(TARGET_MODEL_LABELS),
    )

    if evaluation_mode == "full":
        combined_union_spans = dedupe_spans([*regex_spans, *crf_spans, *svm_spans])
        return {
            "regex": regex_spans,
            "crf": crf_spans,
            "svm": svm_spans,
            "combined_union": combined_union_spans,
        }

    raise ValueError(f"Unsupported evaluation mode: {evaluation_mode}")


MODEL_ALLOWED_LABELS = {
    "regex": set(TARGET_MODEL_LABELS),
    "crf": set(TARGET_MODEL_LABELS),
    "svm": set(TARGET_MODEL_LABELS),
    "combined_union": set(TARGET_MODEL_LABELS),
}


def best_model_rows(per_label_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in per_label_rows:
        grouped[row["label"]][row["model"]] = row

    best_rows: list[dict[str, Any]] = []
    for label in TARGET_MODEL_LABELS:
        model_rows = grouped[label]
        ranked = sorted(
            (row for row in model_rows.values() if row["model"] in {"regex", "crf", "svm"}),
            key=lambda row: (row["f1"], row["recall"], row["precision"], -row["fp"]),
            reverse=True,
        )
        if not ranked:
            continue
        best = ranked[0]
        best_rows.append({
            "label": label,
            "support": int(best["support"]),
            "best_model": best["model"],
            "best_f1": best["f1"],
            "regex_f1": model_rows.get("regex", {}).get("f1", 0.0),
            "crf_f1": model_rows.get("crf", {}).get("f1", 0.0),
            "svm_f1": model_rows.get("svm", {}).get("f1", 0.0),
            "regex_recall": model_rows.get("regex", {}).get("recall", 0.0),
            "crf_recall": model_rows.get("crf", {}).get("recall", 0.0),
            "svm_recall": model_rows.get("svm", {}).get("recall", 0.0),
            "regex_precision": model_rows.get("regex", {}).get("precision", 0.0),
            "crf_precision": model_rows.get("crf", {}).get("precision", 0.0),
            "svm_precision": model_rows.get("svm", {}).get("precision", 0.0),
        })
    return best_rows


def generate_plots(
    summary_rows: list[dict[str, Any]],
    best_rows: list[dict[str, Any]],
    output_dir: Path,
    wrong_label_rows: list[dict[str, Any]],
    overlap_rows: list[dict[str, Any]],
) -> list[Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    generated_paths: list[Path] = []
    summary_df = pd.DataFrame(summary_rows)
    best_df = pd.DataFrame(best_rows)

    overall_df = summary_df.set_index("model").reindex(["regex", "crf", "svm", "combined_union"])
    metrics = ["precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(overall_df.index))
    width = 0.24
    palette = {"precision": "#5B8FF9", "recall": "#61DDAA", "f1": "#F6BD16"}
    for offset, metric in zip((-width, 0, width), metrics):
        values = overall_df[metric].to_numpy(dtype=float)
        bars = ax.bar(x + offset, values, width=width, label=metric.capitalize(), color=palette[metric])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([name.upper() for name in overall_df.index], fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Overall scores on Nemotron overlap labels")
    ax.legend()
    fig.tight_layout()
    overall_path = output_dir / "nemotron_overall_scores.png"
    fig.savefig(overall_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(overall_path)

    label_order = best_df["label"].tolist()
    heatmap_data = best_df[["regex_f1", "crf_f1", "svm_f1"]].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(12, 8))
    image = ax.imshow(heatmap_data, aspect="auto", cmap="Blues", vmin=0.0, vmax=max(1.0, float(np.nanmax(heatmap_data))))
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["Regex", "CRF", "SVM"], fontsize=11)
    ax.set_yticks(np.arange(len(label_order)))
    ax.set_yticklabels(label_order, fontsize=10)
    ax.set_title("F1 per label and model")
    for i in range(len(label_order)):
        for j in range(3):
            value = heatmap_data[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="F1")
    fig.tight_layout()
    heatmap_path = output_dir / "nemotron_f1_heatmap.png"
    fig.savefig(heatmap_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(heatmap_path)

    colors = {"regex": "#2F6DB0", "crf": "#D97706", "svm": "#2E8B57"}
    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(best_df))
    bar_colors = [colors.get(model, "#777777") for model in best_df["best_model"]]
    ax.barh(y, best_df["best_f1"], color=bar_colors)
    ax.set_yticks(y)
    ax.set_yticklabels(label_order, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1.0, float(best_df["best_f1"].max()) + 0.15))
    ax.set_xlabel("Best F1")
    ax.set_title("Best model per label")
    for idx, row in best_df.iterrows():
        ax.text(float(row["best_f1"]) + 0.01, idx, f"{row['best_model']} ({row['best_f1']:.2f})", va="center", fontsize=9)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=colors[key]) for key in ("regex", "crf", "svm")]
    ax.legend(legend_handles, ["Regex", "CRF", "SVM"], loc="lower right")
    fig.tight_layout()
    best_path = output_dir / "nemotron_best_model_per_label.png"
    fig.savefig(best_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated_paths.append(best_path)

    wrong_df = pd.DataFrame(wrong_label_rows)
    if not wrong_df.empty:
        chart_df = (
            wrong_df.groupby(["model", "true_label"], as_index=False)["count"]
            .sum()
            .sort_values(["model", "count"], ascending=[True, False])
        )
        top_rows = []
        for model_name in ["regex", "crf", "svm", "combined_union"]:
            subset = chart_df[chart_df["model"] == model_name].head(8)
            top_rows.append(subset)
        top_df = pd.concat(top_rows, ignore_index=True) if top_rows else pd.DataFrame(columns=chart_df.columns)

        if not top_df.empty:
            pivot = top_df.pivot(index="true_label", columns="model", values="count").fillna(0.0)
            pivot = pivot.reindex(sorted(pivot.index))
            fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(pivot.index))))
            image = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="Oranges")
            ax.set_xticks(np.arange(len(pivot.columns)))
            ax.set_xticklabels([str(col).upper() for col in pivot.columns], fontsize=10)
            ax.set_yticks(np.arange(len(pivot.index)))
            ax.set_yticklabels(pivot.index, fontsize=10)
            ax.set_title("Wrong-label counts by true label and model")
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    value = pivot.iloc[i, j]
                    ax.text(j, i, f"{int(value)}", ha="center", va="center", fontsize=9)
            fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Wrong-label count")
            fig.tight_layout()
            wrong_path = output_dir / "nemotron_wrong_label_heatmap.png"
            fig.savefig(wrong_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            generated_paths.append(wrong_path)

    overlap_df = pd.DataFrame(overlap_rows)
    if not overlap_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        labels = overlap_df["pattern"].tolist()
        values = overlap_df["count"].to_numpy(dtype=float)
        bars = ax.bar(labels, values, color="#7C6EE6")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5, f"{int(value)}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Matched PII values")
        ax.set_title("Overlap between regex, CRF and SVM on found PII")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        overlap_path = output_dir / "nemotron_model_overlap.png"
        fig.savefig(overlap_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated_paths.append(overlap_path)

    return generated_paths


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
    print("SVM note: the current pipeline only classifies regex/CRF candidates; it does not scan full text independently.")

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
    best_rows: list[dict[str, Any]]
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
