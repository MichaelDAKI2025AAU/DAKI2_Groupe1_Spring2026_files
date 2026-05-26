from __future__ import annotations

import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import pandas as pd
from joblib import Parallel, delayed

from .crf5_metrics import evaluate_entities, evaluate_token_labels
from .crf5_training import resolve_n_jobs, select_items, train_crf_silent

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


C1_VALUES = [0.01, 0.05, 0.1, 0.2, 0.5]
C2_VALUES = [0.01, 0.05, 0.1, 0.2, 0.5]
MAX_ITERATION_VALUES = [50, 100, 150]
ALL_POSSIBLE_TRANSITIONS_VALUES = [True, False]

DEFAULT_MAX_ROWS = 2662
DEFAULT_PRIMARY_METRIC = "entity_f1"


def parse_int_list(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def build_param_grid() -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for c1, c2, max_iterations, transitions in itertools.product(
        C1_VALUES,
        C2_VALUES,
        MAX_ITERATION_VALUES,
        ALL_POSSIBLE_TRANSITIONS_VALUES,
    ):
        grid.append({
            "algorithm": "lbfgs",
            "c1": c1,
            "c2": c2,
            "max_iterations": max_iterations,
            "all_possible_transitions": transitions,
        })
    return grid


def config_id(config: Dict[str, Any]) -> str:
    return (
        f"c1={config['c1']}_"
        f"c2={config['c2']}_"
        f"iters={config['max_iterations']}_"
        f"transitions={config['all_possible_transitions']}"
    )


def evaluate_config_on_folds(
    config: Dict[str, Any],
    fold_indices: Sequence[int],
    folds: Sequence[Tuple[Sequence[int], Sequence[int]]],
    X_dev: Sequence[Sequence[Dict[str, Any]]],
    y_dev: Sequence[Sequence[str]],
    dev_samples: Sequence[Any],
) -> Dict[str, Any]:
    token_macro_f1s: List[float] = []
    entity_f1s: List[float] = []
    fold_times: List[float] = []

    for fold_idx in fold_indices:
        train_idx, val_idx = folds[fold_idx]
        X_train = select_items(X_dev, train_idx)
        y_train = select_items(y_dev, train_idx)
        X_val = select_items(X_dev, val_idx)
        y_val = select_items(y_dev, val_idx)
        val_samples = select_items(dev_samples, val_idx)

        fold_start = time.time()
        model = train_crf_silent(X_train, y_train, config)
        y_val_pred = model.predict(X_val)
        fold_elapsed = time.time() - fold_start

        token_metrics = evaluate_token_labels(y_val, y_val_pred)
        entity_metrics = evaluate_entities(val_samples, y_val_pred)

        token_macro_f1s.append(token_metrics["macro"]["f1"])
        entity_f1s.append(entity_metrics["f1"])
        fold_times.append(fold_elapsed)

    return {
        "config": dict(config),
        "config_id": config_id(config),
        "folds_evaluated": len(fold_indices),
        "token_macro_f1_mean": sum(token_macro_f1s) / len(token_macro_f1s),
        "entity_f1_mean": sum(entity_f1s) / len(entity_f1s),
        "runtime_seconds": sum(fold_times),
    }


def evaluate_stage_configs(
    stage_no: int,
    configs: Sequence[Dict[str, Any]],
    fold_indices: Sequence[int],
    folds: Sequence[Tuple[Sequence[int], Sequence[int]]],
    X_dev: Sequence[Sequence[Dict[str, Any]]],
    y_dev: Sequence[Sequence[str]],
    dev_samples: Sequence[Any],
    n_jobs: int,
    parallel_backend: str,
) -> List[Dict[str, Any]]:
    resolved_n_jobs = resolve_n_jobs(n_jobs, len(configs))

    if resolved_n_jobs == 1:
        iterator: Iterable[Dict[str, Any]] = configs
        if tqdm is not None:
            iterator = tqdm(configs, desc=f"Stage {stage_no}", file=sys.stdout)

        results: List[Dict[str, Any]] = []
        for config in iterator:
            result = evaluate_config_on_folds(
                config=config,
                fold_indices=fold_indices,
                folds=folds,
                X_dev=X_dev,
                y_dev=y_dev,
                dev_samples=dev_samples,
            )
            result["stage"] = stage_no
            results.append(result)
        return results

    print(
        f"Running stage {stage_no} in parallel with {resolved_n_jobs} worker(s) "
        f"using backend='{parallel_backend}'."
    )

    if parallel_backend == "threading":
        futures = []
        stage_results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=resolved_n_jobs) as executor:
            for config in configs:
                futures.append(
                    executor.submit(
                        evaluate_config_on_folds,
                        config=config,
                        fold_indices=fold_indices,
                        folds=folds,
                        X_dev=X_dev,
                        y_dev=y_dev,
                        dev_samples=dev_samples,
                    )
                )

            completed = as_completed(futures)
            if tqdm is not None:
                completed = tqdm(completed, total=len(futures), desc=f"Stage {stage_no}", file=sys.stdout)

            for future in completed:
                result = future.result()
                result["stage"] = stage_no
                stage_results.append(result)
        return stage_results

    stage_results = Parallel(
        n_jobs=resolved_n_jobs,
        backend=parallel_backend,
        batch_size=1,
        pre_dispatch=resolved_n_jobs,
    )(
        delayed(evaluate_config_on_folds)(
            config=config,
            fold_indices=fold_indices,
            folds=folds,
            X_dev=X_dev,
            y_dev=y_dev,
            dev_samples=dev_samples,
        )
        for config in configs
    )

    for result in stage_results:
        result["stage"] = stage_no
    return stage_results


def ranking_key(result: Dict[str, Any], primary_metric: str) -> Tuple[float, float, float]:
    if primary_metric == "entity_f1":
        primary = result["entity_f1_mean"]
        secondary = result["token_macro_f1_mean"]
    else:
        primary = result["token_macro_f1_mean"]
        secondary = result["entity_f1_mean"]
    return (primary, secondary, -result["runtime_seconds"])


def stage_summary(stage_no: int, folds_used: int, top_k: int, results: Sequence[Dict[str, Any]], primary_metric: str) -> None:
    print("\n" + "=" * 80)
    print(f"STAGE {stage_no}")
    print("=" * 80)
    print(f"Folds used: {folds_used}")
    print(f"Survivors after stage: {top_k}")
    print("Top 5 configurations:")

    ranked = sorted(results, key=lambda result: ranking_key(result, primary_metric), reverse=True)
    for result in ranked[:5]:
        print(
            f"  {result['config_id']} | "
            f"entity_f1={result['entity_f1_mean']:.4f} | "
            f"token_macro_f1={result['token_macro_f1_mean']:.4f} | "
            f"runtime={result['runtime_seconds']:.2f}s"
        )


def save_results(results: Sequence[Dict[str, Any]], results_csv: str, best_json: str, primary_metric: str) -> None:
    rows: List[Dict[str, Any]] = []
    for result in results:
        row = {
            "stage": result["stage"],
            "config_id": result["config_id"],
            "folds_evaluated": result["folds_evaluated"],
            "token_macro_f1_mean": result["token_macro_f1_mean"],
            "entity_f1_mean": result["entity_f1_mean"],
            "runtime_seconds": result["runtime_seconds"],
        }
        row.update(result["config"])
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(
        by=[primary_metric.replace("_f1", "_f1_mean"), "runtime_seconds"],
        ascending=[False, True],
    )
    df.to_csv(results_csv, index=False)

    best_row = df.iloc[0].to_dict()
    with open(best_json, "w", encoding="utf-8") as handle:
        json.dump(best_row, handle, indent=2)

    print(f"\nSaved all stage results to: {results_csv}")
    print(f"Saved best configuration to: {best_json}")
