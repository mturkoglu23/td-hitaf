"""Leakage-free capacity and averaging controls for the DARWIN analysis.

The four comparators use the same 10 x 5 outer partitions as TD-HiTAF:
full-feature RF, full-feature ExtraTrees, a 4,300-tree RF capacity control,
and the unweighted mean of the 25 task and 18 descriptor expert probabilities.
No outcome-dependent model selection is performed in this control run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from train_adatask import TASKS, fit_predict_one_task, load_data


METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall_sensitivity",
    "specificity",
    "macro_f1",
    "roc_auc",
    "pr_auc",
    "brier",
)


def descriptor_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    groups: dict[str, list[tuple[int, str]]] = {}
    for column in frame.columns:
        if column in {"ID", "class"}:
            continue
        split_at = len(column)
        while split_at and column[split_at - 1].isdigit():
            split_at -= 1
        descriptor, task = column[:split_at], int(column[split_at:])
        groups.setdefault(descriptor, []).append((task, column))
    ordered = {
        descriptor: [column for _, column in sorted(values)]
        for descriptor, values in sorted(groups.items())
    }
    if len(ordered) != 18 or any(len(columns) != 25 for columns in ordered.values()):
        raise ValueError("Expected 18 descriptor groups containing 25 columns each.")
    return ordered


def expert_model(seed: int, trees: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=trees,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )


def fit_predict_group(
    frame: pd.DataFrame,
    columns: list[str],
    fit_idx: np.ndarray,
    predict_idx: np.ndarray,
    y: np.ndarray,
    seed: int,
    trees: int,
) -> np.ndarray:
    model = expert_model(seed, trees)
    model.fit(frame.loc[fit_idx, columns].to_numpy(dtype=float), y[fit_idx])
    return model.predict_proba(frame.loc[predict_idx, columns].to_numpy(dtype=float))[:, 1]


def metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    predictions = scores >= 0.5
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall_sensitivity": recall_score(y_true, predictions, zero_division=0),
        "specificity": tn / (tn + fp),
        "macro_f1": f1_score(y_true, predictions, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "brier": brier_score_loss(y_true, scores),
    }


def repetition_table(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for repetition, group in predictions.groupby("repetition", sort=True):
        rows.append({"model": model, "repetition": repetition, **metrics(group.y_true, group.y_score)})
    return pd.DataFrame(rows)


def summarize(repetitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in repetitions.groupby("model", sort=False):
        row: dict[str, object] = {"model": model, "n_repetitions": len(group)}
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_sd"] = values.std(ddof=1) if len(values) > 1 else np.nan
            if len(values) > 1:
                low, high = stats.t.interval(
                    0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values)
                )
            else:
                low = high = np.nan
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--output-dir", default="results/capacity_controls")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def forest(kind: str, trees: int, seed: int, jobs: int) -> Pipeline:
    cls = RandomForestClassifier if kind == "rf" else ExtraTreesClassifier
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                cls(
                    n_estimators=trees,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=jobs,
                ),
            ),
        ]
    )


def expert_mean_scores(
    frame: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    task_columns: dict[int, list[str]],
    descriptor_groups: dict[str, list[str]],
    seed: int,
    jobs: int,
) -> np.ndarray:
    task_outputs = joblib.Parallel(n_jobs=jobs, prefer="threads")(
        joblib.delayed(fit_predict_one_task)(
            frame.loc[train_idx, task_columns[task]].to_numpy(dtype=float),
            y[train_idx],
            frame.loc[test_idx, task_columns[task]].to_numpy(dtype=float),
            seed + 5000 + task,
            100,
        )
        for task in TASKS
    )
    descriptor_outputs = joblib.Parallel(n_jobs=jobs, prefer="threads")(
        joblib.delayed(fit_predict_group)(
            frame,
            columns,
            train_idx,
            test_idx,
            y,
            seed + 10000 + position,
            100,
        )
        for position, columns in enumerate(descriptor_groups.values(), 1)
    )
    return np.column_stack([*task_outputs, *descriptor_outputs]).mean(axis=1)


def main() -> None:
    args = parse_args()
    started = time.time()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame, y, participant_ids, task_columns = load_data(Path(args.data).resolve())
    descriptor_groups = descriptor_columns(frame)
    X = frame.drop(columns=["ID", "class"]).to_numpy(dtype=float)
    prediction_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []

    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(args.outer_folds, shuffle=True, random_state=seed)
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):
            fold_seed = seed * 100 + outer_fold
            model_scores: dict[str, np.ndarray] = {}
            for name, kind, trees in [
                ("rf_full_450", "rf", 300),
                ("extra_trees_full_450", "et", 300),
                ("rf_capacity_4300", "rf", 4300),
            ]:
                model = forest(kind, trees, fold_seed, args.jobs)
                model.fit(X[train_idx], y[train_idx])
                model_scores[name] = model.predict_proba(X[test_idx])[:, 1]
            model_scores["expert_mean_43"] = expert_mean_scores(
                frame,
                y,
                train_idx,
                test_idx,
                task_columns,
                descriptor_groups,
                fold_seed,
                args.jobs,
            )

            status = []
            for name, scores in model_scores.items():
                scores = np.clip(scores, 1e-5, 1 - 1e-5)
                row_metrics = metrics(y[test_idx], scores)
                fold_rows.append(
                    {
                        "model": name,
                        "repetition": repetition,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        **row_metrics,
                    }
                )
                for local, global_index in enumerate(test_idx):
                    prediction_rows.append(
                        {
                            "model": name,
                            "repetition": repetition,
                            "seed": seed,
                            "outer_fold": outer_fold,
                            "participant_id": participant_ids[global_index],
                            "y_true": int(y[global_index]),
                            "y_score": float(scores[local]),
                            "y_pred": int(scores[local] >= 0.5),
                        }
                    )
                status.append(f"{name}={row_metrics['roc_auc']:.3f}")
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                + " ".join(status),
                flush=True,
            )

    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)
    repetitions = pd.concat(
        [repetition_table(group, name) for name, group in predictions.groupby("model", sort=False)],
        ignore_index=True,
    )
    summary = summarize(repetitions)
    predictions.to_csv(output / "predictions.csv", index=False)
    folds.to_csv(output / "fold_metrics.csv", index=False)
    repetitions.to_csv(output / "repetition_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    config = {
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "seed_start": args.seed_start,
        "decision_threshold": 0.5,
        "rf_full_trees": 300,
        "extra_trees_full_trees": 300,
        "rf_capacity_trees": 4300,
        "expert_count": 43,
        "trees_per_expert": 100,
        "model_selection": "none; post-review sensitivity controls",
        "runtime_minutes": (time.time() - started) / 60,
    }
    (output / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
