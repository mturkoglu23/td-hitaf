"""Run the pre-approved final external-dataset evidence package.

The script does not alter the locked TD-HiTAF architecture or threshold. It
adds leakage-controlled baselines, external branch ablations, an age-only
confounding benchmark, a repeated 1:1 age-matched Preti analysis, and an
Inputlog nested leave-one-subject-out sensitivity analysis.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, LeaveOneOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from run_external_td_hitaf import (
    METRICS,
    build_inputlog,
    build_preti,
    prediction_metrics,
)
from train_ca_hitaf import group_probability_matrices, select_fusion
from train_ca_hitaf_ablation import selected_features
from train_hitaf import mean_ci


ROOT = Path(__file__).resolve().parents[1]
BASELINES = ("logistic_regression", "svm_rbf", "random_forest", "xgboost")
TD_MODELS = ("td_hitaf", "task_only", "descriptor_only")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--output-dir", default="results/external_final")
    parser.add_argument("--report", default="EXTERNAL_FINAL_RESULTS.md")
    return parser.parse_args()


def baseline_specs(seed: int, n_features: int, class_ratio: float) -> dict:
    k_values: list[object] = sorted({min(5, n_features), min(10, n_features)})
    k_values.append("all")
    common = [
        ("imputer", SimpleImputer(strategy="median")),
        ("selector", SelectKBest(score_func=f_classif)),
        ("scaler", StandardScaler()),
    ]
    return {
        "logistic_regression": (
            Pipeline(
                common
                + [
                    (
                        "model",
                        LogisticRegression(
                            max_iter=10000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    )
                ]
            ),
            {"selector__k": k_values, "model__C": [0.1, 1.0, 10.0]},
        ),
        "svm_rbf": (
            Pipeline(
                common
                + [
                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            probability=True,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    )
                ]
            ),
            {
                "selector__k": k_values,
                "model__C": [0.5, 2.0, 10.0],
                "model__gamma": ["scale", "auto"],
            },
        ),
        "random_forest": (
            Pipeline(
                common
                + [
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300,
                            class_weight="balanced_subsample",
                            min_samples_leaf=2,
                            max_features="sqrt",
                            random_state=seed,
                            n_jobs=1,
                        ),
                    )
                ]
            ),
            {"selector__k": k_values, "model__max_depth": [None, 6]},
        ),
        "xgboost": (
            Pipeline(
                common
                + [
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=250,
                            learning_rate=0.05,
                            subsample=0.9,
                            colsample_bytree=0.9,
                            objective="binary:logistic",
                            eval_metric="logloss",
                            random_state=seed,
                            n_jobs=1,
                            tree_method="hist",
                        ),
                    )
                ]
            ),
            {
                "selector__k": k_values,
                "model__max_depth": [2, 4],
                "model__scale_pos_weight": [1.0, max(1.0, class_ratio)],
            },
        ),
    }


def age_only_spec(seed: int) -> tuple[Pipeline, dict]:
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=10000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    return pipeline, {"model__C": [0.1, 1.0, 10.0]}


def single_family_features(probabilities: np.ndarray) -> np.ndarray:
    return selected_features(
        "descriptor_only",
        np.empty((len(probabilities), 0)),
        np.empty((len(probabilities), 0)),
        probabilities,
    )


def fit_baseline(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    inner_folds: int,
    fold_seed: int,
    jobs: int,
) -> tuple[np.ndarray, dict, float]:
    negatives = int((y[train_idx] == 0).sum())
    positives = int((y[train_idx] == 1).sum())
    ratio = negatives / positives
    pipeline, grid = baseline_specs(fold_seed, X.shape[1], ratio)[name]
    inner = StratifiedKFold(
        n_splits=inner_folds, shuffle=True, random_state=fold_seed
    )
    search = GridSearchCV(
        clone(pipeline),
        grid,
        scoring="roc_auc",
        cv=inner,
        n_jobs=jobs,
        refit=True,
        error_score="raise",
    )
    search.fit(X.iloc[train_idx], y[train_idx])
    scores = search.predict_proba(X.iloc[test_idx])[:, 1]
    return scores, search.best_params_, float(search.best_score_)


def fit_age_only(
    frame: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    inner_folds: int,
    fold_seed: int,
    jobs: int,
) -> tuple[np.ndarray, dict, float]:
    pipeline, grid = age_only_spec(fold_seed)
    inner = StratifiedKFold(
        n_splits=inner_folds, shuffle=True, random_state=fold_seed
    )
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="roc_auc",
        cv=inner,
        n_jobs=jobs,
        refit=True,
        error_score="raise",
    )
    search.fit(frame.iloc[train_idx][["age"]], y[train_idx])
    scores = search.predict_proba(frame.iloc[test_idx][["age"]])[:, 1]
    return scores, search.best_params_, float(search.best_score_)


def append_predictions(
    rows: list[dict],
    dataset: str,
    model: str,
    repetition: int,
    seed: int,
    outer_fold: int,
    participant_ids: np.ndarray,
    y: np.ndarray,
    test_idx: np.ndarray,
    scores: np.ndarray,
) -> None:
    for local, global_index in enumerate(test_idx):
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "repetition": repetition,
                "seed": seed,
                "outer_fold": outer_fold,
                "participant_id": str(participant_ids[global_index]),
                "y_true": int(y[global_index]),
                "y_score": float(scores[local]),
                "y_pred": int(scores[local] >= 0.5),
            }
        )


def run_fixed_dataset(
    dataset: str,
    values: tuple,
    args: argparse.Namespace,
    include_age_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame, y, participant_ids, task_groups, descriptor_groups = values
    feature_names = [name for columns in task_groups.values() for name in columns]
    X = frame[feature_names].copy()
    prediction_rows: list[dict] = []
    fold_rows: list[dict] = []
    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(
            n_splits=args.outer_folds, shuffle=True, random_state=seed
        )
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):
            fold_seed = seed * 100 + outer_fold
            for model in BASELINES:
                scores, params, inner_auc = fit_baseline(
                    model,
                    X,
                    y,
                    train_idx,
                    test_idx,
                    args.inner_folds,
                    fold_seed,
                    args.jobs,
                )
                metrics = prediction_metrics(y[test_idx], scores)
                fold_rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "repetition": repetition,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        "inner_auc": inner_auc,
                        "best_params": json.dumps(params, sort_keys=True),
                        **metrics,
                    }
                )
                append_predictions(
                    prediction_rows,
                    dataset,
                    model,
                    repetition,
                    seed,
                    outer_fold,
                    participant_ids,
                    y,
                    test_idx,
                    scores,
                )

            if include_age_only:
                scores, params, inner_auc = fit_age_only(
                    frame,
                    y,
                    train_idx,
                    test_idx,
                    args.inner_folds,
                    fold_seed + 10000,
                    args.jobs,
                )
                metrics = prediction_metrics(y[test_idx], scores)
                fold_rows.append(
                    {
                        "dataset": dataset,
                        "model": "age_only_logistic",
                        "repetition": repetition,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        "inner_auc": inner_auc,
                        "best_params": json.dumps(params, sort_keys=True),
                        **metrics,
                    }
                )
                append_predictions(
                    prediction_rows,
                    dataset,
                    "age_only_logistic",
                    repetition,
                    seed,
                    outer_fold,
                    participant_ids,
                    y,
                    test_idx,
                    scores,
                )

            task_oof, task_test = group_probability_matrices(
                frame,
                y,
                train_idx,
                test_idx,
                task_groups,
                args.inner_folds,
                fold_seed + 30000,
                args.trees,
                args.jobs,
            )
            descriptor_oof, descriptor_test = group_probability_matrices(
                frame,
                y,
                train_idx,
                test_idx,
                descriptor_groups,
                args.inner_folds,
                fold_seed + 60000,
                args.trees,
                args.jobs,
            )
            td_features = {
                "td_hitaf": (
                    selected_features(
                        "no_global",
                        np.empty((len(train_idx), 0)),
                        task_oof,
                        descriptor_oof,
                    ),
                    selected_features(
                        "no_global",
                        np.empty((len(test_idx), 0)),
                        task_test,
                        descriptor_test,
                    ),
                ),
                "task_only": (
                    single_family_features(task_oof),
                    single_family_features(task_test),
                ),
                "descriptor_only": (
                    single_family_features(descriptor_oof),
                    single_family_features(descriptor_test),
                ),
            }
            for offset, model in enumerate(TD_MODELS):
                fusion_train, fusion_test = td_features[model]
                fusion, params, inner_auc = select_fusion(
                    fusion_train,
                    y[train_idx],
                    args.inner_folds,
                    fold_seed + offset,
                    args.jobs,
                )
                scores = np.clip(
                    fusion.predict_proba(fusion_test)[:, 1], 1e-5, 1 - 1e-5
                )
                metrics = prediction_metrics(y[test_idx], scores)
                fold_rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "repetition": repetition,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        "inner_auc": inner_auc,
                        "best_params": json.dumps(params, sort_keys=True),
                        **metrics,
                    }
                )
                append_predictions(
                    prediction_rows,
                    dataset,
                    model,
                    repetition,
                    seed,
                    outer_fold,
                    participant_ids,
                    y,
                    test_idx,
                    scores,
                )
            print(
                f"dataset={dataset} repeat={repetition}/{args.repeats} "
                f"fold={outer_fold}/{args.outer_folds}",
                flush=True,
            )
    return pd.DataFrame(prediction_rows), pd.DataFrame(fold_rows)


def matched_preti(seed: int) -> tuple:
    frame, _, _, task_groups, descriptor_groups = build_preti()
    patients = frame.index[frame["target"] == 1].to_numpy()
    controls = frame.index[frame["target"] == 0].to_numpy()
    patient_age = frame.loc[patients, "age"].to_numpy(dtype=float)
    control_age = frame.loc[controls, "age"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    cost = np.abs(patient_age[:, None] - control_age[None, :])
    cost = cost + rng.uniform(0.0, 1e-6, size=cost.shape)
    patient_rows, control_cols = linear_sum_assignment(cost)
    selected = np.concatenate([patients[patient_rows], controls[control_cols]])
    matched = frame.loc[selected].copy().reset_index(drop=True)
    matched["match_age_difference"] = np.nan
    y = matched["target"].to_numpy(dtype=int)
    ids = matched["participant_id"].to_numpy(dtype=str)
    return matched, y, ids, task_groups, descriptor_groups


def run_matched_preti(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_frames = []
    fold_frames = []
    match_rows = []
    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        values = matched_preti(seed)
        frame, y, ids, _, _ = values
        patient_ages = frame.loc[frame["target"] == 1, "age"].sort_values().to_numpy()
        control_ages = frame.loc[frame["target"] == 0, "age"].sort_values().to_numpy()
        match_rows.append(
            {
                "repetition": repetition,
                "n": len(frame),
                "patient_age_mean": patient_ages.mean(),
                "control_age_mean": control_ages.mean(),
                "mean_sorted_pair_abs_age_difference": np.abs(
                    patient_ages - control_ages
                ).mean(),
                "max_sorted_pair_abs_age_difference": np.abs(
                    patient_ages - control_ages
                ).max(),
                "participant_ids": "|".join(sorted(ids.tolist())),
            }
        )
        local_args = argparse.Namespace(**vars(args))
        local_args.repeats = 1
        local_args.seed_start = seed
        predictions, folds = run_fixed_dataset(
            "preti_age_matched_1to1", values, local_args, include_age_only=True
        )
        predictions["repetition"] = repetition
        folds["repetition"] = repetition
        prediction_frames.append(predictions)
        fold_frames.append(folds)
    return (
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(fold_frames, ignore_index=True),
        pd.DataFrame(match_rows),
    )


def run_inputlog_loocv(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame, y, participant_ids, task_groups, descriptor_groups = build_inputlog()
    feature_names = [name for columns in task_groups.values() for name in columns]
    X = frame[feature_names].copy()
    prediction_rows: list[dict] = []
    fold_rows: list[dict] = []
    loo = LeaveOneOut()
    for outer_fold, (train_idx, test_idx) in enumerate(loo.split(X), 1):
        fold_seed = args.seed_start * 100 + outer_fold
        for model in BASELINES:
            scores, params, inner_auc = fit_baseline(
                model,
                X,
                y,
                train_idx,
                test_idx,
                args.inner_folds,
                fold_seed,
                args.jobs,
            )
            append_predictions(
                prediction_rows,
                "inputlog_loocv",
                model,
                1,
                args.seed_start,
                outer_fold,
                participant_ids,
                y,
                test_idx,
                scores,
            )
            fold_rows.append(
                {
                    "dataset": "inputlog_loocv",
                    "model": model,
                    "outer_fold": outer_fold,
                    "held_out_id": str(participant_ids[test_idx[0]]),
                    "y_true": int(y[test_idx[0]]),
                    "y_score": float(scores[0]),
                    "inner_auc": inner_auc,
                    "best_params": json.dumps(params, sort_keys=True),
                }
            )
        task_oof, task_test = group_probability_matrices(
            frame,
            y,
            train_idx,
            test_idx,
            task_groups,
            args.inner_folds,
            fold_seed + 30000,
            args.trees,
            args.jobs,
        )
        descriptor_oof, descriptor_test = group_probability_matrices(
            frame,
            y,
            train_idx,
            test_idx,
            descriptor_groups,
            args.inner_folds,
            fold_seed + 60000,
            args.trees,
            args.jobs,
        )
        train_features = selected_features(
            "no_global",
            np.empty((len(train_idx), 0)),
            task_oof,
            descriptor_oof,
        )
        test_features = selected_features(
            "no_global",
            np.empty((len(test_idx), 0)),
            task_test,
            descriptor_test,
        )
        fusion, params, inner_auc = select_fusion(
            train_features, y[train_idx], args.inner_folds, fold_seed, args.jobs
        )
        scores = np.clip(
            fusion.predict_proba(test_features)[:, 1], 1e-5, 1 - 1e-5
        )
        append_predictions(
            prediction_rows,
            "inputlog_loocv",
            "td_hitaf",
            1,
            args.seed_start,
            outer_fold,
            participant_ids,
            y,
            test_idx,
            scores,
        )
        fold_rows.append(
            {
                "dataset": "inputlog_loocv",
                "model": "td_hitaf",
                "outer_fold": outer_fold,
                "held_out_id": str(participant_ids[test_idx[0]]),
                "y_true": int(y[test_idx[0]]),
                "y_score": float(scores[0]),
                "inner_auc": inner_auc,
                "best_params": json.dumps(params, sort_keys=True),
            }
        )
        print(f"dataset=inputlog_loocv fold={outer_fold}/{len(y)}", flush=True)
    predictions = pd.DataFrame(prediction_rows)
    summary_rows = []
    for model, group in predictions.groupby("model", sort=False):
        summary_rows.append(
            {
                "dataset": "inputlog_loocv",
                "model": model,
                **prediction_metrics(
                    group["y_true"].to_numpy(dtype=int),
                    group["y_score"].to_numpy(dtype=float),
                ),
            }
        )
    return predictions, pd.DataFrame(summary_rows)


def repetition_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = predictions.groupby(["dataset", "model", "repetition"], sort=False)
    for (dataset, model, repetition), group in grouped:
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "repetition": repetition,
                **prediction_metrics(
                    group["y_true"].to_numpy(dtype=int),
                    group["y_score"].to_numpy(dtype=float),
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize(repetitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, model), group in repetitions.groupby(
        ["dataset", "model"], sort=False
    ):
        row: dict[str, object] = {
            "dataset": dataset,
            "model": model,
            "n_repetitions": len(group),
        }
        for metric in METRICS:
            mean, sd, low, high = mean_ci(group[metric].to_numpy(dtype=float))
            row.update(
                {
                    f"{metric}_mean": mean,
                    f"{metric}_sd": sd,
                    f"{metric}_ci95_low": low,
                    f"{metric}_ci95_high": high,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def participant_average(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    subset = predictions[predictions["model"] == model]
    return (
        subset.groupby("participant_id", as_index=False)
        .agg(y_true=("y_true", "first"), y_score=("y_score", "mean"))
        .sort_values("participant_id")
        .reset_index(drop=True)
    )


def holm_adjust(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def paired_comparison(
    predictions: pd.DataFrame,
    dataset: str,
    comparator: str,
    resamples: int,
    seed: int,
) -> dict:
    td = participant_average(predictions, "td_hitaf")
    other = participant_average(predictions, comparator)
    merged = td.merge(
        other,
        on=["participant_id", "y_true"],
        suffixes=("_td", "_other"),
        validate="one_to_one",
    )
    y = merged["y_true"].to_numpy(dtype=int)
    td_score = merged["y_score_td"].to_numpy(dtype=float)
    other_score = merged["y_score_other"].to_numpy(dtype=float)
    observed = sklearn.metrics.roc_auc_score(y, td_score) - sklearn.metrics.roc_auc_score(
        y, other_score
    )
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(y == value) for value in (0, 1)]
    boot = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sampled = np.concatenate(
            [rng.choice(values, size=len(values), replace=True) for values in class_indices]
        )
        boot[index] = sklearn.metrics.roc_auc_score(
            y[sampled], td_score[sampled]
        ) - sklearn.metrics.roc_auc_score(y[sampled], other_score[sampled])
    swap_differences = np.empty(resamples, dtype=float)
    for index in range(resamples):
        swap = rng.integers(0, 2, size=len(y), dtype=bool)
        first = np.where(swap, other_score, td_score)
        second = np.where(swap, td_score, other_score)
        swap_differences[index] = sklearn.metrics.roc_auc_score(
            y, first
        ) - sklearn.metrics.roc_auc_score(y, second)
    permutation_p = (1 + np.sum(np.abs(swap_differences) >= abs(observed))) / (
        resamples + 1
    )
    td_pred = td_score >= 0.5
    other_pred = other_score >= 0.5
    b01 = int(np.sum((td_pred == y) & (other_pred != y)))
    b10 = int(np.sum((td_pred != y) & (other_pred == y)))
    discordant = b01 + b10
    mcnemar_p = (
        float(binomtest(min(b01, b10), discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    return {
        "dataset": dataset,
        "comparator": comparator,
        "n": len(y),
        "auc_td": sklearn.metrics.roc_auc_score(y, td_score),
        "auc_comparator": sklearn.metrics.roc_auc_score(y, other_score),
        "auc_difference_td_minus_comparator": observed,
        "auc_bootstrap_ci95_low": float(np.quantile(boot, 0.025)),
        "auc_bootstrap_ci95_high": float(np.quantile(boot, 0.975)),
        "auc_permutation_p": float(permutation_p),
        "accuracy_td": sklearn.metrics.accuracy_score(y, td_pred),
        "accuracy_comparator": sklearn.metrics.accuracy_score(y, other_pred),
        "mcnemar_td_correct_only": b01,
        "mcnemar_comparator_correct_only": b10,
        "mcnemar_p": mcnemar_p,
    }


def all_comparisons(
    predictions: pd.DataFrame, args: argparse.Namespace
) -> pd.DataFrame:
    rows = []
    fixed_datasets = ["preti_full", "preti_age82plus", "inputlog_complete"]
    comparators = [*BASELINES, "task_only", "descriptor_only"]
    for dataset_index, dataset in enumerate(fixed_datasets):
        subset = predictions[predictions["dataset"] == dataset]
        dataset_rows = []
        for comparator_index, comparator in enumerate(comparators):
            dataset_rows.append(
                paired_comparison(
                    subset,
                    dataset,
                    comparator,
                    args.resamples,
                    args.seed_start + dataset_index * 100 + comparator_index,
                )
            )
        auc_adjusted = holm_adjust([row["auc_permutation_p"] for row in dataset_rows])
        mcnemar_adjusted = holm_adjust([row["mcnemar_p"] for row in dataset_rows])
        for row, auc_p, acc_p in zip(dataset_rows, auc_adjusted, mcnemar_adjusted):
            row["auc_permutation_p_holm"] = auc_p
            row["mcnemar_p_holm"] = acc_p
            rows.append(row)
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    loocv: pd.DataFrame,
    matches: pd.DataFrame,
    runtime_minutes: float,
) -> None:
    names = {
        "logistic_regression": "Logistic Regression",
        "svm_rbf": "SVM-RBF",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "age_only_logistic": "Yalnız yaş lojistik",
        "td_hitaf": "TD-HiTAF",
        "task_only": "Task-only",
        "descriptor_only": "Descriptor-only",
    }
    lines = [
        "# Dış Veri Kümeleri Final Deney Paketi",
        "",
        "## Protokol",
        "",
        "Bütün öğrenilen preprocessing, özellik seçimi, hiperparametre seçimi ve TD-HiTAF OOF füzyonu outer-training içinde yürütüldü. Karar eşiği 0,5 olarak sabit tutuldu. TD-HiTAF mimarisi veya dış sonuçlara göre özellik/seed seçimi değiştirilmedi.",
        "",
    ]
    for dataset in summary["dataset"].drop_duplicates():
        lines.extend(
            [
                f"## {dataset}",
                "",
                "| Model | Accuracy | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity | Brier | ECE |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        subset = summary[summary["dataset"] == dataset].sort_values(
            "roc_auc_mean", ascending=False
        )
        for _, row in subset.iterrows():
            lines.append(
                f"| {names.get(row['model'], row['model'])} | "
                f"{row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f} | "
                f"{row['balanced_accuracy_mean']:.3f} ± {row['balanced_accuracy_sd']:.3f} | "
                f"{row['roc_auc_mean']:.3f} ± {row['roc_auc_sd']:.3f} | "
                f"{row['macro_f1_mean']:.3f} | {row['recall_sensitivity_mean']:.3f} | "
                f"{row['specificity_mean']:.3f} | {row['brier_mean']:.3f} | "
                f"{row['ece_mean']:.3f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Katılımcı-düzeyi eşleştirilmiş karşılaştırmalar",
            "",
            "| Veri | Karşılaştırıcı | ΔAUC TD−model | %95 bootstrap | Holm p | ΔAccuracy | McNemar Holm p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in comparisons.iterrows():
        lines.append(
            f"| {row['dataset']} | {names.get(row['comparator'], row['comparator'])} | "
            f"{row['auc_difference_td_minus_comparator']:+.4f} | "
            f"[{row['auc_bootstrap_ci95_low']:+.4f}, {row['auc_bootstrap_ci95_high']:+.4f}] | "
            f"{row['auc_permutation_p_holm']:.4f} | "
            f"{row['accuracy_td'] - row['accuracy_comparator']:+.4f} | "
            f"{row['mcnemar_p_holm']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Inputlog nested LOOCV duyarlılığı",
            "",
            "| Model | Accuracy | Balanced accuracy | ROC-AUC | Macro-F1 | Sensitivity | Specificity |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in loocv.sort_values("roc_auc", ascending=False).iterrows():
        lines.append(
            f"| {names.get(row['model'], row['model'])} | {row['accuracy']:.3f} | "
            f"{row['balanced_accuracy']:.3f} | {row['roc_auc']:.3f} | "
            f"{row['macro_f1']:.3f} | {row['recall_sensitivity']:.3f} | "
            f"{row['specificity']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Yaş eşleştirme denetimi",
            "",
            f"Preti 1:1 optimal eşleştirmede her tekrarda 12 demans ve 12 kontrol kullanıldı. Ortalama sıralı çift mutlak yaş farkı {matches['mean_sorted_pair_abs_age_difference'].mean():.2f} yıl, en büyük farkların ortalaması {matches['max_sorted_pair_abs_age_difference'].mean():.2f} yıldır.",
            "",
            "## Yorum sınırları",
            "",
            "Preti etiketi genel demanstır ve hasta sayısı 12'dir. Yaş eşleştirme gözlenen yaş dağılımını dengeler; ölçülmeyen kohort/merkez farklarını ortadan kaldırmaz. Inputlog kalem el yazısı değil klavye yazma sürecidir ve pozitif sınıf MCI+AD birleşimidir. Tekrarlı CV aralıkları bağımsız popülasyon güven aralığı değildir.",
            "",
            f"Toplam çalışma süresi: {runtime_minutes:.1f} dakika.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings(
        "ignore", message="Features .* are constant.", category=UserWarning
    )
    datasets = {
        "preti_full": (build_preti(), True),
        "preti_age82plus": (build_preti(age_min=82), True),
        "inputlog_complete": (build_inputlog(), False),
    }
    prediction_frames = []
    fold_frames = []
    for dataset, (values, include_age) in datasets.items():
        predictions, folds = run_fixed_dataset(
            dataset, values, args, include_age_only=include_age
        )
        prediction_frames.append(predictions)
        fold_frames.append(folds)
    matched_predictions, matched_folds, matches = run_matched_preti(args)
    prediction_frames.append(matched_predictions)
    fold_frames.append(matched_folds)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    folds = pd.concat(fold_frames, ignore_index=True)
    repetitions = repetition_metrics(predictions)
    summary = summarize(repetitions)
    comparisons = all_comparisons(predictions, args)
    loocv_predictions, loocv_summary = run_inputlog_loocv(args)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    matches.to_csv(output_dir / "preti_age_matches.csv", index=False)
    loocv_predictions.to_csv(output_dir / "inputlog_loocv_predictions.csv", index=False)
    loocv_summary.to_csv(output_dir / "inputlog_loocv_summary.csv", index=False)
    runtime_minutes = (time.time() - started) / 60
    run_config = {
        "protocol": "final external baseline/confounding/ablation package",
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "seed_start": args.seed_start,
        "expert_trees": args.trees,
        "decision_threshold": 0.5,
        "paired_resamples": args.resamples,
        "models": [*BASELINES, "age_only_logistic", *TD_MODELS],
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "runtime_minutes": runtime_minutes,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(
        (ROOT / args.report).resolve(),
        summary,
        comparisons,
        loocv_summary,
        matches,
        runtime_minutes,
    )
    print(summary.to_string(index=False), flush=True)
    print(loocv_summary.to_string(index=False), flush=True)
    print(f"Completed in {runtime_minutes:.1f} minutes.", flush=True)


if __name__ == "__main__":
    main()
