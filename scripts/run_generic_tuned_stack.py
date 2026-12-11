"""Leakage-controlled heterogeneous stacking comparator on the DARWIN outer splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from train_adatask import load_data
from train_baselines import model_specs
from train_ca_hitaf import select_fusion
from train_hitaf import GLOBAL_MODELS, metrics, repetition_table, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--output-dir", default="results/generic_tuned_stack")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--meta-folds", type=int, default=3)
    parser.add_argument("--tuning-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def tuned_oof_probabilities(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    meta_folds: int,
    tuning_folds: int,
    seed: int,
    jobs: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Generate fully cross-fitted base probabilities and tuned outer-test probabilities."""
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y[train_idx]
    meta_cv = StratifiedKFold(n_splits=meta_folds, shuffle=True, random_state=seed + 1000)
    oof_columns: list[np.ndarray] = []
    test_columns: list[np.ndarray] = []
    selected: dict[str, object] = {}

    for model_position, model_name in enumerate(GLOBAL_MODELS, 1):
        oof = np.zeros(len(train_idx), dtype=float)
        for meta_fold, (fit_local, val_local) in enumerate(meta_cv.split(X_train, y_train), 1):
            local_seed = seed + model_position * 10000 + meta_fold * 100
            estimator, grid = model_specs(local_seed)[model_name]
            tuning_cv = StratifiedKFold(
                n_splits=tuning_folds, shuffle=True, random_state=local_seed + 17
            )
            search = GridSearchCV(
                clone(estimator), grid, scoring="roc_auc", cv=tuning_cv,
                n_jobs=jobs, refit=True, error_score="raise",
            )
            search.fit(X_train.iloc[fit_local], y_train[fit_local])
            oof[val_local] = search.predict_proba(X_train.iloc[val_local])[:, 1]

        full_seed = seed + model_position * 10000 + 9000
        estimator, grid = model_specs(full_seed)[model_name]
        full_cv = StratifiedKFold(
            n_splits=tuning_folds, shuffle=True, random_state=full_seed + 17
        )
        full_search = GridSearchCV(
            clone(estimator), grid, scoring="roc_auc", cv=full_cv,
            n_jobs=jobs, refit=True, error_score="raise",
        )
        full_search.fit(X_train, y_train)
        oof_columns.append(oof)
        test_columns.append(full_search.predict_proba(X_test)[:, 1])
        selected[model_name] = full_search.best_params_

    return (
        np.clip(np.column_stack(oof_columns), 1e-5, 1 - 1e-5),
        np.clip(np.column_stack(test_columns), 1e-5, 1 - 1e-5),
        selected,
    )


def family_features(probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(probabilities, 1e-5, 1 - 1e-5)
    return np.column_stack(
        [
            np.log(p / (1 - p)),
            probabilities.mean(axis=1),
            probabilities.std(axis=1),
            probabilities.max(axis=1) - probabilities.min(axis=1),
            (probabilities >= 0.5).mean(axis=1),
            np.abs(probabilities.mean(axis=1) - 0.5),
        ]
    )


def main() -> None:
    args = parse_args()
    started = time.time()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, y, participant_ids, _ = load_data(Path(args.data).resolve())
    X = frame.drop(columns=["ID", "class"])
    prediction_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []

    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(
            n_splits=args.outer_folds, shuffle=True, random_state=seed
        )
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):
            fold_seed = seed * 100 + outer_fold
            base_oof, base_test, base_params = tuned_oof_probabilities(
                X, y, train_idx, test_idx, args.meta_folds, args.tuning_folds,
                fold_seed, args.jobs,
            )
            train_features = family_features(base_oof)
            test_features = family_features(base_test)
            fusion, fusion_params, inner_auc = select_fusion(
                train_features, y[train_idx], args.meta_folds, fold_seed, args.jobs
            )
            scores = np.clip(fusion.predict_proba(test_features)[:, 1], 1e-5, 1 - 1e-5)
            fold_metric = metrics(y[test_idx], scores)
            fold_rows.append(
                {
                    "model": "generic_tuned_stack", "repetition": repetition,
                    "seed": seed, "outer_fold": outer_fold,
                    "base_params": json.dumps(base_params, sort_keys=True),
                    "fusion_params": json.dumps(fusion_params, sort_keys=True),
                    "fusion_inner_auc": inner_auc, **fold_metric,
                }
            )
            for local, global_index in enumerate(test_idx):
                prediction_rows.append(
                    {
                        "model": "generic_tuned_stack", "repetition": repetition,
                        "seed": seed, "outer_fold": outer_fold,
                        "participant_id": participant_ids[global_index],
                        "y_true": int(y[global_index]), "y_score": float(scores[local]),
                        "y_pred": int(scores[local] >= 0.5),
                    }
                )
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                f"auc={fold_metric['roc_auc']:.3f}", flush=True,
            )

    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)
    repetitions = repetition_table(predictions, "generic_tuned_stack")
    summary = summarize(repetitions)
    runtime = (time.time() - started) / 60
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    config = vars(args) | {"runtime_minutes": runtime, "decision_threshold": 0.5}
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Completed in {runtime:.1f} minutes. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
