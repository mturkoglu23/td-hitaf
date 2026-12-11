"""TD-HiTAF: task-descriptor fusion with cross-fitted threshold selection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from train_adatask import expected_calibration_error, load_data, task_probability_matrices
from train_ca_hitaf import descriptor_columns, group_probability_matrices, select_fusion
from train_ca_hitaf_ablation import selected_features
from train_hitaf import mean_ci


MODEL_NAME = "td_hitaf"
METRICS = (
    "accuracy", "balanced_accuracy", "precision", "recall_sensitivity",
    "specificity", "macro_f1", "roc_auc", "pr_auc", "brier", "ece",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--ablation-predictions", default="results/ca_hitaf_ablation/predictions.csv")
    parser.add_argument("--output-dir", default="results/td_hitaf")
    parser.add_argument("--report", default="TD_HITAF_RESULTS.md")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--expert-trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def select_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    candidates = np.linspace(0.25, 0.75, 51)
    rows = []
    for threshold in candidates:
        value = balanced_accuracy_score(y, scores >= threshold)
        rows.append((float(value), -abs(float(threshold) - 0.5), float(threshold)))
    best = max(rows)
    return best[2], best[0]


def prediction_metrics(y: np.ndarray, scores: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall_sensitivity": float(recall_score(y, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "ece": float(expected_calibration_error(y, scores)),
    }


def repetition_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, repetition), group in predictions.groupby(["model", "repetition"], sort=False):
        rows.append(
            {
                "model": model,
                "repetition": repetition,
                **prediction_metrics(
                    group["y_true"].to_numpy(dtype=int),
                    group["y_score"].to_numpy(dtype=float),
                    group["y_pred"].to_numpy(dtype=int),
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize(repetitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in repetitions.groupby("model", sort=False):
        row: dict[str, object] = {"model": model, "n_repetitions": len(group)}
        for metric in METRICS:
            mean, sd, low, high = mean_ci(group[metric].to_numpy(dtype=float))
            row.update(
                {f"{metric}_mean": mean, f"{metric}_sd": sd,
                 f"{metric}_ci95_low": low, f"{metric}_ci95_high": high}
            )
        rows.append(row)
    return pd.DataFrame(rows)


def locked_comparator(path: Path, repeats: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[(frame["model"] == "no_global") & (frame["repetition"] <= repeats)].copy()
    frame["model"] = "no_global_fixed_locked"
    return frame[["model", "repetition", "seed", "outer_fold", "participant_id", "y_true", "y_score", "y_pred"]]


def write_report(
    path: Path, summary: pd.DataFrame, repetitions: pd.DataFrame,
    folds: pd.DataFrame, runtime: float,
) -> None:
    indexed = summary.set_index("model")
    current = indexed.loc[MODEL_NAME]
    locked = indexed.loc["no_global_fixed_locked"]
    pivot = repetitions.pivot(index="repetition", columns="model")
    ba_diff = pivot["balanced_accuracy"][MODEL_NAME] - pivot["balanced_accuracy"]["no_global_fixed_locked"]
    diff_mean, diff_sd, diff_low, diff_high = mean_ci(ba_diff.to_numpy())
    lines = [
        "# TD-HiTAF v2 Sonuçları", "", "## Ana performans", "",
        "| Model | Accuracy | Balanced accuracy | ROC-AUC | PR-AUC | Sensitivity | Specificity | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model']} | {row['accuracy_mean']:.3f} | {row['balanced_accuracy_mean']:.3f} | "
            f"{row['roc_auc_mean']:.3f} | {row['pr_auc_mean']:.3f} | "
            f"{row['recall_sensitivity_mean']:.3f} | {row['specificity_mean']:.3f} | {row['brier_mean']:.3f} |"
        )
    lines.extend(
        [
            "", "## Kilitli başarı kararı", "",
            f"TD-HiTAF − sabit eşikli no_global balanced accuracy farkı: **{diff_mean:+.4f} ± {diff_sd:.4f}**, "
            f"%95 tekrar-aralığı **[{diff_low:+.4f}, {diff_high:+.4f}]**.", "",
            f"- Balanced accuracy > 0.919068: **{'Evet' if current['balanced_accuracy_mean'] > 0.919068 else 'Hayır'}**.",
            f"- Accuracy > 0.918966: **{'Evet' if current['accuracy_mean'] > 0.918966 else 'Hayır'}**.",
            f"- ROC-AUC ≥ 0.975085: **{'Evet' if current['roc_auc_mean'] >= 0.975085 else 'Hayır'}**.",
            f"- Ortalama BA farkı pozitif: **{'Evet' if diff_mean > 0 else 'Hayır'}**.", "",
            "## Eşik davranışı", "",
            f"Dış katlarda öğrenilen eşiklerin ortalaması **{folds['threshold'].mean():.3f}**, "
            f"standart sapması **{folds['threshold'].std(ddof=1):.3f}**, aralığı "
            f"**{folds['threshold'].min():.2f}–{folds['threshold'].max():.2f}** olmuştur.", "",
            "Eşikler yalnız outer-training cross-fitted tahminlerinden öğrenilmiştir. Outer-test etiketleri eşik veya model seçiminde kullanılmamıştır.", "",
            "## Sınır", "",
            "Mimari önceki ablasyonun dış sonuçları görüldükten sonra seçildiği için bu çalışma bağımsız doğrulama değildir; aynı DARWIN kohortu üzerindeki keşifsel v2 sonucudur.", "",
            f"Toplam çalışma süresi: {runtime:.1f} dakika.", "",
            "TD-HiTAF deneyi burada tamamlanmıştır; sonuç görülerek ek eşik veya model denenmemiştir.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, y, participant_ids, task_columns = load_data(Path(args.data).resolve())
    descriptors = descriptor_columns(frame)
    X = frame.drop(columns=["ID", "class"])
    prediction_rows = []
    fold_rows = []

    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=seed)
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):
            fold_seed = seed * 100 + outer_fold
            task_oof, task_test = task_probability_matrices(
                frame, y, train_idx, test_idx, task_columns, args.inner_folds,
                fold_seed + 30000, args.expert_trees, args.jobs,
            )
            descriptor_oof, descriptor_test = group_probability_matrices(
                frame, y, train_idx, test_idx, descriptors, args.inner_folds,
                fold_seed + 60000, args.expert_trees, args.jobs,
            )
            # Dummy global arrays are ignored by the no_global feature constructor.
            dummy_train = np.empty((len(train_idx), 0))
            dummy_test = np.empty((len(test_idx), 0))
            train_features = selected_features("no_global", dummy_train, task_oof, descriptor_oof)
            test_features = selected_features("no_global", dummy_test, task_test, descriptor_test)
            fusion, params, inner_auc = select_fusion(
                train_features, y[train_idx], args.inner_folds, fold_seed, args.jobs
            )
            threshold_cv = StratifiedKFold(
                n_splits=args.inner_folds, shuffle=True, random_state=fold_seed + 9000
            )
            threshold_scores = cross_val_predict(
                clone(fusion), train_features, y[train_idx], cv=threshold_cv,
                method="predict_proba", n_jobs=args.jobs,
            )[:, 1]
            threshold, threshold_ba = select_threshold(y[train_idx], threshold_scores)
            scores = np.clip(fusion.predict_proba(test_features)[:, 1], 1e-5, 1 - 1e-5)
            predicted = (scores >= threshold).astype(int)
            fold_metric = prediction_metrics(y[test_idx], scores, predicted)
            fold_rows.append(
                {
                    "model": MODEL_NAME, "repetition": repetition, "seed": seed,
                    "outer_fold": outer_fold, "threshold": threshold,
                    "threshold_oof_balanced_accuracy": threshold_ba,
                    "fusion_params": json.dumps(params, sort_keys=True),
                    "fusion_inner_auc": inner_auc, **fold_metric,
                }
            )
            for local, global_index in enumerate(test_idx):
                prediction_rows.append(
                    {
                        "model": MODEL_NAME, "repetition": repetition, "seed": seed,
                        "outer_fold": outer_fold, "participant_id": participant_ids[global_index],
                        "y_true": int(y[global_index]), "y_score": float(scores[local]),
                        "threshold": threshold, "y_pred": int(predicted[local]),
                    }
                )
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                f"threshold={threshold:.2f} inner_ba={threshold_ba:.3f} "
                f"test_ba={fold_metric['balanced_accuracy']:.3f}", flush=True,
            )

    current = pd.DataFrame(prediction_rows)
    comparator = locked_comparator(Path(args.ablation_predictions).resolve(), args.repeats)
    predictions = pd.concat([current, comparator], ignore_index=True, sort=False)
    folds = pd.DataFrame(fold_rows)
    repetitions = repetition_table(predictions)
    summary = summarize(repetitions)
    runtime = (time.time() - started) / 60
    current.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    config = {
        "model": MODEL_NAME, "repeats": args.repeats, "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds, "seed_start": args.seed_start,
        "expert_trees": args.expert_trees, "threshold_candidates": [0.25, 0.75, 0.01],
        "threshold_metric": "balanced_accuracy", "runtime_minutes": runtime,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(Path(args.report).resolve(), summary, repetitions, folds, runtime)
    print(f"Completed in {runtime:.1f} minutes. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()

