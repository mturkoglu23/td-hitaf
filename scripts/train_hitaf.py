"""HiTAF-AD: hierarchical task-aware fusion for UCI DARWIN.

Four global tabular models and 25 task-specific models produce outer-training
OOF probabilities. A regularized fusion/gating model is selected and fitted
using only those OOF probabilities, then evaluated once on the outer test fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_adatask import expected_calibration_error, load_data, task_probability_matrices
from train_baselines import model_specs


GLOBAL_MODELS = ("logistic_regression", "svm_rbf", "random_forest", "xgboost")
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
    "ece",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--baseline-predictions", default="results/baselines/predictions.csv")
    parser.add_argument("--output-dir", default="results/hitaf")
    parser.add_argument("--report", default="HITAF_RESULTS.md")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--task-trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def global_probabilities(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    inner_folds: int,
    seed: int,
    jobs: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y[train_idx]
    inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 1000)
    specs = model_specs(seed)
    oof_columns = []
    test_columns = []
    best_params: dict[str, object] = {}
    for name in GLOBAL_MODELS:
        estimator, grid = specs[name]
        search = GridSearchCV(
            estimator,
            grid,
            scoring="roc_auc",
            cv=inner,
            n_jobs=jobs,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        best = clone(search.best_estimator_)
        oof = cross_val_predict(
            best,
            X_train,
            y_train,
            cv=inner,
            method="predict_proba",
            n_jobs=jobs,
        )[:, 1]
        test = search.best_estimator_.predict_proba(X_test)[:, 1]
        oof_columns.append(oof)
        test_columns.append(test)
        best_params[name] = search.best_params_
    return (
        np.clip(np.column_stack(oof_columns), 1e-5, 1 - 1e-5),
        np.clip(np.column_stack(test_columns), 1e-5, 1 - 1e-5),
        best_params,
    )


def logit(probabilities: np.ndarray) -> np.ndarray:
    values = np.clip(probabilities, 1e-5, 1 - 1e-5)
    return np.log(values / (1 - values))


def fusion_features(global_p: np.ndarray, task_p: np.ndarray) -> np.ndarray:
    global_mean = global_p.mean(axis=1)
    global_std = global_p.std(axis=1)
    global_range = global_p.max(axis=1) - global_p.min(axis=1)
    global_margin = np.abs(global_mean - 0.5)
    task_mean = task_p.mean(axis=1)
    task_std = task_p.std(axis=1)
    task_range = task_p.max(axis=1) - task_p.min(axis=1)
    task_vote = (task_p >= 0.5).mean(axis=1)
    task_margin = np.abs(task_mean - 0.5)
    branch_gap = np.abs(global_mean - task_mean)
    rf_task_gap = np.abs(global_p[:, 2] - task_mean)
    summaries = np.column_stack(
        [
            global_mean,
            global_std,
            global_range,
            global_margin,
            task_mean,
            task_std,
            task_range,
            task_vote,
            task_margin,
            branch_gap,
            rf_task_gap,
        ]
    )
    return np.column_stack([logit(global_p), logit(task_p), summaries])


def select_fusion_model(
    features: np.ndarray,
    y: np.ndarray,
    inner_folds: int,
    seed: int,
    jobs: int,
) -> tuple[object, str, dict[str, object], float, dict[str, float]]:
    cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 2000)
    logistic = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    max_iter=10000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    logistic_grid = {
        "model__C": [0.03, 0.1, 0.3, 1.0],
        "model__l1_ratio": [0.0, 0.25, 0.5, 0.75],
    }
    hist = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=150,
                    l2_regularization=2.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    hist_grid = {
        "model__max_depth": [1, 2],
        "model__min_samples_leaf": [10, 20],
    }
    candidates = {"elastic_net_logistic": (logistic, logistic_grid), "hist_gradient_gate": (hist, hist_grid)}
    fitted = {}
    scores = {}
    for name, (model, grid) in candidates.items():
        search = GridSearchCV(
            model,
            grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=jobs,
            refit=True,
            error_score="raise",
        )
        search.fit(features, y)
        fitted[name] = search
        scores[name] = float(search.best_score_)
    selected_name = max(scores, key=scores.get)
    selected = fitted[selected_name]
    return selected.best_estimator_, selected_name, selected.best_params_, scores[selected_name], scores


def metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    predictions = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(y, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "ece": float(expected_calibration_error(y, scores)),
    }


def mean_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = (
        float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values)))
        if len(values) > 1
        else 0.0
    )
    return mean, sd, mean - half, mean + half


def repetition_table(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for repetition, group in predictions.groupby("repetition"):
        rows.append(
            {
                "model": model,
                "repetition": repetition,
                **metrics(group["y_true"].to_numpy(dtype=int), group["y_score"].to_numpy(dtype=float)),
            }
        )
    return pd.DataFrame(rows)


def baseline_repetitions(path: Path, repeats: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[(frame["model"] == "random_forest") & (frame["repetition"] <= repeats)]
    return repetition_table(frame, "random_forest_25task")


def summarize(repetitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in repetitions.groupby("model", sort=False):
        row: dict[str, object] = {"model": model, "n_repetitions": len(group)}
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


def write_report(
    path: Path,
    summary: pd.DataFrame,
    repetitions: pd.DataFrame,
    folds: pd.DataFrame,
    runtime: float,
) -> None:
    hitaf = summary[summary["model"] == "hitaf_ad"].iloc[0]
    baseline = summary[summary["model"] == "random_forest_25task"].iloc[0]
    paired = repetitions.pivot(index="repetition", columns="model", values="roc_auc")
    diff = paired["hitaf_ad"] - paired["random_forest_25task"]
    diff_mean, diff_sd, diff_low, diff_high = mean_ci(diff.to_numpy())
    mean_win = diff_mean > 0
    strict_win = diff_low > 0
    model_counts = folds["fusion_model"].value_counts()
    lines = [
        "# AŞAMA 5 — HiTAF-AD Sonuçları",
        "",
        "## Kilitlenmiş yöntem",
        "",
        "HiTAF-AD; dört global tabular model, 25 görev-düzeyi Random Forest ve OOF tabanlı reliability/fusion katmanından oluşur. Bütün seçimler dış eğitim katında yapılmış, dış test sonucu görülerek mimari değiştirilmemiştir.",
        "",
        "## Ana performans",
        "",
        "| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | Sensitivity | Specificity | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model']} | {row['roc_auc_mean']:.3f} [{row['roc_auc_ci95_low']:.3f}, {row['roc_auc_ci95_high']:.3f}] | "
            f"{row['accuracy_mean']:.3f} | {row['balanced_accuracy_mean']:.3f} | {row['macro_f1_mean']:.3f} | "
            f"{row['recall_sensitivity_mean']:.3f} | {row['specificity_mean']:.3f} | {row['pr_auc_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Baseline üstünlük testi",
            "",
            f"HiTAF-AD − Random Forest tekrar-düzeyi ROC-AUC farkı: **{diff_mean:+.4f} ± {diff_sd:.4f}**, %95 t-aralığı **[{diff_low:+.4f}, {diff_high:+.4f}]**.",
            "",
            f"- Ortalama ROC-AUC baseline'ı geçti: **{'Evet' if mean_win else 'Hayır'}**.",
            f"- Fark aralığının alt sınırı sıfırın üzerinde: **{'Evet' if strict_win else 'Hayır'}**.",
            f"- Accuracy ≥ 0.90: **{'Evet' if hitaf['accuracy_mean'] >= 0.90 else 'Hayır'}**.",
            f"- Balanced accuracy ≥ 0.90: **{'Evet' if hitaf['balanced_accuracy_mean'] >= 0.90 else 'Hayır'}**.",
            "",
            "Bu aralıklar aynı 174 katılımcının tekrarlarından türetilmiştir; bağımsız dış-kohort güven aralığı veya klinik üstünlük kanıtı değildir.",
            "",
            "## Fusion seçimi",
            "",
            "| Fusion ailesi | Seçildiği dış kat |",
            "|---|---:|",
        ]
    )
    for name, count in model_counts.items():
        lines.append(f"| {name} | {count} |")
    lines.extend(
        [
            "",
            "## Karar",
            "",
            (
                "HiTAF-AD kilitlenmiş birincil ROC-AUC hedefini karşıladı. Bununla birlikte nihai yayın iddiası için dış doğrulama ve çalışma-düzeyi yeniden kullanım yanlılığı tartışılmalıdır."
                if mean_win
                else "HiTAF-AD kilitlenmiş birincil ROC-AUC hedefini karşılamadı; sonuç başarısız deney olarak korunmalıdır."
            ),
            "",
            "Bu model, baseline ve AdaTask sonuçları görüldükten sonra aynı DARWIN kohortu üzerinde geliştirilmiştir. Nested CV dış-test sızıntısını önlese de veri kümesinin çalışma boyunca tekrar kullanılması yöntem-geliştirme düzeyinde iyimserlik oluşturabilir.",
            "",
            "## Özgünlük denetimi",
            "",
            "Odaklı tarama, DARWIN üzerinde task-aware stacking ve multi-level fusion yaklaşımlarının daha önce yayımlandığını göstermiştir (Saha ve ark., DOI 10.1007/s13369-025-10702-z; Yao ve ark., DOI 10.1016/j.inffus.2025.104112; Rehman ve Mitra, DOI 10.3390/info16030249). Bu nedenle yalnız görev farkındalığı veya fusion kullanılması algoritmik yenilik olarak sunulamaz.",
            "",
            "HiTAF-AD'nin olası ayırt edici bileşimi; 25 ayrı görev-olasılık uzmanını dört global modelle, explicit disagreement/reliability özetleri ve 10×5/3 leakage-kontrollü OOF fusion üzerinden birleştirmesidir. Tam yöntem karşılaştırması tamamlanana kadar güvenli tanım `özgünlük adayı integratif yöntem`dir; `ilk` veya `tamamen yeni` iddiası kullanılmamalıdır.",
            "",
            "## Sınırlar",
            "",
            "- Tek, küçük ve retrospektif kohort; dış merkez doğrulaması yoktur.",
            "- Demografik değişkenler ve ayırıcı tanı sınıfları yoktur.",
            "- Görev yönergeleri ve ham sinyaller resmî UCI paketinde bulunmamaktadır.",
            "- Klinik erken tanı veya genellenebilir tarama performansı iddia edilemez.",
            "",
            f"Toplam çalışma süresi: {runtime:.1f} dakika.",
            "",
            "HiTAF-AD ana deney burada tamamlanır; sonuç görülerek yeni ayar denemek için ayrıca onay gerekir.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    data_path = Path(args.data).resolve()
    baseline_path = Path(args.baseline_predictions).resolve()
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame, y, participant_ids, task_columns = load_data(data_path)
    X = frame.drop(columns=["ID", "class"])
    prediction_rows = []
    fold_rows = []

    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=seed)
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):
            fold_seed = seed * 100 + outer_fold
            global_oof, global_test, global_params = global_probabilities(
                X, y, train_idx, test_idx, args.inner_folds, fold_seed, args.jobs
            )
            task_oof, task_test = task_probability_matrices(
                frame,
                y,
                train_idx,
                test_idx,
                task_columns,
                args.inner_folds,
                fold_seed + 30000,
                args.task_trees,
                args.jobs,
            )
            train_features = fusion_features(global_oof, task_oof)
            test_features = fusion_features(global_test, task_test)
            fusion, fusion_name, fusion_params, inner_auc, candidate_scores = select_fusion_model(
                train_features, y[train_idx], args.inner_folds, fold_seed, args.jobs
            )
            scores = np.clip(fusion.predict_proba(test_features)[:, 1], 1e-5, 1 - 1e-5)
            fold_metric = metrics(y[test_idx], scores)
            fold_rows.append(
                {
                    "model": "hitaf_ad",
                    "repetition": repetition,
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "fusion_model": fusion_name,
                    "fusion_params": json.dumps(fusion_params, sort_keys=True),
                    "fusion_inner_auc": inner_auc,
                    "fusion_candidate_scores": json.dumps(candidate_scores, sort_keys=True),
                    "global_params": json.dumps(global_params, sort_keys=True),
                    **fold_metric,
                }
            )
            for local, global_index in enumerate(test_idx):
                prediction_rows.append(
                    {
                        "model": "hitaf_ad",
                        "repetition": repetition,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "participant_id": participant_ids[global_index],
                        "y_true": int(y[global_index]),
                        "y_score": float(scores[local]),
                        "y_pred": int(scores[local] >= 0.5),
                        "fusion_model": fusion_name,
                        "global_lr": float(global_test[local, 0]),
                        "global_svm": float(global_test[local, 1]),
                        "global_rf": float(global_test[local, 2]),
                        "global_xgb": float(global_test[local, 3]),
                        "task_mean": float(task_test[local].mean()),
                        "task_std": float(task_test[local].std()),
                    }
                )
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                f"fusion={fusion_name} inner_auc={inner_auc:.3f} test_auc={fold_metric['roc_auc']:.3f}",
                flush=True,
            )

    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)
    hitaf_repetitions = repetition_table(predictions, "hitaf_ad")
    baseline = baseline_repetitions(baseline_path, args.repeats)
    repetitions = pd.concat([hitaf_repetitions, baseline], ignore_index=True)
    summary = summarize(repetitions)
    paired = repetitions.pivot(index="repetition", columns="model", values="roc_auc").reset_index()
    paired["hitaf_minus_random_forest"] = paired["hitaf_ad"] - paired["random_forest_25task"]

    runtime = (time.time() - started) / 60
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_auc_difference.csv", index=False)
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_path": str(data_path),
        "data_sha256": sha256(data_path),
        "baseline_predictions": str(baseline_path),
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "seed_start": args.seed_start,
        "global_models": GLOBAL_MODELS,
        "task_model": "RandomForestClassifier",
        "task_trees": args.task_trees,
        "fusion_candidates": ["elastic_net_logistic", "hist_gradient_gate"],
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "runtime_minutes": runtime,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(report_path, summary, repetitions, folds, runtime)
    print(f"Completed in {runtime:.1f} minutes. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
