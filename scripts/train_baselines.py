"""Leakage-controlled baseline evaluation for the UCI DARWIN dataset.

The script runs repeated nested stratified cross-validation. Every learned
preprocessing step (imputation, ANOVA feature selection, scaling) and every
hyperparameter decision is fitted using outer-training data only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.stats import wilcoxon
import sklearn
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
import xgboost


METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall_sensitivity",
    "specificity",
    "macro_f1",
    "roc_auc",
    "pr_auc",
]


@dataclass(frozen=True)
class RunConfig:
    data_path: str
    output_dir: str
    repeats: int
    outer_folds: int
    inner_folds: int
    seed_start: int
    models: tuple[str, ...]
    selection_metric: str = "roc_auc"
    decision_threshold: float = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/raw/darwin_original/DARWIN/DARWIN.csv",
        help="Path to the official DARWIN CSV.",
    )
    parser.add_argument("--output-dir", default="results/baselines")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic_regression", "svm_rbf", "random_forest", "xgboost"],
        choices=["logistic_regression", "svm_rbf", "random_forest", "xgboost"],
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    required = {"ID", "class"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame["ID"].duplicated().any():
        raise ValueError("Participant IDs are not unique.")
    if set(frame["class"].unique()) != {"H", "P"}:
        raise ValueError(f"Unexpected class labels: {sorted(frame['class'].unique())}")

    participant_ids = frame["ID"].astype(str).to_numpy()
    y = frame["class"].map({"H": 0, "P": 1}).to_numpy(dtype=int)
    X = frame.drop(columns=["ID", "class"])
    if X.shape != (174, 450):
        raise ValueError(f"Expected a 174 x 450 analytic matrix, found {X.shape}.")
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric predictors found: {non_numeric[:10]}")
    return X, y, participant_ids


def model_specs(seed: int) -> dict[str, tuple[Pipeline, dict[str, list[object]]]]:
    common = [
        ("imputer", SimpleImputer(strategy="median")),
        ("selector", SelectKBest(score_func=f_classif)),
        ("scaler", StandardScaler()),
    ]

    return {
        "logistic_regression": (
            Pipeline(common + [("model", LogisticRegression(max_iter=5000, random_state=seed))]),
            {"selector__k": [30, 60, 90], "model__C": [0.5, 1.0, 2.0]},
        ),
        "svm_rbf": (
            Pipeline(
                common
                + [
                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            gamma="scale",
                            probability=True,
                            random_state=seed,
                        ),
                    )
                ]
            ),
            {"selector__k": [30, 60, 90], "model__C": [1.0, 5.0]},
        ),
        "random_forest": (
            Pipeline(
                common
                + [
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300,
                            random_state=seed,
                            n_jobs=1,
                        ),
                    )
                ]
            ),
            {"selector__k": [30, 60, 90], "model__max_depth": [None, 12]},
        ),
        "xgboost": (
            Pipeline(
                common
                + [
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=300,
                            learning_rate=0.1,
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
            {"selector__k": [30, 60, 90], "model__max_depth": [4, 6]},
        ),
    }


def metric_row(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def t_interval(values: pd.Series) -> tuple[float, float]:
    array = values.to_numpy(dtype=float)
    mean = float(np.mean(array))
    if len(array) < 2:
        return math.nan, math.nan
    sem = stats.sem(array)
    if sem == 0:
        return mean, mean
    low, high = stats.t.interval(0.95, df=len(array) - 1, loc=mean, scale=sem)
    return float(low), float(high)


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p_values[idx]
        running = max(running, candidate)
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def build_summary(repetition_metrics: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for model, group in repetition_metrics.groupby("model", sort=False):
        record: dict[str, object] = {"model": model, "n_repetitions": len(group)}
        for metric in METRICS:
            low, high = t_interval(group[metric])
            record[f"{metric}_mean"] = group[metric].mean()
            record[f"{metric}_sd"] = group[metric].std(ddof=1)
            record[f"{metric}_ci95_low"] = low
            record[f"{metric}_ci95_high"] = high
        records.append(record)
    return pd.DataFrame(records)


def pairwise_auc(repetition_metrics: pd.DataFrame) -> pd.DataFrame:
    pivot = repetition_metrics.pivot(index="repetition", columns="model", values="roc_auc")
    models = pivot.columns.tolist()
    rows: list[dict[str, object]] = []
    raw_p: list[float] = []
    for i, model_a in enumerate(models):
        for model_b in models[i + 1 :]:
            difference = pivot[model_a] - pivot[model_b]
            try:
                statistic, p_value = wilcoxon(
                    pivot[model_a],
                    pivot[model_b],
                    alternative="two-sided",
                    zero_method="wilcox",
                )
            except ValueError:
                statistic, p_value = 0.0, 1.0
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "mean_auc_difference_a_minus_b": difference.mean(),
                    "wilcoxon_statistic": statistic,
                    "p_value_raw": p_value,
                }
            )
            raw_p.append(float(p_value))
    adjusted = holm_adjust(raw_p) if raw_p else []
    for row, value in zip(rows, adjusted):
        row["p_value_holm"] = value
        row["significant_holm_0_05"] = value < 0.05
    return pd.DataFrame(rows)


def feature_stability(selected_features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, group in selected_features.groupby("model", sort=False):
        sets = [
            set(fold_group["feature"].tolist())
            for _, fold_group in group.groupby(["repetition", "outer_fold"], sort=False)
        ]
        jaccards: list[float] = []
        for i, first in enumerate(sets):
            for second in sets[i + 1 :]:
                jaccards.append(len(first & second) / len(first | second))
        rows.append(
            {
                "model": model,
                "n_outer_models": len(sets),
                "mean_selected_features": group.groupby(["repetition", "outer_fold"]).size().mean(),
                "mean_pairwise_jaccard": np.mean(jaccards),
                "median_pairwise_jaccard": np.median(jaccards),
                "min_pairwise_jaccard": np.min(jaccards),
                "max_pairwise_jaccard": np.max(jaccards),
            }
        )
    return pd.DataFrame(rows)


def participant_reliability(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (model, participant_id), group in predictions.groupby(
        ["model", "participant_id"], sort=False
    ):
        errors = (group["y_true"] != group["y_pred"]).astype(int)
        rows.append(
            {
                "model": model,
                "participant_id": participant_id,
                "y_true": int(group["y_true"].iloc[0]),
                "n_repetitions": len(group),
                "error_count": int(errors.sum()),
                "error_rate": errors.mean(),
                "mean_probability_ad": group["y_score"].mean(),
                "sd_probability_ad": group["y_score"].std(ddof=1),
                "min_probability_ad": group["y_score"].min(),
                "max_probability_ad": group["y_score"].max(),
            }
        )
    return pd.DataFrame(rows)


def format_metric(summary_row: pd.Series, metric: str) -> str:
    return (
        f"{summary_row[f'{metric}_mean']:.3f} ± {summary_row[f'{metric}_sd']:.3f} "
        f"[{summary_row[f'{metric}_ci95_low']:.3f}, {summary_row[f'{metric}_ci95_high']:.3f}]"
    )


def write_report(
    output_path: Path,
    config: RunConfig,
    summary: pd.DataFrame,
    pairwise: pd.DataFrame,
    stability: pd.DataFrame,
    reliability: pd.DataFrame,
    elapsed_seconds: float,
) -> None:
    metric_labels = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "precision": "Precision",
        "recall_sensitivity": "Recall / sensitivity",
        "specificity": "Specificity",
        "macro_f1": "Macro-F1",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
    }
    lines = [
        "# AŞAMA 3 — Baseline Model Sonuçları",
        "",
        "## Durum",
        "",
        "Onaylanan Logistic Regression, SVM-RBF, Random Forest ve XGBoost modelleri leakage-kontrollü tekrarlı nested cross-validation ile değerlendirildi. Özgün model veya ablasyon uygulanmadı.",
        "",
        "## Protokol",
        "",
        f"- Veri: UCI DARWIN, 174 katılımcı, 450 predictor; ID modele verilmedi.",
        f"- Dış değerlendirme: {config.repeats} tekrar × {config.outer_folds} stratified fold.",
        f"- İç model seçimi: {config.inner_folds}-fold stratified CV; amaç ölçütü ROC-AUC.",
        "- Median imputation, ANOVA SelectKBest, scaling ve hiperparametre seçimi yalnız dış eğitim katında öğrenildi.",
        f"- Sınıf kararı için önceden belirlenmiş eşik: {config.decision_threshold:.2f}.",
        "- Aşağıdaki %95 aralıklar, on tekrarın fold-ortalaması üzerinden t-aralığıdır. Aynı 174 katılımcının tekrar kullanımından dolayı bağımsız dış-kohort güven aralığı değildir.",
        "",
        "## Ortalama performans",
        "",
        "| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | Sensitivity | Specificity | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.sort_values("roc_auc_mean", ascending=False).iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    format_metric(row, "roc_auc"),
                    format_metric(row, "accuracy"),
                    format_metric(row, "balanced_accuracy"),
                    format_metric(row, "macro_f1"),
                    format_metric(row, "recall_sensitivity"),
                    format_metric(row, "specificity"),
                    format_metric(row, "pr_auc"),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "Her hücre `ortalama ± SD [tekrar-ortalaması %95 t-aralığı]` biçimindedir.",
            "",
            "## ROC-AUC ikili karşılaştırmaları",
            "",
            "Wilcoxon testleri on tekrarın ROC-AUC fold-ortalamaları üzerinde yapıldı ve Holm düzeltmesi uygulandı.",
            "",
            "| Model A | Model B | Ortalama fark (A−B) | Ham p | Holm p | Anlamlı |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for _, row in pairwise.iterrows():
        lines.append(
            f"| {row['model_a']} | {row['model_b']} | "
            f"{row['mean_auc_difference_a_minus_b']:.4f} | {row['p_value_raw']:.4f} | "
            f"{row['p_value_holm']:.4f} | {'Evet' if row['significant_holm_0_05'] else 'Hayır'} |"
        )

    lines.extend(
        [
            "",
            "Bu testler aynı 174 katılımcının aynı dış bölmeleri üzerindeki tekrarlı sonuçlarını kullanır. Anlamlılık, bu yeniden örnekleme düzeni içindeki eşleşmiş performans farkını gösterir; bağımsız bir dış popülasyonda üstünlük kanıtı değildir.",
            "",
            "## Özellik seçimi kararlılığı",
            "",
            "Her dış eğitim modelinde seçilen ANOVA özellik kümeleri karşılaştırıldı. Jaccard 1.0 aynı küme, 0.0 tamamen ayrık kümeler anlamına gelir.",
            "",
            "| Model | Dış model sayısı | Ortalama seçilen özellik | Ortalama Jaccard | Medyan Jaccard | Min–maks |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in stability.iterrows():
        lines.append(
            f"| {row['model']} | {int(row['n_outer_models'])} | "
            f"{row['mean_selected_features']:.1f} | {row['mean_pairwise_jaccard']:.3f} | "
            f"{row['median_pairwise_jaccard']:.3f} | "
            f"{row['min_pairwise_jaccard']:.3f}–{row['max_pairwise_jaccard']:.3f} |"
        )

    reliability_summary = (
        reliability.assign(
            always_correct=lambda x: x["error_count"] == 0,
            majority_wrong=lambda x: x["error_rate"] >= 0.5,
            always_wrong=lambda x: x["error_count"] == x["n_repetitions"],
            unstable_probability=lambda x: x["sd_probability_ad"] >= 0.15,
        )
        .groupby("model", sort=False)
        .agg(
            always_correct=("always_correct", "sum"),
            majority_wrong=("majority_wrong", "sum"),
            always_wrong=("always_wrong", "sum"),
            unstable_probability=("unstable_probability", "sum"),
            mean_participant_error_rate=("error_rate", "mean"),
        )
        .reset_index()
    )
    lines.extend(
        [
            "",
            "## Katılımcı düzeyi tahmin güvenilirliği",
            "",
            "Her katılımcı on tekrarda birer kez held-out olarak tahmin edildi. `Olasılık kararsız` sayısı, AD olasılığının tekrarlar arası SD değeri en az 0.15 olan katılımcıları gösterir.",
            "",
            "| Model | 10/10 doğru | En az yarısında yanlış | 10/10 yanlış | Olasılık kararsız | Ortalama hata oranı |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in reliability_summary.iterrows():
        lines.append(
            f"| {row['model']} | {int(row['always_correct'])} | "
            f"{int(row['majority_wrong'])} | {int(row['always_wrong'])} | "
            f"{int(row['unstable_probability'])} | {row['mean_participant_error_rate']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Üretilen kayıtlar",
            "",
            "- `fold_metrics.csv`: 50 dış test katı × model ölçütleri ve seçilen hiperparametreler.",
            "- `repetition_metrics.csv`: her model için on tekrarın pooled OOF ölçütleri.",
            "- `predictions.csv`: katılımcı düzeyi held-out olasılıklar ve kararlar.",
            "- `summary.csv`: ortalama, SD ve tekrar-düzeyi %95 aralıklar.",
            "- `pairwise_auc.csv`: Holm-düzeltilmiş ikili ROC-AUC karşılaştırmaları.",
            "- `selected_features.csv` ve `feature_frequency.csv`: dış-kat özellik seçimleri ve seçim sıklıkları.",
            "- `feature_stability.csv`: dış-kat özellik kümelerinin Jaccard kararlılığı.",
            "- `participant_reliability.csv`: on held-out tahminde katılımcı düzeyi hata ve olasılık değişkenliği.",
            "- `run_config.json`: veri hash'i, ortam ve deney yapılandırması.",
            "",
            "## Sınırlar",
            "",
            "Sonuçlar aynı küçük kohortun tekrarlı yeniden örneklenmesine dayanır. Dış merkez doğrulaması, demografik değişkenler ve MCI/ayırıcı tanı sınıfları yoktur. Bulgular klinik tanı performansı olarak yorumlanmamalıdır.",
            "",
            f"Toplam çalışma süresi: {elapsed_seconds / 60:.1f} dakika.",
            "",
            "AŞAMA 3 burada sona erer; özgün model geliştirmeye geçmeden araştırmacı onayı gerekir.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = RunConfig(
        data_path=args.data,
        output_dir=args.output_dir,
        repeats=args.repeats,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        seed_start=args.seed_start,
        models=tuple(args.models),
    )
    data_path = Path(config.data_path).resolve()
    output_dir = Path(config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    timer = time.perf_counter()

    X, y, participant_ids = load_data(data_path)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    selected_feature_rows: list[dict[str, object]] = []

    for repetition in range(config.repeats):
        seed = config.seed_start + repetition
        outer_cv = StratifiedKFold(
            n_splits=config.outer_folds,
            shuffle=True,
            random_state=seed,
        )
        specs = model_specs(seed)
        for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
            inner_cv = StratifiedKFold(
                n_splits=config.inner_folds,
                shuffle=True,
                random_state=seed * 100 + fold,
            )
            for model_name in config.models:
                pipeline, grid = specs[model_name]
                search = GridSearchCV(
                    estimator=clone(pipeline),
                    param_grid=grid,
                    scoring=config.selection_metric,
                    cv=inner_cv,
                    n_jobs=-1,
                    refit=True,
                    return_train_score=False,
                )
                search.fit(X.iloc[train_idx], y[train_idx])
                y_score = search.predict_proba(X.iloc[test_idx])[:, 1]
                y_pred = (y_score >= config.decision_threshold).astype(int)
                selector = search.best_estimator_.named_steps["selector"]
                selected_names = X.columns[selector.get_support()].tolist()
                selected_scores = selector.scores_[selector.get_support()]
                for feature, score in zip(selected_names, selected_scores):
                    selected_feature_rows.append(
                        {
                            "model": model_name,
                            "repetition": repetition + 1,
                            "seed": seed,
                            "outer_fold": fold,
                            "feature": feature,
                            "anova_f_score_outer_train": float(score),
                        }
                    )
                metrics = metric_row(y[test_idx], y_score, config.decision_threshold)
                fold_rows.append(
                    {
                        "model": model_name,
                        "repetition": repetition + 1,
                        "seed": seed,
                        "outer_fold": fold,
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        "inner_best_roc_auc": search.best_score_,
                        "best_params": json.dumps(search.best_params_, sort_keys=True),
                        **metrics,
                    }
                )
                for local_idx, global_idx in enumerate(test_idx):
                    prediction_rows.append(
                        {
                            "model": model_name,
                            "repetition": repetition + 1,
                            "seed": seed,
                            "outer_fold": fold,
                            "participant_id": participant_ids[global_idx],
                            "y_true": int(y[global_idx]),
                            "y_score": float(y_score[local_idx]),
                            "y_pred": int(y_pred[local_idx]),
                        }
                    )
                print(
                    f"repeat={repetition + 1}/{config.repeats} fold={fold}/{config.outer_folds} "
                    f"model={model_name} auc={metrics['roc_auc']:.3f}",
                    flush=True,
                )

    fold_metrics = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)
    selected_features = pd.DataFrame(selected_feature_rows)

    repetition_rows: list[dict[str, object]] = []
    for (model, repetition), group in predictions.groupby(["model", "repetition"], sort=False):
        metrics = metric_row(
            group["y_true"].to_numpy(),
            group["y_score"].to_numpy(),
            config.decision_threshold,
        )
        repetition_rows.append({"model": model, "repetition": repetition, **metrics})
    repetition_metrics = pd.DataFrame(repetition_rows)
    summary = build_summary(repetition_metrics)
    pairwise = pairwise_auc(repetition_metrics)
    stability = feature_stability(selected_features)
    reliability = participant_reliability(predictions)
    feature_frequency = (
        selected_features.groupby(["model", "feature"], sort=False)
        .size()
        .rename("selection_count")
        .reset_index()
    )
    feature_frequency["selection_frequency"] = feature_frequency["selection_count"] / (
        config.repeats * config.outer_folds
    )

    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetition_metrics.to_csv(output_dir / "repetition_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    pairwise.to_csv(output_dir / "pairwise_auc.csv", index=False)
    selected_features.to_csv(output_dir / "selected_features.csv", index=False)
    feature_frequency.to_csv(output_dir / "feature_frequency.csv", index=False)
    stability.to_csv(output_dir / "feature_stability.csv", index=False)
    reliability.to_csv(output_dir / "participant_reliability.csv", index=False)

    elapsed = time.perf_counter() - timer
    finished = datetime.now(timezone.utc)
    run_record = {
        "config": {**asdict(config), "models": list(config.models)},
        "dataset": {
            "resolved_path": str(data_path),
            "sha256": sha256(data_path),
            "n_participants": int(len(y)),
            "n_predictors": int(X.shape[1]),
            "class_counts": {"H_0": int((y == 0).sum()), "P_1": int((y == 1).sum())},
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "timing": {
            "started_utc": started.isoformat(),
            "finished_utc": finished.isoformat(),
            "elapsed_seconds": elapsed,
        },
        "notes": [
            "ID was excluded from predictors.",
            "All learned preprocessing and hyperparameter selection were fitted inside outer training data.",
            "The reported t-intervals summarize ten repetition-level means and are not external-cohort population confidence intervals.",
        ],
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(
        Path("BASELINE_RESULTS.md").resolve(),
        config,
        summary,
        pairwise,
        stability,
        reliability,
        elapsed,
    )
    print(f"Completed in {elapsed / 60:.1f} minutes. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
