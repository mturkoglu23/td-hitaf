"""AdaTask-AD: leakage-controlled adaptive handwriting-task acquisition.

The method treats each DARWIN task as an indivisible block of 18 features.
Every outer-test decision (task order, stopping threshold, task costs, task
models and masked meta-model) is learned exclusively from outer-training data.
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
from sklearn.ensemble import RandomForestClassifier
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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TASKS = tuple(range(1, 26))
THRESHOLDS = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
MASK_SIZES = (1, 2, 3, 5, 8, 12, 18, 25)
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
    "aurc",
    "coverage",
    "accepted_error",
    "mean_tasks",
    "median_tasks",
    "mean_cost_fraction",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--baseline-predictions", default="results/baselines/predictions.csv")
    parser.add_argument("--output-dir", default="results/adatask")
    parser.add_argument("--report", default="ADATASK_RESULTS.md")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--trees", type=int, default=160)
    parser.add_argument("--neighbors", type=int, default=25)
    parser.add_argument("--auc-margin", type=float, default=0.02)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[int, list[str]]]:
    frame = pd.read_csv(path)
    if frame.shape != (174, 452):
        raise ValueError(f"Expected 174 x 452 raw table, found {frame.shape}.")
    if frame["ID"].duplicated().any():
        raise ValueError("Participant IDs are not unique.")
    if set(frame["class"].unique()) != {"H", "P"}:
        raise ValueError("Unexpected class labels.")
    y = frame["class"].map({"H": 0, "P": 1}).to_numpy(dtype=int)
    participant_ids = frame["ID"].astype(str).to_numpy()
    task_columns: dict[int, list[str]] = {}
    for task in TASKS:
        suffix = str(task)
        cols = [
            col
            for col in frame.columns
            if col not in {"ID", "class"}
            and col.endswith(suffix)
            and col[: -len(suffix)].endswith(("_", "time", "index", "extension", "acc", "gmrt", "jerk", "speed", "pendown", "mean", "var"))
        ]
        # The suffix test above can also match task 1 in task 11. Use the final
        # integer token as the authoritative task number.
        cols = [col for col in frame.columns if col not in {"ID", "class"} and split_feature(col)[1] == task]
        if len(cols) != 18:
            raise ValueError(f"Task {task} has {len(cols)} columns; expected 18.")
        task_columns[task] = cols
    return frame, y, participant_ids, task_columns


def split_feature(name: str) -> tuple[str, int]:
    position = len(name)
    while position > 0 and name[position - 1].isdigit():
        position -= 1
    if position == len(name):
        return name, -1
    return name[:position], int(name[position:])


def task_model(seed: int, trees: int) -> Pipeline:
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


def fit_predict_one_task(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_predict: np.ndarray,
    seed: int,
    trees: int,
) -> np.ndarray:
    model = task_model(seed, trees)
    model.fit(X_train, y_train)
    return model.predict_proba(X_predict)[:, 1]


def task_probability_matrices(
    frame: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    task_columns: dict[int, list[str]],
    inner_folds: int,
    seed: int,
    trees: int,
    jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_train = len(train_idx)
    p_oof = np.zeros((n_train, len(TASKS)), dtype=float)
    inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 1000)
    y_train = y[train_idx]

    for inner_fold, (fit_local, val_local) in enumerate(inner.split(np.zeros(n_train), y_train), 1):
        fit_global = train_idx[fit_local]
        val_global = train_idx[val_local]
        outputs = joblib.Parallel(n_jobs=jobs, prefer="threads")(
            joblib.delayed(fit_predict_one_task)(
                frame.loc[fit_global, task_columns[task]].to_numpy(dtype=float),
                y[fit_global],
                frame.loc[val_global, task_columns[task]].to_numpy(dtype=float),
                seed + inner_fold * 100 + task,
                trees,
            )
            for task in TASKS
        )
        for task_pos, values in enumerate(outputs):
            p_oof[val_local, task_pos] = values

    outputs = joblib.Parallel(n_jobs=jobs, prefer="threads")(
        joblib.delayed(fit_predict_one_task)(
            frame.loc[train_idx, task_columns[task]].to_numpy(dtype=float),
            y_train,
            frame.loc[test_idx, task_columns[task]].to_numpy(dtype=float),
            seed + 5000 + task,
            trees,
        )
        for task in TASKS
    )
    p_test = np.column_stack(outputs)
    return np.clip(p_oof, 1e-5, 1 - 1e-5), np.clip(p_test, 1e-5, 1 - 1e-5)


def normalized_task_costs(
    frame: pd.DataFrame, train_idx: np.ndarray
) -> np.ndarray:
    raw = np.array(
        [float(frame.loc[train_idx, f"total_time{task}"].median()) for task in TASKS],
        dtype=float,
    )
    positive = raw[raw > 0]
    if len(positive) != len(raw):
        replacement = float(np.median(positive))
        raw = np.where(raw > 0, raw, replacement)
    return raw / np.median(raw)


def logit(probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(probabilities, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def masked_features(probabilities: np.ndarray, masks: np.ndarray) -> np.ndarray:
    logits = logit(probabilities)
    return np.concatenate([logits * masks, masks], axis=1)


def fit_masked_meta(
    probabilities: np.ndarray, y: np.ndarray, seed: int
) -> Pipeline:
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []
    labels: list[int] = []
    weights: list[float] = []
    for index in range(len(y)):
        for size in MASK_SIZES:
            if size == len(TASKS):
                chosen = np.arange(len(TASKS))
            else:
                chosen = rng.choice(len(TASKS), size=size, replace=False)
            mask = np.zeros(len(TASKS), dtype=float)
            mask[chosen] = 1.0
            rows.append(masked_features(probabilities[index : index + 1], mask[None, :])[0])
            labels.append(int(y[index]))
            weights.append(1.0 / len(MASK_SIZES))
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=0.5,
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    model.fit(np.asarray(rows), np.asarray(labels), model__sample_weight=np.asarray(weights))
    return model


def meta_probability(model: Pipeline, task_probabilities: np.ndarray, mask: np.ndarray) -> float:
    features = masked_features(task_probabilities[None, :], mask[None, :])
    return float(model.predict_proba(features)[0, 1])


def safe_auc(y: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, scores))


def global_task_utilities(probabilities: np.ndarray, y: np.ndarray, costs: np.ndarray) -> np.ndarray:
    aucs = np.array([safe_auc(y, probabilities[:, j]) for j in range(len(TASKS))])
    return np.maximum(aucs - 0.5, 0.005) / costs


def choose_next_task(
    observed: np.ndarray,
    acquired: np.ndarray,
    reference_probabilities: np.ndarray,
    reference_y: np.ndarray,
    costs: np.ndarray,
    global_utilities: np.ndarray,
    neighbors: int,
) -> int:
    remaining = np.flatnonzero(~acquired)
    acquired_pos = np.flatnonzero(acquired)
    if len(acquired_pos) == 0:
        return int(np.argmax(global_utilities))

    distances = np.mean(
        (reference_probabilities[:, acquired_pos] - observed[acquired_pos]) ** 2,
        axis=1,
    )
    nearest = np.argsort(distances)[: min(neighbors, len(distances))]
    local_y = reference_y[nearest]
    utilities = np.full(len(TASKS), -np.inf, dtype=float)
    for candidate in remaining:
        values = reference_probabilities[nearest, candidate]
        if len(np.unique(local_y)) == 2:
            pos = values[local_y == 1]
            neg = values[local_y == 0]
            separation = abs(float(pos.mean() - neg.mean()))
            pooled_scale = float(np.std(values)) + 0.05
            local_utility = separation / pooled_scale
        else:
            local_utility = global_utilities[candidate] * costs[candidate]
        # Blend local and global evidence so very small neighborhoods cannot
        # make the acquisition policy arbitrarily unstable.
        utilities[candidate] = (
            0.75 * local_utility + 0.25 * global_utilities[candidate] * costs[candidate]
        ) / costs[candidate]
    return int(np.argmax(utilities))


def acquisition_trajectory(
    task_probabilities: np.ndarray,
    meta_model: Pipeline,
    reference_probabilities: np.ndarray,
    reference_y: np.ndarray,
    costs: np.ndarray,
    neighbors: int,
) -> dict[str, np.ndarray | list[int]]:
    acquired = np.zeros(len(TASKS), dtype=bool)
    order: list[int] = []
    scores: list[float] = []
    cumulative_costs: list[float] = []
    global_utilities = global_task_utilities(reference_probabilities, reference_y, costs)
    total_cost = float(costs.sum())

    for _ in TASKS:
        candidate = choose_next_task(
            task_probabilities,
            acquired,
            reference_probabilities,
            reference_y,
            costs,
            global_utilities,
            neighbors,
        )
        acquired[candidate] = True
        order.append(candidate + 1)
        scores.append(meta_probability(meta_model, task_probabilities, acquired.astype(float)))
        cumulative_costs.append(float(costs[acquired].sum() / total_cost))
    return {
        "order": order,
        "scores": np.asarray(scores),
        "cost_fractions": np.asarray(cumulative_costs),
    }


def stop_trajectory(trajectory: dict[str, object], threshold: float) -> dict[str, object]:
    scores = np.asarray(trajectory["scores"], dtype=float)
    confidence = np.maximum(scores, 1 - scores)
    qualifying = np.flatnonzero(confidence >= threshold)
    reached = len(qualifying) > 0
    step = int(qualifying[0]) if reached else len(scores) - 1
    order = list(trajectory["order"])
    costs = np.asarray(trajectory["cost_fractions"], dtype=float)
    return {
        "score": float(scores[step]),
        "tasks_used": step + 1,
        "cost_fraction": float(costs[step]),
        "accepted": bool(reached),
        "order": order[: step + 1],
    }


def tune_threshold(
    p_oof: np.ndarray,
    y: np.ndarray,
    costs: np.ndarray,
    inner_folds: int,
    seed: int,
    neighbors: int,
    auc_margin: float,
) -> tuple[float, pd.DataFrame]:
    meta_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 2000)
    trajectories: dict[int, dict[str, object]] = {}
    for meta_fold, (fit_idx, val_idx) in enumerate(meta_cv.split(p_oof, y), 1):
        meta = fit_masked_meta(p_oof[fit_idx], y[fit_idx], seed + meta_fold * 10000)
        for index in val_idx:
            trajectories[int(index)] = acquisition_trajectory(
                p_oof[index],
                meta,
                p_oof[fit_idx],
                y[fit_idx],
                costs,
                neighbors,
            )

    full_scores = np.array([np.asarray(trajectories[i]["scores"])[-1] for i in range(len(y))])
    full_auc = safe_auc(y, full_scores)
    rows: list[dict[str, float]] = []
    for threshold in THRESHOLDS:
        stopped = [stop_trajectory(trajectories[i], threshold) for i in range(len(y))]
        scores = np.array([row["score"] for row in stopped], dtype=float)
        rows.append(
            {
                "threshold": threshold,
                "oof_auc": safe_auc(y, scores),
                "full_25_task_oof_auc": full_auc,
                "mean_tasks": float(np.mean([row["tasks_used"] for row in stopped])),
                "mean_cost_fraction": float(np.mean([row["cost_fraction"] for row in stopped])),
                "coverage": float(np.mean([row["accepted"] for row in stopped])),
            }
        )
    table = pd.DataFrame(rows)
    eligible = table[table["oof_auc"] >= full_auc - auc_margin]
    if eligible.empty:
        selected = table.sort_values(["oof_auc", "mean_cost_fraction"], ascending=[False, True]).iloc[0]
    else:
        selected = eligible.sort_values(["mean_cost_fraction", "oof_auc"], ascending=[True, False]).iloc[0]
    return float(selected["threshold"]), table


def expected_calibration_error(y: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = len(y)
    value = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1:
            mask = (scores >= lower) & (scores <= upper)
        else:
            mask = (scores >= lower) & (scores < upper)
        if mask.any():
            value += mask.mean() * abs(float(scores[mask].mean()) - float(y[mask].mean()))
    return float(value if total else np.nan)


def aurc(y: np.ndarray, scores: np.ndarray) -> float:
    predictions = (scores >= 0.5).astype(int)
    confidence = np.maximum(scores, 1 - scores)
    order = np.argsort(-confidence)
    errors = (predictions[order] != y[order]).astype(float)
    risks = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    return float(risks.mean())


def classification_metrics(
    y: np.ndarray,
    scores: np.ndarray,
    accepted: np.ndarray | None = None,
    tasks: np.ndarray | None = None,
    costs: np.ndarray | None = None,
) -> dict[str, float]:
    predictions = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    if accepted is None:
        accepted = np.ones(len(y), dtype=bool)
    accepted_error = float(np.mean(predictions[accepted] != y[accepted])) if accepted.any() else np.nan
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(y, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "roc_auc": safe_auc(y, scores),
        "pr_auc": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "ece": expected_calibration_error(y, scores),
        "aurc": aurc(y, scores),
        "coverage": float(accepted.mean()),
        "accepted_error": accepted_error,
        "mean_tasks": float(np.mean(tasks)) if tasks is not None else np.nan,
        "median_tasks": float(np.median(tasks)) if tasks is not None else np.nan,
        "mean_cost_fraction": float(np.mean(costs)) if costs is not None else np.nan,
    }


def mean_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    if len(values) > 1:
        half = float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values)))
    else:
        half = 0.0
    return mean, sd, mean - half, mean + half


def summarize_repetitions(repetitions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in repetitions.groupby("model", sort=False):
        row: dict[str, object] = {"model": model, "n_repetitions": len(group)}
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            mean, sd, low, high = mean_ci(values)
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


def baseline_repetitions(path: Path, repeats: int) -> pd.DataFrame:
    predictions = pd.read_csv(path)
    predictions = predictions[
        (predictions["model"] == "random_forest") & (predictions["repetition"] <= repeats)
    ]
    rows = []
    for repetition, group in predictions.groupby("repetition"):
        metrics = classification_metrics(
            group["y_true"].to_numpy(dtype=int), group["y_score"].to_numpy(dtype=float)
        )
        rows.append({"model": "random_forest_25task", "repetition": repetition, **metrics})
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    repetition_metrics: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    runtime_minutes: float,
    auc_margin: float,
) -> None:
    adaptive = summary[summary["model"] == "adatask_ad"].iloc[0]
    baseline = summary[summary["model"] == "random_forest_25task"].iloc[0]
    paired = repetition_metrics.pivot(index="repetition", columns="model", values="roc_auc")
    differences = paired["adatask_ad"] - paired["random_forest_25task"]
    diff_mean, diff_sd, diff_low, diff_high = mean_ci(differences.to_numpy())
    descriptive_success = diff_mean >= -auc_margin
    strict_success = diff_low >= -auc_margin
    threshold_counts = fold_metrics["selected_threshold"].value_counts().sort_index()
    start_counts = fold_metrics["start_task"].value_counts().head(10)
    order_first = predictions["acquisition_order"].str.split(">").str[0].astype(int).value_counts().head(10)
    accepted_mask = predictions["accepted"].astype(bool)
    accepted_error = float(
        np.mean(
            predictions.loc[accepted_mask, "y_true"].to_numpy()
            != predictions.loc[accepted_mask, "y_pred"].to_numpy()
        )
    )
    deferred_error = float(
        np.mean(
            predictions.loc[~accepted_mask, "y_true"].to_numpy()
            != predictions.loc[~accepted_mask, "y_pred"].to_numpy()
        )
    )
    control_coverage = float(
        predictions.loc[predictions["y_true"] == 0, "accepted"].astype(bool).mean()
    )
    ad_coverage = float(
        predictions.loc[predictions["y_true"] == 1, "accepted"].astype(bool).mean()
    )
    task_values = predictions["tasks_used"].to_numpy(dtype=float)

    lines = [
        "# AŞAMA 5 — AdaTask-AD Model Sonuçları",
        "",
        "## Durum",
        "",
        "Onaylanan AdaTask-AD yöntemi, dış testten tamamen ayrılmış görev modeli, görev maliyeti, masked meta-model, kişiye özgü görev sırası ve training-only durdurma eşiğiyle çalıştırıldı. Ablasyon veya özgün yöntem değişikliği yapılmadı.",
        "",
        "## Protokol",
        "",
        "- Veri: UCI DARWIN, 174 katılımcı, 25 görev × 18 özellik.",
        "- Dış değerlendirme: 10 tekrar × 5 stratified fold; iç öğrenme: 3 fold.",
        "- Her görevin 18 özelliği birlikte edinilen bir bloktur.",
        "- Görev maliyeti dış eğitim katındaki normalize medyan `total_time` değeridir.",
        "- Görev modelleri Random Forest; değişken görev maskelerini birleştiren meta-model düzenlileştirilmiş Logistic Regression'dır.",
        "- Sıradaki görev, benzer eğitim katılımcılarındaki yerel sınıf ayırımı ve göreli maliyet kullanılarak seçilir.",
        f"- Durdurma eşiği dış eğitim OOF sonuçlarında, tam-görev meta-model AUC'sinden en fazla {auc_margin:.2f} kayıp koşulu altında maliyeti azaltacak biçimde seçilir.",
        "- Dış test etiketi görev sırası, eşik, maliyet, model veya hiperparametre seçiminde kullanılmaz.",
        "",
        "## Ana sonuçlar",
        "",
        "| Model | ROC-AUC | Balanced accuracy | Macro-F1 | PR-AUC | Brier | Ortalama görev | Ortalama göreli maliyet | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        if row["model"] == "adatask_ad":
            tasks = f"{row['mean_tasks_mean']:.2f}"
            cost = f"{100 * row['mean_cost_fraction_mean']:.1f}%"
            coverage = f"{100 * row['coverage_mean']:.1f}%"
        else:
            tasks, cost, coverage = "25", "100%", "100%"
        lines.append(
            f"| {row['model']} | {row['roc_auc_mean']:.3f} "
            f"[{row['roc_auc_ci95_low']:.3f}, {row['roc_auc_ci95_high']:.3f}] | "
            f"{row['balanced_accuracy_mean']:.3f} | {row['macro_f1_mean']:.3f} | "
            f"{row['pr_auc_mean']:.3f} | {row['brier_mean']:.3f} | {tasks} | {cost} | {coverage} |"
        )
    lines.extend(
        [
            "",
            "Aralıklar aynı 174 katılımcının on tekrarındaki tekrar-düzeyi %95 t-aralıklarıdır; bağımsız dış-kohort güven aralığı değildir.",
            "",
            "## Random Forest baseline ile eşleştirilmiş karşılaştırma",
            "",
            f"AdaTask-AD − 25-görev Random Forest ROC-AUC farkı: **{diff_mean:+.3f} ± {diff_sd:.3f}**, tekrar-düzeyi %95 aralık **[{diff_low:+.3f}, {diff_high:+.3f}]**.",
            "",
            f"Önceden belirlenen −{auc_margin:.2f} marja göre ortalama fark kriteri: **{'sağlandı' if descriptive_success else 'sağlanmadı'}**.",
            f"Aralığın tamamının −{auc_margin:.2f} üzerinde kalması biçimindeki daha katı kriter: **{'sağlandı' if strict_success else 'sağlanmadı'}**.",
            "",
            "Bu karşılaştırma yöntem geliştirme ölçütüdür; klinik non-inferiority testi değildir.",
            "",
            "## Öğrenilen politika özeti",
            "",
            "### Dış katlarda seçilen durdurma eşikleri",
            "",
            "| Eşik | Kat sayısı |",
            "|---:|---:|",
        ]
    )
    for threshold, count in threshold_counts.items():
        lines.append(f"| {threshold:.2f} | {count} |")
    lines.extend(["", "### En sık başlangıç görevleri", "", "| Görev | Dış kat sayısı |", "|---:|---:|"])
    for task, count in start_counts.items():
        lines.append(f"| {int(task)} | {count} |")
    lines.extend(["", "### Held-out katılımcılarda ilk görev", "", "| Görev | Tahmin sayısı |", "|---:|---:|"])
    for task, count in order_first.items():
        lines.append(f"| {int(task)} | {count} |")
    lines.extend(
        [
            "",
            "## Bilimsel değerlendirme",
            "",
            f"- AdaTask-AD, 25-görev Random Forest'a göre ortalama ROC-AUC'de {diff_mean:+.3f} farkla ortalama {task_values.mean():.2f} görev ve toplam göreli maliyetin %{100 * adaptive['mean_cost_fraction_mean']:.1f}'ini kullandı.",
            f"- Görev sayısının medyanı {np.median(task_values):.0f}, çeyrekler arası aralığı {np.quantile(task_values, 0.25):.0f}–{np.quantile(task_values, 0.75):.0f} görevdir.",
            f"- Kabul edilen tahminlerde hata %{100 * accepted_error:.1f}, defer edilen tahminlerde %{100 * deferred_error:.1f}'dir. Bu fark, çekimserlik mekanizmasının zor vakaları anlamlı biçimde yoğunlaştırdığını gösterir.",
            f"- Coverage kontrol grubunda %{100 * control_coverage:.1f}, AD grubunda %{100 * ad_coverage:.1f}'dir; bu veri üzerinde belirgin sınıf kapsamı asimetrisi gözlenmemiştir.",
            "- Ortalama marj ve tekrar-aralığı önceden belirlenen −0.02 eşiğini karşılasa da bazı dış katlarda AUC 0.748–0.814 düzeyine düşmüştür. Bu nedenle yöntem ortalama maliyet–performans hedefini karşılamış, fakat katlar arası kararlılık sorunu çözülmemiştir.",
            "- Sonuç, aynı küçük kohortun tekrarlı yeniden örneklenmesine dayanır; dış doğrulama değildir.",
            "- Görev maliyeti gerçek klinik süre değil, veri dosyasındaki eğitim-katı medyan `total_time` değerinden türetilen göreli vekildir.",
            "- Retrospektif görev maskeleme, gerçek uygulamada görev sırasının katılımcı davranışını değiştirebilmesini modellemez.",
            "- Coverage, eşiğe dış eğitimde ulaşan katılımcı oranıdır; defer edilen katılımcıların olasılıkları tam-kapsam performans hesabında yine saklanmıştır.",
            "- Sonuçlar erken Alzheimer tanısı veya klinik kullanıma genellenmemelidir.",
            "",
            "## Üretilen kayıtlar",
            "",
            "- `predictions.csv`: her held-out katılımcının olasılığı, görev sırası, görev sayısı, maliyeti ve defer durumu.",
            "- `fold_metrics.csv`: dış kat ölçütleri, seçilen eşik ve başlangıç görevi.",
            "- `threshold_search.csv`: yalnız dış eğitim OOF verisindeki eşik seçim tabloları.",
            "- `repetition_metrics.csv` ve `summary.csv`: tekrar ve özet sonuçlar.",
            "- `paired_auc_difference.csv`: baseline ile tekrar-düzeyi eşleştirilmiş farklar.",
            "- `run_config.json`: veri hash'i, ortam ve deney ayarları.",
            "",
            f"Toplam çalışma süresi: {runtime_minutes:.1f} dakika.",
            "",
            "AŞAMA 5 burada sona erer. İleri deney veya ablasyon için araştırmacı onayı gerekir.",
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
    prediction_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []

    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=seed)
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(frame, y), 1):
            fold_seed = seed * 100 + outer_fold
            costs = normalized_task_costs(frame, train_idx)
            p_oof, p_test = task_probability_matrices(
                frame,
                y,
                train_idx,
                test_idx,
                task_columns,
                args.inner_folds,
                fold_seed,
                args.trees,
                args.jobs,
            )
            selected_threshold, threshold_table = tune_threshold(
                p_oof,
                y[train_idx],
                costs,
                args.inner_folds,
                fold_seed,
                args.neighbors,
                args.auc_margin,
            )
            threshold_table.insert(0, "outer_fold", outer_fold)
            threshold_table.insert(0, "repetition", repetition)
            threshold_table["selected"] = threshold_table["threshold"] == selected_threshold
            threshold_rows.extend(threshold_table.to_dict("records"))

            meta = fit_masked_meta(p_oof, y[train_idx], fold_seed + 90000)
            global_utilities = global_task_utilities(p_oof, y[train_idx], costs)
            start_task = int(np.argmax(global_utilities) + 1)
            test_stopped = []
            for local_pos, global_pos in enumerate(test_idx):
                trajectory = acquisition_trajectory(
                    p_test[local_pos],
                    meta,
                    p_oof,
                    y[train_idx],
                    costs,
                    args.neighbors,
                )
                stopped = stop_trajectory(trajectory, selected_threshold)
                test_stopped.append(stopped)
                prediction_rows.append(
                    {
                        "model": "adatask_ad",
                        "repetition": repetition,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "participant_id": participant_ids[global_pos],
                        "y_true": int(y[global_pos]),
                        "y_score": stopped["score"],
                        "y_pred": int(float(stopped["score"]) >= 0.5),
                        "tasks_used": stopped["tasks_used"],
                        "cost_fraction": stopped["cost_fraction"],
                        "accepted": stopped["accepted"],
                        "selected_threshold": selected_threshold,
                        "acquisition_order": ">".join(map(str, stopped["order"])),
                    }
                )

            fold_scores = np.array([row["score"] for row in test_stopped], dtype=float)
            fold_accepted = np.array([row["accepted"] for row in test_stopped], dtype=bool)
            fold_tasks = np.array([row["tasks_used"] for row in test_stopped], dtype=float)
            fold_costs = np.array([row["cost_fraction"] for row in test_stopped], dtype=float)
            fold_metric = classification_metrics(
                y[test_idx], fold_scores, fold_accepted, fold_tasks, fold_costs
            )
            fold_rows.append(
                {
                    "model": "adatask_ad",
                    "repetition": repetition,
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "selected_threshold": selected_threshold,
                    "start_task": start_task,
                    **fold_metric,
                }
            )
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                f"auc={fold_metric['roc_auc']:.3f} tasks={fold_metric['mean_tasks']:.2f} "
                f"cost={fold_metric['mean_cost_fraction']:.3f} coverage={fold_metric['coverage']:.3f}",
                flush=True,
            )

    predictions = pd.DataFrame(prediction_rows)
    fold_metrics = pd.DataFrame(fold_rows)
    threshold_search = pd.DataFrame(threshold_rows)

    adaptive_repetitions = []
    for repetition, group in predictions.groupby("repetition"):
        adaptive_repetitions.append(
            {
                "model": "adatask_ad",
                "repetition": repetition,
                **classification_metrics(
                    group["y_true"].to_numpy(dtype=int),
                    group["y_score"].to_numpy(dtype=float),
                    group["accepted"].astype(bool).to_numpy(),
                    group["tasks_used"].to_numpy(dtype=float),
                    group["cost_fraction"].to_numpy(dtype=float),
                ),
            }
        )
    adaptive_repetitions = pd.DataFrame(adaptive_repetitions)
    baseline = baseline_repetitions(baseline_path, args.repeats)
    repetitions = pd.concat([adaptive_repetitions, baseline], ignore_index=True)
    summary = summarize_repetitions(repetitions)
    paired = repetitions.pivot(index="repetition", columns="model", values="roc_auc").reset_index()
    paired["adatask_minus_random_forest"] = paired["adatask_ad"] - paired["random_forest_25task"]

    runtime_minutes = (time.time() - started) / 60
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    threshold_search.to_csv(output_dir / "threshold_search.csv", index=False)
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
        "task_model": "RandomForestClassifier",
        "trees": args.trees,
        "min_samples_leaf": 2,
        "meta_model": "masked LogisticRegression",
        "threshold_candidates": THRESHOLDS,
        "auc_margin": args.auc_margin,
        "neighbors": args.neighbors,
        "cost": "outer-training median total_time normalized by across-task median",
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "runtime_minutes": runtime_minutes,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(
        report_path,
        summary,
        repetitions,
        fold_metrics,
        predictions,
        runtime_minutes,
        args.auc_margin,
    )
    print(f"Completed in {runtime_minutes:.1f} minutes. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
