"""StaR-HiTAF and locked ablations for UCI DARWIN."""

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

import numpy as np
import pandas as pd
import scipy
from scipy import optimize, stats
import sklearn
import xgboost
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from train_adatask import expected_calibration_error, load_data, task_probability_matrices
from train_hitaf import global_probabilities


MODELS = (
    "star_hitaf",
    "no_stability",
    "no_task_experts",
    "no_global_experts",
    "no_dynamic_gate",
)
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
    parser.add_argument("--hitaf-predictions", default="results/hitaf/predictions.csv")
    parser.add_argument("--output-dir", default="results/star_hitaf")
    parser.add_argument("--report", default="STAR_HITAF_RESULTS.md")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--task-trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=4)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -30, 30)
    return 1.0 / (1.0 + np.exp(-values))


def logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 1e-5, 1 - 1e-5)
    return np.log(values / (1 - values))


def fold_ids(y: np.ndarray, folds: int, seed: int) -> np.ndarray:
    result = np.zeros(len(y), dtype=int)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (_, val) in enumerate(cv.split(np.zeros(len(y)), y)):
        result[val] = fold
    return result


def simple_weights(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    n_experts = z.shape[1]
    x0 = np.r_[np.repeat(1.0 / n_experts, n_experts), 0.0]

    def objective(x: np.ndarray) -> float:
        p = sigmoid(z @ x[:-1] + x[-1])
        return float(log_loss(y, p, labels=[0, 1]) + 1e-3 * np.sum(x[:-1] ** 2))

    result = optimize.minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_experts + [(-5.0, 5.0)],
        constraints={"type": "eq", "fun": lambda x: np.sum(x[:-1]) - 1.0},
        options={"maxiter": 300, "ftol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(f"Simplex optimization failed: {result.message}")
    return result.x[:-1], float(result.x[-1])


def consensus_reference(z: np.ndarray, y: np.ndarray, ids: np.ndarray) -> np.ndarray:
    weights = []
    for fold in np.unique(ids):
        train = ids != fold
        w, _ = simple_weights(z[train], y[train])
        weights.append(w)
    median = np.median(np.vstack(weights), axis=0)
    if median.sum() <= 0:
        return np.repeat(1.0 / z.shape[1], z.shape[1])
    return median / median.sum()


def fit_robust_weights(
    probabilities: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    lambda_variance: float,
    lambda_consensus: float,
    lambda_brier: float = 0.10,
    global_count: int | None = 4,
) -> tuple[np.ndarray, float]:
    z = logit(probabilities)
    n_experts = z.shape[1]
    reference = consensus_reference(z, y, ids) if lambda_consensus > 0 else np.repeat(1 / n_experts, n_experts)
    x0 = np.r_[reference, 0.0]

    def objective(x: np.ndarray) -> float:
        w, intercept = x[:-1], x[-1]
        p = sigmoid(z @ w + intercept)
        base = log_loss(y, p, labels=[0, 1])
        losses = []
        for fold in np.unique(ids):
            mask = ids == fold
            losses.append(log_loss(y[mask], p[mask], labels=[0, 1]))
        variance = float(np.var(losses))
        consensus = float(np.mean(np.abs(w - reference)))
        calibration = float(brier_score_loss(y, p))
        balance = 0.0
        if global_count is not None and 0 < global_count < n_experts:
            global_mass = float(w[:global_count].sum())
            task_mass = float(w[global_count:].sum())
            balance = max(0.0, 0.10 - global_mass) ** 2 + max(0.0, 0.10 - task_mass) ** 2
        return float(
            base
            + lambda_variance * variance
            + lambda_consensus * consensus
            + lambda_brier * calibration
            + 1e-3 * np.sum(w**2)
            + 20.0 * balance
        )

    result = optimize.minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_experts + [(-5.0, 5.0)],
        constraints={"type": "eq", "fun": lambda x: np.sum(x[:-1]) - 1.0},
        options={"maxiter": 400, "ftol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(f"Robust optimization failed: {result.message}")
    return result.x[:-1], float(result.x[-1])


def static_probability(probabilities: np.ndarray, weights: np.ndarray, intercept: float) -> np.ndarray:
    return sigmoid(logit(probabilities) @ weights + intercept)


def gated_probability(
    probabilities: np.ndarray,
    weights: np.ndarray,
    intercept: float,
    rho: float,
    slope: float,
    global_count: int = 4,
) -> np.ndarray:
    static = static_probability(probabilities, weights, intercept)
    global_w = weights[:global_count]
    task_w = weights[global_count:]
    global_w = global_w / max(global_w.sum(), 1e-8)
    task_w = task_w / max(task_w.sum(), 1e-8)
    global_p = sigmoid(logit(probabilities[:, :global_count]) @ global_w)
    task_p = sigmoid(logit(probabilities[:, global_count:]) @ task_w)
    global_dispersion = probabilities[:, :global_count].std(axis=1)
    task_dispersion = probabilities[:, global_count:].std(axis=1)
    global_reliability = np.abs(logit(global_p)) / (global_dispersion + 0.05)
    task_reliability = np.abs(logit(task_p)) / (task_dispersion + 0.05)
    alpha = sigmoid(slope * (global_reliability - task_reliability))
    gate = alpha * global_p + (1 - alpha) * task_p
    return np.clip((1 - rho) * static + rho * gate, 1e-5, 1 - 1e-5)


def select_configuration(
    probabilities: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 5000)
    robust_candidates = []
    for lambda_variance in (0.25, 0.75):
        for lambda_consensus in (0.05, 0.20):
            aucs = []
            fold_models = []
            for meta_fold, (train, val) in enumerate(cv.split(probabilities, y), 1):
                ids = fold_ids(y[train], 2, seed + meta_fold * 100)
                w, b = fit_robust_weights(
                    probabilities[train],
                    y[train],
                    ids,
                    lambda_variance,
                    lambda_consensus,
                )
                scores = static_probability(probabilities[val], w, b)
                aucs.append(float(roc_auc_score(y[val], scores)))
                fold_models.append((val, w, b))
            robust_candidates.append(
                {
                    "lambda_variance": lambda_variance,
                    "lambda_consensus": lambda_consensus,
                    "mean_auc": float(np.mean(aucs)),
                    "sd_auc": float(np.std(aucs, ddof=1)),
                    "selection_score": float(np.mean(aucs) - 0.25 * np.std(aucs, ddof=1)),
                    "fold_models": fold_models,
                }
            )
    selected_robust = max(
        robust_candidates, key=lambda row: (row["selection_score"], row["mean_auc"])
    )
    gate_candidates = []
    for rho in (0.10, 0.25, 0.50):
        for slope in (1.0, 2.0):
            aucs = []
            for val, w, b in selected_robust["fold_models"]:
                scores = gated_probability(probabilities[val], w, b, rho, slope)
                aucs.append(float(roc_auc_score(y[val], scores)))
            gate_candidates.append(
                {
                    "rho": rho,
                    "slope": slope,
                    "mean_auc": float(np.mean(aucs)),
                    "sd_auc": float(np.std(aucs, ddof=1)),
                    "selection_score": float(np.mean(aucs) - 0.25 * np.std(aucs, ddof=1)),
                }
            )
    selected_gate = max(
        gate_candidates, key=lambda row: (row["selection_score"], row["mean_auc"])
    )
    return {
        "lambda_variance": float(selected_robust["lambda_variance"]),
        "lambda_consensus": float(selected_robust["lambda_consensus"]),
        "rho": float(selected_gate["rho"]),
        "slope": float(selected_gate["slope"]),
        "mean_auc": float(selected_gate["mean_auc"]),
        "sd_auc": float(selected_gate["sd_auc"]),
        "selection_score": float(selected_gate["selection_score"]),
    }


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
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, sd, mean - half, mean + half


def repetition_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, repetition), group in predictions.groupby(["model", "repetition"], sort=False):
        rows.append(
            {
                "model": model,
                "repetition": repetition,
                **metrics(group["y_true"].to_numpy(dtype=int), group["y_score"].to_numpy(dtype=float)),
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
                {
                    f"{metric}_mean": mean,
                    f"{metric}_sd": sd,
                    f"{metric}_ci95_low": low,
                    f"{metric}_ci95_high": high,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(path: Path, summary: pd.DataFrame, repetitions: pd.DataFrame, folds: pd.DataFrame, runtime: float) -> None:
    main = summary[summary["model"] == "star_hitaf"].iloc[0]
    hitaf = summary[summary["model"] == "hitaf_ad_locked"].iloc[0]
    pivot = repetitions.pivot(index="repetition", columns="model", values="roc_auc")
    diff = pivot["star_hitaf"] - pivot["hitaf_ad_locked"]
    diff_mean, diff_sd, diff_low, diff_high = mean_ci(diff.to_numpy())
    lines = [
        "# AŞAMA 6 — StaR-HiTAF ve Ablasyon Sonuçları",
        "",
        "## Ana sonuçlar",
        "",
        "| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | PR-AUC | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    order = ["star_hitaf", "hitaf_ad_locked", "no_stability", "no_task_experts", "no_global_experts", "no_dynamic_gate"]
    for model in order:
        row = summary[summary["model"] == model].iloc[0]
        lines.append(
            f"| {model} | {row['roc_auc_mean']:.3f} [{row['roc_auc_ci95_low']:.3f}, {row['roc_auc_ci95_high']:.3f}] | "
            f"{row['accuracy_mean']:.3f} | {row['balanced_accuracy_mean']:.3f} | {row['macro_f1_mean']:.3f} | "
            f"{row['pr_auc_mean']:.3f} | {row['brier_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Kilitlenmiş başarı kararı",
            "",
            f"StaR-HiTAF − HiTAF ROC-AUC farkı: **{diff_mean:+.4f} ± {diff_sd:.4f}**, %95 tekrar-aralığı **[{diff_low:+.4f}, {diff_high:+.4f}]**.",
            "",
            f"- Ortalama AUC > 0.959788: **{'Evet' if main['roc_auc_mean'] > 0.959788 else 'Hayır'}**.",
            f"- Ortalama fark pozitif: **{'Evet' if diff_mean > 0 else 'Hayır'}**.",
            f"- Fark aralığı alt sınırı > 0: **{'Evet' if diff_low > 0 else 'Hayır'}**.",
            f"- Accuracy ≥ 0.90: **{'Evet' if main['accuracy_mean'] >= 0.90 else 'Hayır'}**.",
            f"- Balanced accuracy ≥ 0.90: **{'Evet' if main['balanced_accuracy_mean'] >= 0.90 else 'Hayır'}**.",
            f"- AUC SD ≤ 0.012891: **{'Evet' if main['roc_auc_sd'] <= 0.012891 else 'Hayır'}**.",
            f"- Brier ≤ 0.077078: **{'Evet' if main['brier_mean'] <= 0.077078 else 'Hayır'}**.",
            "",
            "## Ablasyon yorumu",
            "",
        ]
    )
    for model in ("no_stability", "no_task_experts", "no_global_experts", "no_dynamic_gate"):
        row = summary[summary["model"] == model].iloc[0]
        lines.append(f"- `{model}`: ana modele göre ROC-AUC farkı {row['roc_auc_mean'] - main['roc_auc_mean']:+.4f}.")
    lines.extend(
        [
            "",
            "## Bulguların yorumu",
            "",
            f"- StaR-HiTAF ortalama ROC-AUC'yi artırmamıştır; HiTAF ile fark {diff_mean:+.4f}'tür.",
            f"- Tekrar-düzeyi ROC-AUC SD değeri {hitaf['roc_auc_sd']:.4f}'ten {main['roc_auc_sd']:.4f}'e düşmüştür. Kararlılık artmış, performans artışı sağlanmamıştır.",
            "- Görev ve global uzman ablasyonlarının ikisi de performansı düşürmüştür; iki ölçekli yapı desteklenmektedir.",
            "- Stability cezası ve dynamic gate ek AUC artışı için güçlü kanıt vermemiştir.",
            "",
            "## Araştırma kararı",
            "",
            "StaR-HiTAF, HiTAF'ın yerine daha yüksek performanslı nihai model olarak seçilmemelidir. HiTAF performans adayı olarak kalır; StaR-HiTAF performans–kararlılık değiş tokuşunu ve ablasyon bulgularını belgeleyen yöntemsel deney olarak korunur.",
            "",
            "Aynı 174 kişi üzerinde sonuçlara göre yeni mimariler denemeye devam etmek çalışma-düzeyi aşırı uyum riskini büyütür. Yeni bir performans üstünlüğü iddiası bağımsız veri veya önceden kilitlenmiş dış doğrulama gerektirir.",
            "",
            "## Bilimsel sınırlar",
            "",
            "- Bütün yöntemler aynı 174 kişilik DARWIN kohortunda geliştirilmiştir; dış doğrulama yoktur.",
            "- Önceki deney sonuçları görüldükten sonra tasarlanan bu aşama, kilitli nested protokole rağmen çalışma-düzeyi adaptif iyimserlik taşıyabilir.",
            "- Kararlılık düzenleme ve robust fusion genel ML literatüründe vardır; potansiyel katkı DARWIN'e özgü task/global uzman, branch-balance ve reliability-gate bileşimidir.",
            "- Klinik tanı veya genellenebilir tarama iddiası kurulamaz.",
            "",
            f"Çalışma süresi: {runtime:.1f} dakika.",
            "",
            "AŞAMA 6 burada sona erer; sonuç görülerek yeni deney başlatılmamıştır.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    data_path = Path(args.data).resolve()
    hitaf_path = Path(args.hitaf_predictions).resolve()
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
            global_oof, global_test, _ = global_probabilities(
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
            p_train = np.column_stack([global_oof, task_oof])
            p_test = np.column_stack([global_test, task_test])
            config = select_configuration(p_train, y[train_idx], fold_seed)
            ids = fold_ids(y[train_idx], args.inner_folds, fold_seed + 7000)
            w, b = fit_robust_weights(
                p_train,
                y[train_idx],
                ids,
                config["lambda_variance"],
                config["lambda_consensus"],
            )
            no_stability_w, no_stability_b = fit_robust_weights(
                p_train, y[train_idx], ids, 0.0, 0.0
            )
            task_w, task_b = fit_robust_weights(
                task_oof,
                y[train_idx],
                ids,
                config["lambda_variance"],
                config["lambda_consensus"],
                global_count=None,
            )
            global_w, global_b = fit_robust_weights(
                global_oof,
                y[train_idx],
                ids,
                config["lambda_variance"],
                config["lambda_consensus"],
                global_count=None,
            )
            scores_by_model = {
                "star_hitaf": gated_probability(p_test, w, b, config["rho"], config["slope"]),
                "no_stability": gated_probability(
                    p_test, no_stability_w, no_stability_b, config["rho"], config["slope"]
                ),
                "no_task_experts": static_probability(global_test, global_w, global_b),
                "no_global_experts": static_probability(task_test, task_w, task_b),
                "no_dynamic_gate": static_probability(p_test, w, b),
            }
            for model, scores in scores_by_model.items():
                fold_metric = metrics(y[test_idx], scores)
                fold_rows.append(
                    {
                        "model": model,
                        "repetition": repetition,
                        "outer_fold": outer_fold,
                        "config": json.dumps(config, sort_keys=True),
                        **fold_metric,
                    }
                )
                for local, global_index in enumerate(test_idx):
                    prediction_rows.append(
                        {
                            "model": model,
                            "repetition": repetition,
                            "seed": seed,
                            "outer_fold": outer_fold,
                            "participant_id": participant_ids[global_index],
                            "y_true": int(y[global_index]),
                            "y_score": float(scores[local]),
                            "y_pred": int(scores[local] >= 0.5),
                        }
                    )
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                f"star_auc={metrics(y[test_idx], scores_by_model['star_hitaf'])['roc_auc']:.3f} "
                f"lambda_var={config['lambda_variance']:.2f} lambda_cons={config['lambda_consensus']:.2f} "
                f"rho={config['rho']:.2f}",
                flush=True,
            )

    predictions = pd.DataFrame(prediction_rows)
    hitaf = pd.read_csv(hitaf_path)
    hitaf = hitaf[hitaf["repetition"] <= args.repeats].copy()
    hitaf["model"] = "hitaf_ad_locked"
    combined_predictions = pd.concat(
        [predictions, hitaf[["model", "repetition", "seed", "outer_fold", "participant_id", "y_true", "y_score", "y_pred"]]],
        ignore_index=True,
    )
    repetitions = repetition_table(combined_predictions)
    summary = summarize(repetitions)
    folds = pd.DataFrame(fold_rows)
    pivot = repetitions.pivot(index="repetition", columns="model", values="roc_auc").reset_index()
    pivot["star_minus_hitaf"] = pivot["star_hitaf"] - pivot["hitaf_ad_locked"]

    runtime = (time.time() - started) / 60
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    pivot.to_csv(output_dir / "paired_auc_difference.csv", index=False)
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_sha256": sha256(data_path),
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "seed_start": args.seed_start,
        "task_trees": args.task_trees,
        "models": MODELS,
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
