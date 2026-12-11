"""CA-HiTAF: cross-axis hierarchical fusion for UCI DARWIN.

The locked model adds 18 descriptor-across-task experts to HiTAF's four global
and 25 task experts. All expert outputs used by the meta-model are generated
out-of-fold inside each outer-training partition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_adatask import load_data, split_feature, task_probability_matrices
from train_hitaf import (
    GLOBAL_MODELS,
    global_probabilities,
    logit,
    mean_ci,
    metrics,
    repetition_table,
    summarize,
)


MODEL_NAME = "ca_hitaf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--hitaf-predictions", default="results/hitaf/predictions.csv")
    parser.add_argument("--output-dir", default="results/ca_hitaf")
    parser.add_argument("--report", default="CA_HITAF_RESULTS.md")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--expert-trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def descriptor_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    groups: dict[str, list[tuple[int, str]]] = {}
    for column in frame.columns:
        if column in {"ID", "class"}:
            continue
        descriptor, task = split_feature(column)
        groups.setdefault(descriptor, []).append((task, column))
    ordered = {
        descriptor: [column for _, column in sorted(values)]
        for descriptor, values in sorted(groups.items())
    }
    if len(ordered) != 18 or any(len(columns) != 25 for columns in ordered.values()):
        sizes = {key: len(value) for key, value in ordered.items()}
        raise ValueError(f"Expected 18 descriptor groups of 25 columns; found {sizes}")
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


def group_probability_matrices(
    frame: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: dict[str, list[str]],
    inner_folds: int,
    seed: int,
    trees: int,
    jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    keys = list(groups)
    y_train = y[train_idx]
    oof = np.zeros((len(train_idx), len(keys)), dtype=float)
    inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 1000)
    for inner_fold, (fit_local, val_local) in enumerate(inner.split(np.zeros(len(train_idx)), y_train), 1):
        fit_idx = train_idx[fit_local]
        val_idx = train_idx[val_local]
        outputs = joblib.Parallel(n_jobs=jobs, prefer="threads")(
            joblib.delayed(fit_predict_group)(
                frame,
                groups[key],
                fit_idx,
                val_idx,
                y,
                seed + inner_fold * 100 + position,
                trees,
            )
            for position, key in enumerate(keys, 1)
        )
        oof[val_local] = np.column_stack(outputs)
    test_outputs = joblib.Parallel(n_jobs=jobs, prefer="threads")(
        joblib.delayed(fit_predict_group)(
            frame,
            groups[key],
            train_idx,
            test_idx,
            y,
            seed + 5000 + position,
            trees,
        )
        for position, key in enumerate(keys, 1)
    )
    return (
        np.clip(oof, 1e-5, 1 - 1e-5),
        np.clip(np.column_stack(test_outputs), 1e-5, 1 - 1e-5),
    )


def family_summary(probabilities: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            probabilities.mean(axis=1),
            probabilities.std(axis=1),
            probabilities.max(axis=1) - probabilities.min(axis=1),
            (probabilities >= 0.5).mean(axis=1),
            np.abs(probabilities.mean(axis=1) - 0.5),
        ]
    )


def fusion_features(
    global_p: np.ndarray, task_p: np.ndarray, descriptor_p: np.ndarray
) -> np.ndarray:
    summaries = [family_summary(values) for values in (global_p, task_p, descriptor_p)]
    means = [values.mean(axis=1) for values in (global_p, task_p, descriptor_p)]
    disagreements = np.column_stack(
        [
            np.abs(means[0] - means[1]),
            np.abs(means[0] - means[2]),
            np.abs(means[1] - means[2]),
            np.std(np.column_stack(means), axis=1),
        ]
    )
    return np.column_stack(
        [logit(global_p), logit(task_p), logit(descriptor_p), *summaries, disagreements]
    )


def select_fusion(
    features: np.ndarray,
    y: np.ndarray,
    inner_folds: int,
    seed: int,
    jobs: int,
) -> tuple[Pipeline, dict[str, object], float]:
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    max_iter=15000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    grid = {
        "model__C": [0.01, 0.03, 0.1, 0.3, 1.0],
        "model__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
    }
    cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 2000)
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
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def locked_hitaf_repetitions(path: Path, repeats: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["repetition"] <= repeats].copy()
    return repetition_table(frame, "hitaf_ad_locked")


def write_report(
    path: Path,
    summary: pd.DataFrame,
    repetitions: pd.DataFrame,
    folds: pd.DataFrame,
    runtime: float,
) -> None:
    current = summary[summary["model"] == MODEL_NAME].iloc[0]
    locked = summary[summary["model"] == "hitaf_ad_locked"].iloc[0]
    paired = repetitions.pivot(index="repetition", columns="model", values="roc_auc")
    difference = paired[MODEL_NAME] - paired["hitaf_ad_locked"]
    diff_mean, diff_sd, diff_low, diff_high = mean_ci(difference.to_numpy())
    lines = [
        "# CA-HiTAF Sonuçları",
        "",
        "## Ana performans",
        "",
        "| Model | ROC-AUC | Accuracy | Balanced accuracy | Macro-F1 | PR-AUC | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model']} | {row['roc_auc_mean']:.3f} [{row['roc_auc_ci95_low']:.3f}, {row['roc_auc_ci95_high']:.3f}] | "
            f"{row['accuracy_mean']:.3f} | {row['balanced_accuracy_mean']:.3f} | "
            f"{row['macro_f1_mean']:.3f} | {row['pr_auc_mean']:.3f} | {row['brier_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"CA-HiTAF sensitivity **{current['recall_sensitivity_mean']:.3f}**, specificity **{current['specificity_mean']:.3f}** "
            f"ve precision **{current['precision_mean']:.3f}** elde etti. Ortalama accuracy artışı "
            f"**{100 * (current['accuracy_mean'] - locked['accuracy_mean']):+.2f} yüzde puanı**, PR-AUC artışı "
            f"**{current['pr_auc_mean'] - locked['pr_auc_mean']:+.4f}** ve Brier değişimi "
            f"**{current['brier_mean'] - locked['brier_mean']:+.4f}** oldu.",
            "",
            "## Kilitli başarı kararı",
            "",
            f"CA-HiTAF − kilitli HiTAF ROC-AUC farkı: **{diff_mean:+.4f} ± {diff_sd:.4f}**, "
            f"%95 tekrar-aralığı **[{diff_low:+.4f}, {diff_high:+.4f}]**.",
            "",
            f"- ROC-AUC > 0.959788: **{'Evet' if current['roc_auc_mean'] > 0.959788 else 'Hayır'}**.",
            f"- Accuracy > 0.901149: **{'Evet' if current['accuracy_mean'] > 0.901149 else 'Hayır'}**.",
            f"- Ortalama eşleştirilmiş AUC farkı pozitif: **{'Evet' if diff_mean > 0 else 'Hayır'}**.",
            f"- Fark aralığının alt sınırı pozitif: **{'Evet' if diff_low > 0 else 'Hayır'}**.",
            "",
            "## Yorum",
            "",
            (
                "Özellik-ekseni uzmanları kilitli HiTAF'ın birincil AUC sonucunu artırdı. "
                "Bununla birlikte aynı kohort üzerinde ardışık geliştirme yapıldığı için dış doğrulama olmadan üstünlük iddiası kurulamaz."
                if current["roc_auc_mean"] > locked["roc_auc_mean"]
                else "Özellik-ekseni uzmanları kilitli HiTAF'ın birincil AUC sonucunu artırmadı; deney negatif sonuç olarak korunmalıdır."
            ),
            "",
            "Fusion hiperparametreleri yalnız dış eğitim katında seçilmiş; dış test katları model veya eşik seçimine katılmamıştır.",
            "",
            "## Literatür sonuçlarıyla ilişki",
            "",
            f"CA-HiTAF'ın ROC-AUC değeri **{100 * current['roc_auc_mean']:.1f}% düzeyine** ulaşmıştır; "
            f"fakat accuracy değeri **{100 * current['accuracy_mean']:.1f}%**'tir. Bu iki metrik birbirinin yerine kullanılamaz. "
            "Yöntem güçlü bir sıralama performansı göstermiş, ancak literatürde bildirilen %96–99 accuracy değerlerini "
            "güvenilir nested protokol altında yeniden üretmemiştir.",
            "",
            "## Bilimsel sınırlar",
            "",
            "- Sonuç 10×5 nested değerlendirmeye dayanır; bağımsız dış kohort doğrulaması değildir.",
            "- Aynı DARWIN kohortu üzerinde ardışık modeller geliştirilmesi çalışma-düzeyi adaptif iyimserlik riski taşır.",
            "- CA-HiTAF proje içinde yeni bir mimaridir; algoritmik özgünlük iddiası için task/feature-axis ve tensor-fusion literatürüne karşı ayrıca özgünlük denetimi gerekir.",
            "- Ham görüntü veya kalem zaman serisi bulunmadığından yöntem yalnız hazır sayısal DARWIN özelliklerini kullanır.",
            "",
            f"Toplam çalışma süresi: {runtime:.1f} dakika.",
            "",
            "Bu deney tamamlanmıştır; sonuç görülerek ek ayar veya yeni model çalıştırılmamıştır.",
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
    descriptor_groups = descriptor_columns(frame)
    X = frame.drop(columns=["ID", "class"])
    prediction_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []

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
                args.expert_trees,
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
                args.expert_trees,
                args.jobs,
            )
            train_features = fusion_features(global_oof, task_oof, descriptor_oof)
            test_features = fusion_features(global_test, task_test, descriptor_test)
            fusion, fusion_params, inner_auc = select_fusion(
                train_features, y[train_idx], args.inner_folds, fold_seed, args.jobs
            )
            scores = np.clip(fusion.predict_proba(test_features)[:, 1], 1e-5, 1 - 1e-5)
            fold_metric = metrics(y[test_idx], scores)
            fold_rows.append(
                {
                    "model": MODEL_NAME,
                    "repetition": repetition,
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "fusion_params": json.dumps(fusion_params, sort_keys=True),
                    "fusion_inner_auc": inner_auc,
                    "global_params": json.dumps(global_params, sort_keys=True),
                    **fold_metric,
                }
            )
            for local, global_index in enumerate(test_idx):
                prediction_rows.append(
                    {
                        "model": MODEL_NAME,
                        "repetition": repetition,
                        "seed": seed,
                        "outer_fold": outer_fold,
                        "participant_id": participant_ids[global_index],
                        "y_true": int(y[global_index]),
                        "y_score": float(scores[local]),
                        "y_pred": int(scores[local] >= 0.5),
                        "global_mean": float(global_test[local].mean()),
                        "task_mean": float(task_test[local].mean()),
                        "descriptor_mean": float(descriptor_test[local].mean()),
                    }
                )
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                f"inner_auc={inner_auc:.3f} test_auc={fold_metric['roc_auc']:.3f}",
                flush=True,
            )

    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)
    current_repetitions = repetition_table(predictions, MODEL_NAME)
    locked_repetitions = locked_hitaf_repetitions(hitaf_path, args.repeats)
    repetitions = pd.concat([current_repetitions, locked_repetitions], ignore_index=True)
    summary = summarize(repetitions)
    paired = repetitions.pivot(index="repetition", columns="model", values="roc_auc").reset_index()
    paired["ca_hitaf_minus_hitaf"] = paired[MODEL_NAME] - paired["hitaf_ad_locked"]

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
        "hitaf_predictions": str(hitaf_path),
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "seed_start": args.seed_start,
        "global_models": GLOBAL_MODELS,
        "task_experts": len(task_columns),
        "descriptor_experts": list(descriptor_groups),
        "expert_model": "RandomForestClassifier",
        "expert_trees": args.expert_trees,
        "fusion": "elastic_net_logistic",
        "decision_threshold": 0.5,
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

