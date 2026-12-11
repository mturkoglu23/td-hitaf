"""Protocol-sensitivity experiment for UCI DARWIN using one fixed stack."""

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
from scipy import stats
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from train_adatask import load_data


METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall_sensitivity",
    "specificity",
    "macro_f1",
    "roc_auc",
    "pr_auc",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--hitaf-repetitions", default="results/hitaf/repetition_metrics.csv")
    parser.add_argument("--output-dir", default="results/protocol_sensitivity")
    parser.add_argument("--report", default="PROTOCOL_SENSITIVITY_RESULTS.md")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--split-shopping-seeds", type=int, default=100)
    parser.add_argument("--trees", type=int, default=150)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_stack(seed: int, trees: int) -> StackingClassifier:
    estimators = [
        ("lr", LogisticRegression(C=1.0, max_iter=5000, random_state=seed)),
        ("svm", SVC(C=5.0, kernel="rbf", gamma="scale", probability=True, random_state=seed)),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=trees,
                max_features="sqrt",
                min_samples_leaf=1,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            ),
        ),
        (
            "xgb",
            XGBClassifier(
                n_estimators=trees,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=1,
            ),
        ),
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=1.0, max_iter=5000, random_state=seed),
        cv=3,
        stack_method="predict_proba",
        n_jobs=1,
        passthrough=False,
    )


def make_pipeline(seed: int, trees: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(f_classif, k=90)),
            ("scaler", StandardScaler()),
            ("model", make_stack(seed, trees)),
        ]
    )


def fit_leaky_transform(X: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, list[object]]:
    imputer = SimpleImputer(strategy="median")
    selector = SelectKBest(f_classif, k=90)
    scaler = StandardScaler()
    values = imputer.fit_transform(X)
    values = selector.fit_transform(values, y)
    values = scaler.fit_transform(values)
    return values, [imputer, selector, scaler]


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
        "errors": int(np.sum(predictions != y)),
        "n_test": int(len(y)),
    }


def evaluate_split(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
    trees: int,
    leaky_values: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    if leaky_values is None:
        model = make_pipeline(seed, trees)
        model.fit(X.iloc[train_idx], y[train_idx])
        scores = model.predict_proba(X.iloc[test_idx])[:, 1]
    else:
        model = make_stack(seed, trees)
        model.fit(leaky_values[train_idx], y[train_idx])
        scores = model.predict_proba(leaky_values[test_idx])[:, 1]
    return metrics(y[test_idx], scores), scores


def mean_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, sd, mean - half, mean + half


def summarize(protocol_rows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol, group in protocol_rows.groupby("protocol", sort=False):
        row: dict[str, object] = {"protocol": protocol, "n_evaluations": len(group)}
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
        row["errors_mean"] = float(group["errors"].mean())
        row["n_test_mean"] = float(group["n_test"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(path: Path, summary: pd.DataFrame, shopping: pd.DataFrame, runtime: float) -> None:
    order = [
        "holdout_70_30_honest",
        "holdout_70_30_leaky",
        "holdout_80_20_honest",
        "holdout_80_20_leaky",
        "cv5_honest",
        "cv5_leaky",
        "repeated_10x5_honest",
        "split_shopping_100x_80_20",
        "hitaf_nested_reference",
    ]
    lines = [
        "# Protokol Duyarlılığı Sonuçları",
        "",
        "Aynı sabit stacking modeli farklı değerlendirme protokollerinde çalıştırılmıştır. `Leaky` ve `split_shopping` sonuçları geçerli performans tahmini değildir.",
        "",
        "| Protokol | Accuracy | ROC-AUC | Balanced accuracy | Macro-F1 | Ortalama hata / test N | Geçerlilik |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for protocol in order:
        row = summary[summary["protocol"] == protocol].iloc[0]
        validity = "Geçerli ana karşılaştırma" if protocol == "hitaf_nested_reference" else (
            "Dürüst fakat sınırlı" if "honest" in protocol else "Geçersiz/iyimser"
        )
        lines.append(
            f"| {protocol} | {row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f} | "
            f"{row['roc_auc_mean']:.3f} | {row['balanced_accuracy_mean']:.3f} | "
            f"{row['macro_f1_mean']:.3f} | {row['errors_mean']:.1f} / {row['n_test_mean']:.1f} | {validity} |"
        )
    best = shopping.sort_values(["accuracy", "roc_auc"], ascending=[False, False]).iloc[0]
    shopping_mean = float(shopping["accuracy"].mean())
    shopping_sd = float(shopping["accuracy"].std(ddof=1))
    shopping_min = float(shopping["accuracy"].min())
    shopping_max = float(shopping["accuracy"].max())
    lines.extend(
        [
            "",
            "## Split-shopping deneyi",
            "",
            f"100 aday 80/20 bölüm arasından test sonucu görüldükten sonra seçilen en iyi seed **{int(best['seed'])}**; accuracy **{best['accuracy']:.3f}**, ROC-AUC **{best['roc_auc']:.3f}**, hata **{int(best['errors'])}/{int(best['n_test'])}**.",
            "",
            "Bu değer model seçimi sırasında test etiketlerinin dolaylı kullanılmasıyla elde edilmiştir ve yayınlanabilir genelleme performansı değildir.",
            "",
            f"Yüz farklı dürüst-preprocessing bölümünün ortalama accuracy'si **{shopping_mean:.3f}**, SD değeri **{shopping_sd:.3f}** ve min–maks aralığı **{shopping_min:.3f}–{shopping_max:.3f}** olmuştur. Bu dağılım, tek holdout sonucunun test bölümünün zorluğuna güçlü biçimde bağlı olduğunu gösterir.",
            "",
            "## Protokol etkisinin büyüklüğü",
            "",
            "- Full-data ANOVA, dürüst karşılıklarına göre holdout ve 5-fold sonuçlarını iyimserleştirmiştir.",
            "- Split-shopping, aynı sabit modelin ortalama 80/20 sonucundan yalnız en yüksek test bölümünü seçerek yaklaşık 12 yüzde puanlık görünür artış üretmiştir.",
            "- Önceden kilitlenmiş nested HiTAF ana bilimsel sonuç olarak kalmalıdır.",
            "",
            "## Bilimsel yorum",
            "",
            "- Tek holdout sonuçları test bölümüne yüksek ölçüde duyarlıdır.",
            "- Full-data ANOVA, test etiketlerinden özellik seçimine bilgi taşıdığı için iyimserdir.",
            "- Çok sayıda test bölümü arasından en yüksek sonucu seçmek, preprocessing her bölümde dürüst olsa bile test-set overfitting oluşturur.",
            "- Ana sonuç olarak yalnız önceden kilitlenmiş tekrarlı nested HiTAF kullanılmalıdır.",
            "- Bu deney yüksek accuracy bildiren belirli bir çalışmada mutlaka seed seçimi veya leakage bulunduğunu kanıtlamaz; yalnız bu ölçekte sonuçların protokol kusurlarıyla kolayca oluşabildiğini gösterir.",
            "",
            f"Çalışma süresi: {runtime:.1f} dakika.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    data_path = Path(args.data).resolve()
    output_dir = Path(args.output_dir).resolve()
    report_path = Path(args.report).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, y, _, _ = load_data(data_path)
    X = frame.drop(columns=["ID", "class"])
    leaky_values, _ = fit_leaky_transform(X, y)
    rows = []

    def record(protocol: str, evaluation: int, result: dict[str, float], seed: int) -> None:
        rows.append({"protocol": protocol, "evaluation": evaluation, "seed": seed, **result})

    for test_size, name in ((0.30, "70_30"), (0.20, "80_20")):
        train, test = train_test_split(
            np.arange(len(y)), test_size=test_size, stratify=y, random_state=args.seed
        )
        honest, _ = evaluate_split(X, y, train, test, args.seed, args.trees)
        leaky, _ = evaluate_split(X, y, train, test, args.seed, args.trees, leaky_values)
        record(f"holdout_{name}_honest", 1, honest, args.seed)
        record(f"holdout_{name}_leaky", 1, leaky, args.seed)

    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    for fold, (train, test) in enumerate(cv.split(X, y), 1):
        honest, _ = evaluate_split(X, y, train, test, args.seed + fold, args.trees)
        leaky, _ = evaluate_split(X, y, train, test, args.seed + fold, args.trees, leaky_values)
        record("cv5_honest", fold, honest, args.seed)
        record("cv5_leaky", fold, leaky, args.seed)

    for repetition in range(1, args.repeats + 1):
        seed = args.seed + repetition - 1
        cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=seed)
        pooled_y = []
        pooled_scores = []
        for fold, (train, test) in enumerate(cv.split(X, y), 1):
            result, scores = evaluate_split(X, y, train, test, seed * 100 + fold, args.trees)
            pooled_y.extend(y[test])
            pooled_scores.extend(scores)
        record(
            "repeated_10x5_honest",
            repetition,
            metrics(np.asarray(pooled_y), np.asarray(pooled_scores)),
            seed,
        )
        print(f"repeated_cv={repetition}/{args.repeats}", flush=True)

    shopping_rows = []
    for seed in range(args.split_shopping_seeds):
        train, test = train_test_split(
            np.arange(len(y)), test_size=0.20, stratify=y, random_state=seed
        )
        result, _ = evaluate_split(X, y, train, test, seed, args.trees)
        shopping_rows.append({"seed": seed, **result})
        if (seed + 1) % 10 == 0:
            print(f"split_shopping={seed + 1}/{args.split_shopping_seeds}", flush=True)
    shopping = pd.DataFrame(shopping_rows)
    best = shopping.sort_values(["accuracy", "roc_auc"], ascending=[False, False]).iloc[0]
    record(
        "split_shopping_100x_80_20",
        1,
        {metric: float(best[metric]) for metric in METRICS} | {"errors": int(best["errors"]), "n_test": int(best["n_test"])},
        int(best["seed"]),
    )

    hitaf = pd.read_csv(args.hitaf_repetitions)
    hitaf = hitaf[hitaf["model"] == "hitaf_ad"]
    for _, row in hitaf.iterrows():
        result = {metric: float(row[metric]) for metric in METRICS}
        result.update({"errors": (1 - float(row["accuracy"])) * 174, "n_test": 174})
        record("hitaf_nested_reference", int(row["repetition"]), result, args.seed + int(row["repetition"]) - 1)

    protocol_rows = pd.DataFrame(rows)
    summary = summarize(protocol_rows)
    runtime = (time.time() - started) / 60
    protocol_rows.to_csv(output_dir / "protocol_evaluations.csv", index=False)
    shopping.to_csv(output_dir / "split_shopping.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_sha256": sha256(data_path),
        "seed": args.seed,
        "repeats": args.repeats,
        "cv_folds": args.cv_folds,
        "split_shopping_seeds": args.split_shopping_seeds,
        "trees": args.trees,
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
    write_report(report_path, summary, shopping, runtime)
    print(f"Completed in {runtime:.1f} minutes. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
