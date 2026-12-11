"""Locked branch ablation and descriptive error analysis for CA-HiTAF."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from train_adatask import load_data, task_probability_matrices
from train_ca_hitaf import (
    descriptor_columns,
    fusion_features,
    group_probability_matrices,
    select_fusion,
)
from train_hitaf import global_probabilities, mean_ci, metrics, repetition_table, summarize


VARIANTS = (
    "ca_hitaf_full",
    "no_descriptor",
    "no_task",
    "no_global",
    "task_only",
    "descriptor_only",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--output-dir", default="results/ca_hitaf_ablation")
    parser.add_argument("--report", default="CA_HITAF_ABLATION_RESULTS.md")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--expert-trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def selected_features(
    variant: str,
    global_p: np.ndarray,
    task_p: np.ndarray,
    descriptor_p: np.ndarray,
) -> np.ndarray:
    if variant == "ca_hitaf_full":
        return fusion_features(global_p, task_p, descriptor_p)
    if variant == "no_descriptor":
        # Use a zero-column third branch and construct the two-family features explicitly.
        means = [global_p.mean(axis=1), task_p.mean(axis=1)]
        family = []
        for values in (global_p, task_p):
            family.extend(
                [
                    np.log(np.clip(values, 1e-5, 1 - 1e-5) / (1 - np.clip(values, 1e-5, 1 - 1e-5))),
                    np.column_stack(
                        [
                            values.mean(axis=1), values.std(axis=1),
                            values.max(axis=1) - values.min(axis=1),
                            (values >= 0.5).mean(axis=1),
                            np.abs(values.mean(axis=1) - 0.5),
                        ]
                    ),
                ]
            )
        return np.column_stack([*family, np.abs(means[0] - means[1])])
    if variant == "no_task":
        return selected_features("no_descriptor", global_p, descriptor_p, task_p[:, :0])
    if variant == "no_global":
        return selected_features("no_descriptor", task_p, descriptor_p, global_p[:, :0])
    if variant in {"task_only", "descriptor_only"}:
        values = task_p if variant == "task_only" else descriptor_p
        p = np.clip(values, 1e-5, 1 - 1e-5)
        return np.column_stack(
            [
                np.log(p / (1 - p)),
                values.mean(axis=1),
                values.std(axis=1),
                values.max(axis=1) - values.min(axis=1),
                (values >= 0.5).mean(axis=1),
                np.abs(values.mean(axis=1) - 0.5),
            ]
        )
    raise ValueError(f"Unknown variant: {variant}")


def participant_error_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (participant_id, model), group in predictions.groupby(["participant_id", "model"]):
        y_true = int(group["y_true"].iloc[0])
        scores = group["y_score"].to_numpy(dtype=float)
        predicted = (scores >= 0.5).astype(int)
        rows.append(
            {
                "participant_id": participant_id,
                "model": model,
                "y_true": y_true,
                "n_predictions": len(group),
                "error_rate": float(np.mean(predicted != y_true)),
                "mean_score": float(scores.mean()),
                "score_sd": float(scores.std(ddof=1)),
                "mean_margin": float(np.abs(scores - 0.5).mean()),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    repetitions: pd.DataFrame,
    participant_errors: pd.DataFrame,
    runtime: float,
) -> None:
    indexed = summary.set_index("model")
    full = indexed.loc["ca_hitaf_full"]
    paired = repetitions.pivot(index="repetition", columns="model", values="roc_auc")
    primary = paired["ca_hitaf_full"] - paired["no_descriptor"]
    diff_mean, diff_sd, diff_low, diff_high = mean_ci(primary.to_numpy())
    full_errors = participant_errors[participant_errors["model"] == "ca_hitaf_full"]
    always_wrong = int((full_errors["error_rate"] == 1.0).sum())
    majority_wrong = int((full_errors["error_rate"] >= 0.5).sum())
    never_wrong = int((full_errors["error_rate"] == 0.0).sum())
    lines = [
        "# CA-HiTAF Ablasyon ve Hata Analizi Sonuçları",
        "",
        "## Ablasyon performansı",
        "",
        "| Varyant | ROC-AUC | Accuracy | Balanced accuracy | PR-AUC | Brier | ΔAUC (full'a göre) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['model']} | {row['roc_auc_mean']:.3f} | {row['accuracy_mean']:.3f} | "
            f"{row['balanced_accuracy_mean']:.3f} | {row['pr_auc_mean']:.3f} | {row['brier_mean']:.3f} | "
            f"{row['roc_auc_mean'] - full['roc_auc_mean']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Birincil descriptor katkısı",
            "",
            f"Full − no_descriptor tekrar-düzeyi ROC-AUC farkı: **{diff_mean:+.4f} ± {diff_sd:.4f}**, "
            f"%95 t-aralığı **[{diff_low:+.4f}, {diff_high:+.4f}]**.",
            "",
            f"- Ortalama fark pozitif: **{'Evet' if diff_mean > 0 else 'Hayır'}**.",
            f"- Aralığın alt sınırı pozitif: **{'Evet' if diff_low > 0 else 'Hayır'}**.",
            "",
            "## Hata yoğunlaşması",
            "",
            f"CA-HiTAF full için {never_wrong} katılımcı on tekrarın hiçbirinde yanlış sınıflandırılmadı; "
            f"{majority_wrong} katılımcı tekrarların en az yarısında, {always_wrong} katılımcı ise bütün tekrarlarında yanlış sınıflandırıldı.",
            "",
            "Katılımcı-düzeyi hata tablosu `participant_error_profiles.csv` dosyasındadır. Bu desenler yeni model ayarlamak için kullanılmamış, yalnız betimleyici olarak raporlanmıştır.",
            "",
            "## Bilimsel not",
            "",
            "Ablasyonlar aynı outer splitleri ve aynı uzman üretim sürecini kullanır. Tekrarlar aynı katılımcılara dayandığından güven aralıkları bağımsız dış-kohort belirsizliği değildir.",
            "",
            f"Toplam çalışma süresi: {runtime:.1f} dakika.",
            "",
            "Ablasyon ve hata analizi burada tamamlanmıştır; sonuç görülerek yeni varyant çalıştırılmamıştır.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, y, participant_ids, task_columns = load_data(Path(args.data).resolve())
    descriptor_groups = descriptor_columns(frame)
    X = frame.drop(columns=["ID", "class"])
    prediction_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []

    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=seed)
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):
            fold_seed = seed * 100 + outer_fold
            global_oof, global_test, _ = global_probabilities(
                X, y, train_idx, test_idx, args.inner_folds, fold_seed, args.jobs
            )
            task_oof, task_test = task_probability_matrices(
                frame, y, train_idx, test_idx, task_columns, args.inner_folds,
                fold_seed + 30000, args.expert_trees, args.jobs,
            )
            descriptor_oof, descriptor_test = group_probability_matrices(
                frame, y, train_idx, test_idx, descriptor_groups, args.inner_folds,
                fold_seed + 60000, args.expert_trees, args.jobs,
            )
            fold_message = []
            for variant in VARIANTS:
                train_features = selected_features(variant, global_oof, task_oof, descriptor_oof)
                test_features = selected_features(variant, global_test, task_test, descriptor_test)
                fusion, params, inner_auc = select_fusion(
                    train_features, y[train_idx], args.inner_folds, fold_seed, args.jobs
                )
                scores = np.clip(fusion.predict_proba(test_features)[:, 1], 1e-5, 1 - 1e-5)
                fold_metric = metrics(y[test_idx], scores)
                fold_rows.append(
                    {
                        "model": variant, "repetition": repetition, "seed": seed,
                        "outer_fold": outer_fold, "fusion_params": json.dumps(params, sort_keys=True),
                        "fusion_inner_auc": inner_auc, **fold_metric,
                    }
                )
                for local, global_index in enumerate(test_idx):
                    prediction_rows.append(
                        {
                            "model": variant, "repetition": repetition, "seed": seed,
                            "outer_fold": outer_fold, "participant_id": participant_ids[global_index],
                            "y_true": int(y[global_index]), "y_score": float(scores[local]),
                            "y_pred": int(scores[local] >= 0.5),
                        }
                    )
                fold_message.append(f"{variant}={fold_metric['roc_auc']:.3f}")
            print(
                f"repeat={repetition}/{args.repeats} fold={outer_fold}/{args.outer_folds} "
                + " ".join(fold_message), flush=True,
            )

    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)
    repetitions = pd.concat(
        [repetition_table(group, model) for model, group in predictions.groupby("model", sort=False)],
        ignore_index=True,
    )
    summary = summarize(repetitions)
    participant_errors = participant_error_table(predictions)
    paired = repetitions.pivot(index="repetition", columns="model", values="roc_auc").reset_index()
    runtime = (time.time() - started) / 60
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_auc.csv", index=False)
    participant_errors.to_csv(output_dir / "participant_error_profiles.csv", index=False)
    config = {
        "variants": VARIANTS, "repeats": args.repeats, "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds, "seed_start": args.seed_start,
        "expert_trees": args.expert_trees, "decision_threshold": 0.5,
        "runtime_minutes": runtime,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(Path(args.report).resolve(), summary, repetitions, participant_errors, runtime)
    print(f"Completed in {runtime:.1f} minutes. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()

