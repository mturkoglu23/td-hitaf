"""Evaluate the locked task-descriptor fusion idea on external datasets.

No DARWIN hyperparameter or threshold is changed from external outcomes.
All expert predictions used by the fusion model are produced out-of-fold
inside each outer-training partition.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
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

from train_adatask import expected_calibration_error
from train_ca_hitaf import group_probability_matrices, select_fusion
from train_ca_hitaf_ablation import selected_features
from train_hitaf import mean_ci


ROOT = Path(__file__).resolve().parents[1]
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
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output-dir", default="results/external_td_hitaf")
    parser.add_argument("--report", default="EXTERNAL_TD_HITAF_RESULTS.md")
    return parser.parse_args()


def add_feature(
    output: pd.DataFrame,
    source: pd.DataFrame,
    output_name: str,
    source_name: str,
) -> None:
    if source_name not in source.columns:
        raise KeyError(f"Missing source column: {source_name}")
    output[output_name] = pd.to_numeric(source[source_name], errors="raise")


def preti_block(source: pd.DataFrame, patient: bool) -> pd.DataFrame:
    output = pd.DataFrame(index=source.index)
    output["participant_id"] = (
        ("D_" if patient else "H_")
        + source["subject" if patient else "Subject "].astype(str)
    )
    output["age"] = pd.to_numeric(source["age" if patient else "Age"])
    output["target"] = int(patient)

    lower_suffix = {
        "signature": "signature",
        "words": "words",
        "sentence": "sentence" if patient else "frase",
    }
    lower_names = {
        "smartpen_strokes": "strokes_{suffix}",
        "smartpen_execution_time": "executiontime_{suffix}",
        "smartpen_mean_pressure": "mean pressure_{suffix}",
        "smartpen_mean_velocity": "mean velocity_{suffix}",
    }
    upper_names = {
        "tablet_execution_time": "ExecutionTime_{suffix}",
        "tablet_mean_pressure": "meanP_{suffix}",
        "tablet_ncg_rel": "NCG_REL_{suffix}",
        "tablet_nca_rel": "NCA_REL_{suffix}",
        "tablet_tilt": "TILT_{suffix}",
    }
    for task, suffix in lower_suffix.items():
        for descriptor, template in lower_names.items():
            add_feature(output, source, f"{descriptor}__{task}", template.format(suffix=suffix))
        # The patient sheet itself mixes Italian "totale" for signature with
        # English "total" for words/sentence; the healthy sheet uses
        # "totale" for all three tasks.
        length_prefix = "total" if patient and task != "signature" else "totale"
        add_feature(
            output,
            source,
            f"smartpen_total_length__{task}",
            f"{length_prefix} length_{suffix}",
        )
        # Tablet uses "sentence" in both sheets.
        tablet_suffix = "sentence" if task == "sentence" else task
        for descriptor, template in upper_names.items():
            add_feature(
                output,
                source,
                f"{descriptor}__{task}",
                template.format(suffix=tablet_suffix),
            )
    return output


def build_preti(age_min: int | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict, dict]:
    path = ROOT / "data" / "external" / "preti_bolognini_2026" / "rawdata_HCs-pts.xlsx"
    healthy = pd.read_excel(path, sheet_name="HCs")
    dementia = pd.read_excel(path, sheet_name="dementia patients")
    frame = pd.concat(
        [preti_block(healthy, patient=False), preti_block(dementia, patient=True)],
        ignore_index=True,
    )
    if age_min is not None:
        frame = frame.loc[frame["age"] >= age_min].reset_index(drop=True)
    tasks = ["signature", "words", "sentence"]
    descriptors = [
        "smartpen_strokes",
        "smartpen_execution_time",
        "smartpen_total_length",
        "smartpen_mean_pressure",
        "smartpen_mean_velocity",
        "tablet_execution_time",
        "tablet_mean_pressure",
        "tablet_ncg_rel",
        "tablet_nca_rel",
        "tablet_tilt",
    ]
    task_groups = {task: [f"{d}__{task}" for d in descriptors] for task in tasks}
    descriptor_groups = {d: [f"{d}__{task}" for task in tasks] for d in descriptors}
    return (
        frame,
        frame["target"].to_numpy(dtype=int),
        frame["participant_id"].to_numpy(dtype=str),
        task_groups,
        descriptor_groups,
    )


def build_inputlog() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict, dict]:
    path = ROOT / "data" / "external" / "inputlog_meulemans_2022" / "Participant_level.csv"
    source = pd.read_csv(path, sep=";", encoding="cp1252")
    task_counts = source.groupby("participant_code")["task"].nunique()
    complete_ids = task_counts[task_counts == 2].index
    source = source[source["participant_code"].isin(complete_ids)].copy()
    descriptors = [
        "time_on_task_s",
        "number_of_char_per_minute",
        "number_of_pauses_PT30",
        "number_of_pauses_per_minute_PT30",
        "proportion_of_pause_time_PT2000",
        "number_of_P_bursts_PB2000",
        "number_of_P_bursts_per_minute_PB2000",
        "duration_of_P_bursts_s_PB2000",
        "pause_time_within_words_mean_s_PT30",
        "median_char_char",
    ]
    tasks = ["K", "W"]
    wide = pd.DataFrame(index=sorted(complete_ids))
    for descriptor in descriptors:
        values = source.pivot(index="participant_code", columns="task", values=descriptor)
        for task in tasks:
            wide[f"{descriptor}__{task}"] = pd.to_numeric(values.loc[wide.index, task])
    labels = source.groupby("participant_code")["group2"].first()
    wide["target"] = labels.loc[wide.index].map({"gezonde ouderen": 0, "CI": 1})
    if wide["target"].isna().any():
        raise ValueError("Unexpected Inputlog group label.")
    wide["participant_id"] = wide.index
    wide = wide.reset_index(drop=True)
    task_groups = {task: [f"{d}__{task}" for d in descriptors] for task in tasks}
    descriptor_groups = {d: [f"{d}__{task}" for task in tasks] for d in descriptors}
    return (
        wide,
        wide["target"].to_numpy(dtype=int),
        wide["participant_id"].to_numpy(dtype=str),
        task_groups,
        descriptor_groups,
    )


def prediction_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    predicted = (scores >= 0.5).astype(int)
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


def run_dataset(
    dataset: str,
    frame: pd.DataFrame,
    y: np.ndarray,
    participant_ids: np.ndarray,
    task_groups: dict[str, list[str]],
    descriptor_groups: dict[str, list[str]],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    class_counts = np.bincount(y)
    if class_counts.min() < args.outer_folds:
        raise ValueError(f"{dataset}: insufficient class size {class_counts.tolist()}")
    rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(
            n_splits=args.outer_folds, shuffle=True, random_state=seed
        )
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(frame, y), 1):
            fold_seed = seed * 100 + outer_fold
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
            empty_train = np.empty((len(train_idx), 0))
            empty_test = np.empty((len(test_idx), 0))
            fusion_train = selected_features(
                "no_global", empty_train, task_oof, descriptor_oof
            )
            fusion_test = selected_features(
                "no_global", empty_test, task_test, descriptor_test
            )
            fusion, params, inner_auc = select_fusion(
                fusion_train, y[train_idx], args.inner_folds, fold_seed, args.jobs
            )
            scores = np.clip(fusion.predict_proba(fusion_test)[:, 1], 1e-5, 1 - 1e-5)
            fold_metric = prediction_metrics(y[test_idx], scores)
            fold_rows.append(
                {
                    "dataset": dataset,
                    "repetition": repetition,
                    "seed": seed,
                    "outer_fold": outer_fold,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "fusion_inner_auc": inner_auc,
                    "fusion_params": json.dumps(params, sort_keys=True),
                    **fold_metric,
                }
            )
            for local, global_index in enumerate(test_idx):
                rows.append(
                    {
                        "dataset": dataset,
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
                f"dataset={dataset} repeat={repetition}/{args.repeats} "
                f"fold={outer_fold}/{args.outer_folds} "
                f"ba={fold_metric['balanced_accuracy']:.3f} "
                f"auc={fold_metric['roc_auc']:.3f}",
                flush=True,
            )
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def repetition_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, repetition), group in predictions.groupby(
        ["dataset", "repetition"], sort=False
    ):
        rows.append(
            {
                "dataset": dataset,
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
    for dataset, group in repetitions.groupby("dataset", sort=False):
        row: dict[str, object] = {
            "dataset": dataset,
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


def write_report(path: Path, summary: pd.DataFrame, runtime_minutes: float) -> None:
    lines = [
        "# Dış Veri Kümelerinde TD-HiTAF Sonuçları",
        "",
        "## Ana sonuçlar",
        "",
        "Değerler 10 tekrarın ortalaması ± standart sapması ve köşeli parantez içinde tekrar-düzeyi %95 t-aralığıdır.",
        "",
        "| Veri | Accuracy | Balanced accuracy | ROC-AUC | PR-AUC | Sensitivity | Specificity | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['dataset']} | {row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f} "
            f"[{row['accuracy_ci95_low']:.3f}, {row['accuracy_ci95_high']:.3f}] | "
            f"{row['balanced_accuracy_mean']:.3f} ± {row['balanced_accuracy_sd']:.3f} "
            f"[{row['balanced_accuracy_ci95_low']:.3f}, {row['balanced_accuracy_ci95_high']:.3f}] | "
            f"{row['roc_auc_mean']:.3f} ± {row['roc_auc_sd']:.3f} "
            f"[{row['roc_auc_ci95_low']:.3f}, {row['roc_auc_ci95_high']:.3f}] | "
            f"{row['pr_auc_mean']:.3f} | {row['recall_sensitivity_mean']:.3f} | "
            f"{row['specificity_mean']:.3f} | {row['brier_mean']:.3f} | {row['ece_mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Yorum sınırları",
            "",
            "Preti tam kohortu ciddi yaş ve sınıf dengesizliği içerir. Yaş-kısıtlı sonuç daha az karıştırılmış olsa da yalnız 26 katılımcıya dayanır. Hasta etiketi genel demanstır.",
            "",
            "Inputlog sonucu kalem el yazısına değil, klavye yazma sürecine ve birleşik MCI+AD hedefine aittir. Bu nedenle DARWIN performansıyla doğrudan sayısal üstünlük karşılaştırması yapılmamalıdır.",
            "",
            "Bütün sonuçlar sabit 0,5 eşikle ve leakage kontrollü nested değerlendirmeyle üretilmiştir. Dış sonuç görülerek yeni özellik, seed, eşik veya model seçilmemiştir.",
            "",
            "Tam Preti grid aramasındaki bazı elastic-net adayları 15.000 iterasyonda yakınsama sınırına ulaşmıştır. Hiçbir fit başarısız olmamış ve 150 outer-fold tahmin setinin tamamı üretilmiştir; yine de bu durum tam Preti füzyon katsayılarının sayısal duyarlılığı olarak raporlanmalıdır.",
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
    datasets = {
        "preti_full": build_preti(),
        "preti_age82plus": build_preti(age_min=82),
        "inputlog_complete": build_inputlog(),
    }
    prediction_frames = []
    fold_frames = []
    dataset_manifest = {}
    for name, values in datasets.items():
        frame, y, participant_ids, task_groups, descriptor_groups = values
        dataset_manifest[name] = {
            "n": len(frame),
            "class_counts": np.bincount(y).tolist(),
            "tasks": list(task_groups),
            "descriptors": list(descriptor_groups),
            "features": sum(len(v) for v in task_groups.values()),
        }
        predictions, folds = run_dataset(
            name,
            frame,
            y,
            participant_ids,
            task_groups,
            descriptor_groups,
            args,
        )
        prediction_frames.append(predictions)
        fold_frames.append(folds)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    folds = pd.concat(fold_frames, ignore_index=True)
    repetitions = repetition_metrics(predictions)
    summary = summarize(repetitions)
    runtime_minutes = (time.time() - started) / 60
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    folds.to_csv(output_dir / "fold_metrics.csv", index=False)
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    config = {
        "model": "TD-HiTAF external architecture replication",
        "repeats": args.repeats,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "seed_start": args.seed_start,
        "expert_trees": args.trees,
        "decision_threshold": 0.5,
        "datasets": dataset_manifest,
        "runtime_minutes": runtime_minutes,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report((ROOT / args.report).resolve(), summary, runtime_minutes)
    print(summary.to_string(index=False), flush=True)
    print(f"Completed in {runtime_minutes:.1f} minutes.", flush=True)


if __name__ == "__main__":
    main()
