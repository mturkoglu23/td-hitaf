"""Analyze the pre-specified essential TD-HiTAF control experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261116)
    return parser.parse_args()


def aggregate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["model", "participant_id", "y_true"], as_index=False)
        .agg(y_score=("y_score", "mean"))
        .sort_values(["model", "participant_id"])
    )


def ece(y: np.ndarray, score: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (score >= low) & (score < high if high < 1 else score <= high)
        if mask.any():
            total += mask.mean() * abs(y[mask].mean() - score[mask].mean())
    return float(total)


def performance(frame: pd.DataFrame) -> dict[str, float | int | str]:
    y = frame.y_true.to_numpy(dtype=int)
    score = frame.y_score.to_numpy(dtype=float)
    pred = score >= 0.5
    return {
        "model": str(frame.model.iloc[0]),
        "n": len(frame),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "brier": brier_score_loss(y, score),
        "ece_10": ece(y, score),
    }


def stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    negative = np.flatnonzero(y == 0)
    positive = np.flatnonzero(y == 1)
    return np.r_[
        rng.choice(negative, len(negative), replace=True),
        rng.choice(positive, len(positive), replace=True),
    ]


def paired_compare(
    reference: pd.DataFrame,
    comparator: pd.DataFrame,
    iterations: int,
    seed: int,
) -> dict[str, float | int | str]:
    merged = reference.merge(
        comparator, on=["participant_id", "y_true"], suffixes=("_reference", "_comparator")
    )
    if len(merged) != len(reference) or len(merged) != len(comparator):
        raise ValueError("Paired comparison does not contain identical participants.")
    y = merged.y_true.to_numpy(dtype=int)
    reference_score = merged.y_score_reference.to_numpy(dtype=float)
    comparator_score = merged.y_score_comparator.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    observed_auc = roc_auc_score(y, reference_score) - roc_auc_score(y, comparator_score)
    observed_accuracy = accuracy_score(y, reference_score >= 0.5) - accuracy_score(
        y, comparator_score >= 0.5
    )
    auc_bootstrap = np.empty(iterations)
    accuracy_bootstrap = np.empty(iterations)
    auc_null = np.empty(iterations)
    for index in range(iterations):
        sampled = stratified_indices(y, rng)
        auc_bootstrap[index] = roc_auc_score(y[sampled], reference_score[sampled]) - roc_auc_score(
            y[sampled], comparator_score[sampled]
        )
        accuracy_bootstrap[index] = accuracy_score(
            y[sampled], reference_score[sampled] >= 0.5
        ) - accuracy_score(y[sampled], comparator_score[sampled] >= 0.5)
        swap = rng.random(len(y)) < 0.5
        first = np.where(swap, comparator_score, reference_score)
        second = np.where(swap, reference_score, comparator_score)
        auc_null[index] = roc_auc_score(y, first) - roc_auc_score(y, second)
    reference_wrong = (reference_score >= 0.5) != y
    comparator_wrong = (comparator_score >= 0.5) != y
    b01 = int((~reference_wrong & comparator_wrong).sum())
    b10 = int((reference_wrong & ~comparator_wrong).sum())
    mcnemar_p = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return {
        "reference": str(reference.model.iloc[0]),
        "comparator": str(comparator.model.iloc[0]),
        "n": len(merged),
        "auc_difference": observed_auc,
        "auc_ci95_low": np.quantile(auc_bootstrap, 0.025),
        "auc_ci95_high": np.quantile(auc_bootstrap, 0.975),
        "auc_permutation_p": (np.sum(np.abs(auc_null) >= abs(observed_auc)) + 1)
        / (iterations + 1),
        "accuracy_difference": observed_accuracy,
        "accuracy_ci95_low": np.quantile(accuracy_bootstrap, 0.025),
        "accuracy_ci95_high": np.quantile(accuracy_bootstrap, 0.975),
        "mcnemar_b01": b01,
        "mcnemar_b10": b10,
        "mcnemar_p": mcnemar_p,
    }


def holm(values: pd.Series) -> np.ndarray:
    p = values.to_numpy(dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, location in enumerate(order):
        running = max(running, (len(p) - rank) * p[location])
        adjusted[location] = min(running, 1.0)
    return adjusted


def load_random_predictions() -> pd.DataFrame:
    files = sorted((ROOT / "results/random_grouping_controls").glob("partition_*/predictions.csv"))
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        if frame.repetition.nunique() == 10 and len(frame) == 1740:
            frames.append(frame)
    if not frames:
        raise FileNotFoundError("No complete random grouping partitions were found.")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    args = parse_args()
    output = ROOT / "results/essential_controls"
    output.mkdir(parents=True, exist_ok=True)

    factorial_raw = pd.read_csv(ROOT / "results/ca_hitaf_factorial/predictions.csv")
    generic_raw = pd.read_csv(ROOT / "results/generic_tuned_stack/predictions.csv")
    random_raw = load_random_predictions()
    factorial = aggregate_predictions(factorial_raw)
    generic = aggregate_predictions(generic_raw)
    random = aggregate_predictions(random_raw)
    all_models = pd.concat([factorial, generic, random], ignore_index=True)

    performance_rows = [performance(group) for _, group in all_models.groupby("model")]
    performance_frame = pd.DataFrame(performance_rows).sort_values("roc_auc", ascending=False)
    performance_frame.to_csv(output / "participant_level_performance.csv", index=False)

    planned_pairs = [
        ("no_global", "generic_tuned_stack", "semantic fusion vs equal generic stacking"),
        ("ca_hitaf_full", "no_descriptor", "descriptor contribution with global branch"),
        ("ca_hitaf_full", "no_task", "task contribution with global branch"),
        ("ca_hitaf_full", "no_global", "global branch contribution with both semantic branches"),
        ("no_global", "task_only", "descriptor contribution without global branch"),
        ("no_global", "descriptor_only", "task contribution without global branch"),
        ("no_descriptor", "task_only", "global contribution with task branch"),
        ("no_task", "descriptor_only", "global contribution with descriptor branch"),
    ]
    paired_rows = []
    for pair_index, (reference_name, comparator_name, hypothesis) in enumerate(planned_pairs):
        reference = all_models[all_models.model == reference_name]
        comparator = all_models[all_models.model == comparator_name]
        result = paired_compare(
            reference, comparator, args.bootstrap_iterations, args.seed + pair_index
        )
        result["hypothesis"] = hypothesis
        paired_rows.append(result)
    paired = pd.DataFrame(paired_rows)
    paired["auc_p_holm"] = holm(paired.auc_permutation_p)
    paired["mcnemar_p_holm"] = holm(paired.mcnemar_p)
    paired.to_csv(output / "planned_paired_comparisons.csv", index=False)

    semantic = all_models[all_models.model == "no_global"]
    random_performance = performance_frame[performance_frame.model.str.startswith("random_partition_")]
    semantic_auc = float(performance_frame.loc[performance_frame.model == "no_global", "roc_auc"].iloc[0])
    semantic_accuracy = float(
        performance_frame.loc[performance_frame.model == "no_global", "accuracy"].iloc[0]
    )
    random_control = random_performance.copy()
    random_control["semantic_minus_random_auc"] = semantic_auc - random_control.roc_auc
    random_control["semantic_minus_random_accuracy"] = semantic_accuracy - random_control.accuracy
    random_control.to_csv(output / "random_partition_performance.csv", index=False)

    median_name = random_control.iloc[(random_control.roc_auc - random_control.roc_auc.median()).abs().argsort()[:1]].model.iloc[0]
    best_name = random_control.iloc[0].model
    random_comparisons = []
    for offset, comparator_name in enumerate([median_name, best_name]):
        result = paired_compare(
            semantic,
            all_models[all_models.model == comparator_name],
            args.bootstrap_iterations,
            args.seed + 100 + offset,
        )
        result["selection"] = "median random partition" if comparator_name == median_name else "best random partition"
        random_comparisons.append(result)
    pd.DataFrame(random_comparisons).to_csv(output / "random_partition_paired_checks.csv", index=False)

    count_auc_at_least = int((random_control.roc_auc >= semantic_auc).sum())
    count_accuracy_at_least = int((random_control.accuracy >= semantic_accuracy).sum())
    random_summary = {
        "n_complete_random_partitions": len(random_control),
        "semantic_auc": semantic_auc,
        "random_auc_mean": random_control.roc_auc.mean(),
        "random_auc_sd": random_control.roc_auc.std(ddof=1),
        "random_auc_min": random_control.roc_auc.min(),
        "random_auc_max": random_control.roc_auc.max(),
        "empirical_auc_p_one_sided": (1 + count_auc_at_least) / (len(random_control) + 1),
        "semantic_accuracy": semantic_accuracy,
        "random_accuracy_mean": random_control.accuracy.mean(),
        "random_accuracy_sd": random_control.accuracy.std(ddof=1),
        "random_accuracy_min": random_control.accuracy.min(),
        "random_accuracy_max": random_control.accuracy.max(),
        "empirical_accuracy_p_one_sided": (1 + count_accuracy_at_least)
        / (len(random_control) + 1),
        "median_random_partition": median_name,
        "best_random_partition": best_name,
    }
    (output / "random_grouping_summary.json").write_text(
        json.dumps(random_summary, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for axis, metric, semantic_value, label in [
        (axes[0], "roc_auc", semantic_auc, "Participant-level ROC-AUC"),
        (axes[1], "accuracy", semantic_accuracy, "Participant-level accuracy"),
    ]:
        axis.hist(random_control[metric], bins=min(10, len(random_control)), color="#8fb9d4", edgecolor="white")
        axis.axvline(semantic_value, color="#b22222", linewidth=2.2, label="Semantic grouping")
        axis.set_xlabel(label)
        axis.set_ylabel("Random partitions")
        axis.legend(frameon=False)
    fig.suptitle("Semantic grouping versus size-matched random partitions")
    fig.tight_layout()
    fig.savefig(output / "semantic_vs_random_grouping.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    run_config = {
        "bootstrap_and_permutation_iterations": args.bootstrap_iterations,
        "seed": args.seed,
        "participant_aggregation": "mean of 10 held-out probabilities per participant",
        "decision_threshold": 0.5,
        "multiplicity": "Holm adjustment across eight pre-specified paired comparisons",
    }
    (output / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(performance_frame.to_string(index=False))
    print(paired.to_string(index=False))
    print(json.dumps(random_summary, indent=2))


if __name__ == "__main__":
    main()
