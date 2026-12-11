"""Derive reviewer-requested statistics from existing held-out predictions.

This script does not refit any predictive model. It computes participant-pooled
decomposition statistics, a Nadeau--Bengio corrected repeated-CV comparison,
and descriptive calibration intercept/slope values from archived outer-test
predictions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reviewer_revision"


def participant_auc(path: Path, model: str) -> float:
    frame = pd.read_csv(path)
    frame = frame.loc[frame["model"] == model]
    pooled = frame.groupby("participant_id", as_index=False).agg(
        y_true=("y_true", "first"), y_score=("y_score", "mean")
    )
    return float(roc_auc_score(pooled["y_true"], pooled["y_score"]))


def corrected_repeated_cv_test() -> dict[str, float]:
    baseline = pd.read_csv(ROOT / "results" / "baselines" / "fold_metrics.csv")
    td = pd.read_csv(ROOT / "results" / "ca_hitaf_factorial" / "fold_metrics.csv")
    baseline = baseline.loc[baseline["model"] == "random_forest", ["repetition", "outer_fold", "roc_auc"]]
    td = td.loc[td["model"] == "no_global", ["repetition", "outer_fold", "roc_auc"]]
    merged = td.merge(baseline, on=["repetition", "outer_fold"], suffixes=("_td", "_rf"))
    diff = (merged["roc_auc_td"] - merged["roc_auc_rf"]).to_numpy(float)
    repeats = int(merged["repetition"].nunique())
    folds = int(merged["outer_fold"].nunique())
    n = len(diff)
    correction = 1.0 / n + 1.0 / (folds - 1)
    variance = float(np.var(diff, ddof=1))
    se = float(np.sqrt(correction * variance))
    t_value = float(np.mean(diff) / se)
    p_value = float(2 * stats.t.sf(abs(t_value), df=n - 1))
    critical = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "n_fold_differences": n,
        "repeats": repeats,
        "folds": folds,
        "mean_auc_difference": float(np.mean(diff)),
        "corrected_standard_error": se,
        "corrected_ci95_low": float(np.mean(diff) - critical * se),
        "corrected_ci95_high": float(np.mean(diff) + critical * se),
        "t": t_value,
        "df": n - 1,
        "p_two_sided": p_value,
        "correction_factor": correction,
    }


def calibration_rows(path: Path, models: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    rows: list[dict[str, float | int | str]] = []
    for model in models:
        model_frame = frame.loc[frame["model"] == model]
        for repetition, group in model_frame.groupby("repetition"):
            p = np.clip(group["y_score"].to_numpy(float), 1e-5, 1 - 1e-5)
            logit = np.log(p / (1 - p)).reshape(-1, 1)
            y = group["y_true"].to_numpy(int)
            fit = LogisticRegression(C=1e6, solver="lbfgs", max_iter=10000)
            fit.fit(logit, y)
            rows.append(
                {
                    "model": model,
                    "repetition": int(repetition),
                    "calibration_intercept": float(fit.intercept_[0]),
                    "calibration_slope": float(fit.coef_[0, 0]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    baseline_predictions = ROOT / "results" / "baselines" / "predictions.csv"
    factorial_predictions = ROOT / "results" / "ca_hitaf_factorial" / "predictions.csv"
    participant = pd.read_csv(ROOT / "results" / "essential_controls" / "participant_level_performance.csv")

    rf_auc = participant_auc(baseline_predictions, "random_forest")
    td_auc = float(participant.loc[participant["model"] == "no_global", "roc_auc"].iloc[0])
    random_auc = participant.loc[participant["model"].str.startswith("random_partition_"), "roc_auc"]
    random_mean = float(random_auc.mean())
    random_sd = float(random_auc.std(ddof=1))
    total_gain = td_auc - rf_auc
    generic_gain = random_mean - rf_auc
    semantic_increment = td_auc - random_mean
    decomposition = {
        "random_forest_participant_auc": rf_auc,
        "random_partition_mean_auc": random_mean,
        "random_partition_sd_auc": random_sd,
        "semantic_td_hitaf_participant_auc": td_auc,
        "rf_to_random_gain": generic_gain,
        "random_to_semantic_gain": semantic_increment,
        "rf_to_semantic_total_gain": total_gain,
        "generic_fraction_of_total": generic_gain / total_gain,
        "semantic_fraction_of_total": semantic_increment / total_gain,
        "semantic_vs_random_z": semantic_increment / random_sd,
        "semantic_percentile_among_random_controls": 100.0,
        "empirical_p_one_sided": 1.0 / (len(random_auc) + 1),
        "n_random_partitions": int(len(random_auc)),
        "interpretation": "Descriptive decomposition only; RF uses fold-wise ANOVA selection whereas random grouped ensembles use all 450 predictors.",
    }

    calibration = pd.concat(
        [
            calibration_rows(baseline_predictions, ["random_forest"]),
            calibration_rows(factorial_predictions, ["ca_hitaf_full", "no_global"]),
        ],
        ignore_index=True,
    )
    calibration.to_csv(OUT / "calibration_intercept_slope_by_repetition.csv", index=False)
    calibration_summary = calibration.groupby("model", as_index=False).agg(
        intercept_mean=("calibration_intercept", "mean"),
        intercept_sd=("calibration_intercept", "std"),
        slope_mean=("calibration_slope", "mean"),
        slope_sd=("calibration_slope", "std"),
    )
    calibration_summary.to_csv(OUT / "calibration_intercept_slope_summary.csv", index=False)

    output = {
        "decomposition": decomposition,
        "nadeau_bengio_random_forest_comparison": corrected_repeated_cv_test(),
    }
    (OUT / "reviewer_statistics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(calibration_summary.to_string(index=False))


if __name__ == "__main__":
    main()
