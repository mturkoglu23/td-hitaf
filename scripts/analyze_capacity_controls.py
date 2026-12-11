"""Participant-level paired analysis for the post-review capacity controls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_essential_controls import aggregate_predictions, holm, paired_compare, performance


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    output = ROOT / "results/capacity_controls"
    td = pd.read_csv(ROOT / "results/ca_hitaf_factorial/predictions.csv")
    td = td[td.model == "no_global"].copy()
    td["model"] = "td_hitaf"
    baseline = pd.read_csv(ROOT / "results/baselines/predictions.csv")
    baseline = baseline[baseline.model == "random_forest"].copy()
    baseline["model"] = "random_forest_anova"
    hitaf = pd.read_csv(ROOT / "results/hitaf/predictions.csv")
    hitaf = hitaf[hitaf.model == "hitaf_ad"].copy()
    hitaf["model"] = "hitaf_locked"
    capacity = pd.read_csv(output / "predictions.csv")
    all_predictions = pd.concat([td, baseline, hitaf, capacity], ignore_index=True, sort=False)
    participant = aggregate_predictions(all_predictions)
    performance_frame = pd.DataFrame(
        [performance(group) for _, group in participant.groupby("model", sort=False)]
    ).sort_values("roc_auc", ascending=False)
    performance_frame.to_csv(output / "participant_level_performance.csv", index=False)

    reference = participant[participant.model == "td_hitaf"]
    comparators = [
        "random_forest_anova",
        "hitaf_locked",
        "rf_full_450",
        "extra_trees_full_450",
        "rf_capacity_4300",
        "expert_mean_43",
    ]
    rows = []
    for index, comparator in enumerate(comparators):
        rows.append(
            paired_compare(
                reference,
                participant[participant.model == comparator],
                iterations=10000,
                seed=20261210 + index,
            )
        )
    paired = pd.DataFrame(rows)
    paired["auc_p_holm"] = holm(paired.auc_permutation_p)
    paired["mcnemar_p_holm"] = holm(paired.mcnemar_p)
    paired.to_csv(output / "paired_comparisons.csv", index=False)
    metadata = {
        "family": "six participant-level post-review baseline/capacity contrasts",
        "reference": "TD-HiTAF",
        "bootstrap_and_permutation_iterations": 10000,
        "seed_start": 20261210,
        "multiplicity": "Holm adjustment across all six contrasts",
        "note": "Controls were added after external critique and are labelled post-review sensitivity analyses.",
    }
    (output / "analysis_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(performance_frame.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
