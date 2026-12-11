"""One size-matched random grouping control for TD-HiTAF with checkpointing."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from train_adatask import load_data
from train_ca_hitaf import group_probability_matrices, select_fusion
from train_ca_hitaf_ablation import selected_features
from train_hitaf import metrics, repetition_table, summarize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/darwin_original/DARWIN/DARWIN.csv")
    parser.add_argument("--output-root", default="results/random_grouping_controls")
    parser.add_argument("--partition-id", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--partition-seed-start", type=int, default=10000)
    parser.add_argument("--expert-trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=8)
    return parser.parse_args()


def make_groups(
    feature_names: list[str], n_groups: int, group_size: int, seed: int, prefix: str
) -> dict[str, list[str]]:
    if n_groups * group_size != len(feature_names):
        raise ValueError("Group dimensions do not cover all features exactly.")
    shuffled = np.random.default_rng(seed).permutation(feature_names).tolist()
    return {
        f"{prefix}_{index + 1:02d}": shuffled[index * group_size:(index + 1) * group_size]
        for index in range(n_groups)
    }


def save_checkpoint(
    predictions: list[dict[str, object]], folds: list[dict[str, object]], output_dir: Path
) -> None:
    pd.DataFrame(predictions).to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame(folds).to_csv(output_dir / "fold_metrics.csv", index=False)


def main() -> None:
    args = parse_args()
    started = time.time()
    output_dir = Path(args.output_root).resolve() / f"partition_{args.partition_id:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, y, participant_ids, _ = load_data(Path(args.data).resolve())
    X = frame.drop(columns=["ID", "class"])
    feature_names = X.columns.tolist()
    partition_seed = args.partition_seed_start + args.partition_id - 1
    branch_a = make_groups(feature_names, 25, 18, partition_seed, "random_task_size")
    branch_b = make_groups(feature_names, 18, 25, partition_seed + 100000, "random_descriptor_size")
    manifest = {
        "partition_id": args.partition_id,
        "partition_seed": partition_seed,
        "branch_a": branch_a,
        "branch_b": branch_b,
    }
    (output_dir / "group_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    prediction_path = output_dir / "predictions.csv"
    fold_path = output_dir / "fold_metrics.csv"
    predictions = pd.read_csv(prediction_path).to_dict("records") if prediction_path.exists() else []
    folds = pd.read_csv(fold_path).to_dict("records") if fold_path.exists() else []
    completed = {(int(row["repetition"]), int(row["outer_fold"])) for row in folds}

    for repetition in range(1, args.repeats + 1):
        seed = args.seed_start + repetition - 1
        outer = StratifiedKFold(
            n_splits=args.outer_folds, shuffle=True, random_state=seed
        )
        for outer_fold, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):
            if (repetition, outer_fold) in completed:
                continue
            fold_seed = seed * 100 + outer_fold
            a_oof, a_test = group_probability_matrices(
                frame, y, train_idx, test_idx, branch_a, args.inner_folds,
                fold_seed + 30000, args.expert_trees, args.jobs,
            )
            b_oof, b_test = group_probability_matrices(
                frame, y, train_idx, test_idx, branch_b, args.inner_folds,
                fold_seed + 60000, args.expert_trees, args.jobs,
            )
            empty_train = np.empty((len(train_idx), 0))
            empty_test = np.empty((len(test_idx), 0))
            train_features = selected_features("no_global", empty_train, a_oof, b_oof)
            test_features = selected_features("no_global", empty_test, a_test, b_test)
            fusion, fusion_params, inner_auc = select_fusion(
                train_features, y[train_idx], args.inner_folds, fold_seed, args.jobs
            )
            scores = np.clip(fusion.predict_proba(test_features)[:, 1], 1e-5, 1 - 1e-5)
            fold_metric = metrics(y[test_idx], scores)
            folds.append(
                {
                    "model": f"random_partition_{args.partition_id:03d}",
                    "partition_id": args.partition_id, "partition_seed": partition_seed,
                    "repetition": repetition, "seed": seed, "outer_fold": outer_fold,
                    "fusion_params": json.dumps(fusion_params, sort_keys=True),
                    "fusion_inner_auc": inner_auc, **fold_metric,
                }
            )
            for local, global_index in enumerate(test_idx):
                predictions.append(
                    {
                        "model": f"random_partition_{args.partition_id:03d}",
                        "partition_id": args.partition_id, "partition_seed": partition_seed,
                        "repetition": repetition, "seed": seed, "outer_fold": outer_fold,
                        "participant_id": participant_ids[global_index],
                        "y_true": int(y[global_index]), "y_score": float(scores[local]),
                        "y_pred": int(scores[local] >= 0.5),
                    }
                )
            save_checkpoint(predictions, folds, output_dir)
            print(
                f"partition={args.partition_id:03d} repeat={repetition}/{args.repeats} "
                f"fold={outer_fold}/{args.outer_folds} auc={fold_metric['roc_auc']:.3f}",
                flush=True,
            )

    prediction_frame = pd.DataFrame(predictions)
    repetitions = repetition_table(
        prediction_frame, f"random_partition_{args.partition_id:03d}"
    )
    summary = summarize(repetitions)
    runtime = (time.time() - started) / 60
    repetitions.to_csv(output_dir / "repetition_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    config = vars(args) | {
        "partition_seed": partition_seed, "runtime_minutes": runtime,
        "grouping": "two independent complete random partitions: 25x18 and 18x25",
        "decision_threshold": 0.5,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Completed partition {args.partition_id:03d} in {runtime:.1f} minutes.", flush=True)


if __name__ == "__main__":
    main()
