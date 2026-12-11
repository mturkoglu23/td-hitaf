"""Reproducible integrity and quality audit for the UCI DARWIN dataset.

This script performs no model fitting, feature selection, or train/test splitting.
It reads the untouched official CSV and writes descriptive audit artifacts.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "uci" / "data.csv"
INNER_CSV = (
    ROOT / "data" / "raw" / "darwin_original" / "DARWIN" / "DARWIN.csv"
)
OUT_DIR = ROOT / "data" / "audit"

ID_COLUMN = "ID"
TARGET_COLUMN = "class"
EXPECTED_LABELS = {"P", "H"}
EXPECTED_TASKS = set(range(1, 26))

FEATURE_DESCRIPTIONS_TR = {
    "air_time": "Kalemin yüzeyle temas etmediği toplam süre",
    "disp_index": "Yer değiştirme indeksi",
    "gmrt_in_air": "Havadaki hareket için GMRT ölçütü",
    "gmrt_on_paper": "Kâğıt üzerindeki hareket için GMRT ölçütü",
    "max_x_extension": "X eksenindeki en büyük uzanım",
    "max_y_extension": "Y eksenindeki en büyük uzanım",
    "mean_acc_in_air": "Havadaki ortalama ivme",
    "mean_acc_on_paper": "Kâğıt üzerindeki ortalama ivme",
    "mean_gmrt": "Ortalama GMRT ölçütü",
    "mean_jerk_in_air": "Havadaki ortalama jerk (ivme değişim hızı)",
    "mean_jerk_on_paper": "Kâğıt üzerindeki ortalama jerk",
    "mean_speed_in_air": "Havadaki ortalama hız",
    "mean_speed_on_paper": "Kâğıt üzerindeki ortalama hız",
    "num_of_pendown": "Kalem indirme sayısı",
    "paper_time": "Kalemin yüzeyle temas ettiği toplam süre",
    "pressure_mean": "Ortalama kalem basıncı",
    "pressure_var": "Kalem basıncı varyansı",
    "total_time": "Toplam görev süresi",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_feature_name(column: str) -> tuple[str, int]:
    match = re.fullmatch(r"(.+?)(\d+)", column)
    if match is None:
        raise ValueError(f"Unexpected feature name: {column}")
    return match.group(1), int(match.group(2))


def iqr_outlier_mask(frame: pd.DataFrame) -> pd.DataFrame:
    q1 = frame.quantile(0.25)
    q3 = frame.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    # If IQR is zero, the conventional fence collapses. Values different from
    # the quartile are still flagged; the report calls out the method's limits.
    return frame.lt(lower, axis="columns") | frame.gt(upper, axis="columns")


def main() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Official CSV not found: {RAW_CSV}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_CSV)
    feature_columns = [c for c in df.columns if c not in {ID_COLUMN, TARGET_COLUMN}]
    X = df[feature_columns]

    parsed = {column: split_feature_name(column) for column in feature_columns}
    task_ids = {task for _, task in parsed.values()}
    feature_bases = {base for base, _ in parsed.values()}

    dictionary_rows = []
    for column in feature_columns:
        base, task_id = parsed[column]
        dictionary_rows.append(
            {
                "task_id": task_id,
                "task_name": f"task_{task_id:02d}",
                "feature_base": base,
                "column_name": column,
                "pandas_dtype": str(df[column].dtype),
                "description_tr": FEATURE_DESCRIPTIONS_TR.get(base, "Tanım mevcut değil"),
                "definition_status": (
                    "Sütun adından yorumlandı; resmî pakette formül/birim tanımı yok"
                ),
            }
        )
    dictionary = pd.DataFrame(dictionary_rows).sort_values(
        ["task_id", "feature_base"], ignore_index=True
    )
    dictionary.to_csv(OUT_DIR / "DATA_DICTIONARY.csv", index=False, encoding="utf-8-sig")

    numeric = X.apply(pd.to_numeric, errors="coerce")
    coercion_failures = numeric.isna() & X.notna()
    finite_mask = np.isfinite(numeric.to_numpy(dtype=float))
    outlier_mask = iqr_outlier_mask(numeric)

    feature_summary = pd.DataFrame(
        {
            "column_name": feature_columns,
            "task_id": [parsed[c][1] for c in feature_columns],
            "feature_base": [parsed[c][0] for c in feature_columns],
            "dtype": [str(df[c].dtype) for c in feature_columns],
            "missing_count": numeric.isna().sum().to_numpy(),
            "unique_count": numeric.nunique(dropna=True).to_numpy(),
            "zero_count": numeric.eq(0).sum().to_numpy(),
            "negative_count": numeric.lt(0).sum().to_numpy(),
            "min": numeric.min().to_numpy(),
            "q1": numeric.quantile(0.25).to_numpy(),
            "median": numeric.median().to_numpy(),
            "mean": numeric.mean().to_numpy(),
            "q3": numeric.quantile(0.75).to_numpy(),
            "max": numeric.max().to_numpy(),
            "std": numeric.std(ddof=1).to_numpy(),
            "skew": numeric.skew().to_numpy(),
            "iqr_outlier_count": outlier_mask.sum().to_numpy(),
            "iqr_outlier_rate": outlier_mask.mean().to_numpy(),
        }
    )
    feature_summary.to_csv(
        OUT_DIR / "FEATURE_SUMMARY.csv", index=False, encoding="utf-8-sig"
    )

    row_outlier_counts = outlier_mask.sum(axis=1)
    pd.DataFrame(
        {
            ID_COLUMN: df[ID_COLUMN],
            TARGET_COLUMN: df[TARGET_COLUMN],
            "iqr_outlier_feature_count": row_outlier_counts,
            "iqr_outlier_feature_rate": row_outlier_counts / len(feature_columns),
        }
    ).to_csv(OUT_DIR / "PARTICIPANT_OUTLIER_SUMMARY.csv", index=False, encoding="utf-8-sig")

    zero_pattern_rows = []
    for row_index, row in df.iterrows():
        for task_id in sorted(task_ids):
            columns = [c for c in feature_columns if parsed[c][1] == task_id]
            zero_columns = [c for c in columns if row[c] == 0]
            if zero_columns:
                zero_pattern_rows.append(
                    {
                        "row_index": int(row_index),
                        ID_COLUMN: row[ID_COLUMN],
                        TARGET_COLUMN: row[TARGET_COLUMN],
                        "task_id": task_id,
                        "zero_count": len(zero_columns),
                        "zero_columns": ";".join(zero_columns),
                    }
                )
    pd.DataFrame(zero_pattern_rows).to_csv(
        OUT_DIR / "ZERO_PATTERNS.csv", index=False, encoding="utf-8-sig"
    )
    task_outliers = []
    for task_id in sorted(task_ids):
        columns = [c for c in feature_columns if parsed[c][1] == task_id]
        task_outliers.append(
            {
                "task_id": task_id,
                "feature_count": len(columns),
                "outlier_cells": int(outlier_mask[columns].sum().sum()),
                "total_cells": int(outlier_mask[columns].size),
                "outlier_rate": float(outlier_mask[columns].to_numpy().mean()),
                "participants_with_any_outlier": int(outlier_mask[columns].any(axis=1).sum()),
            }
        )
    pd.DataFrame(task_outliers).to_csv(
        OUT_DIR / "TASK_OUTLIER_SUMMARY.csv", index=False, encoding="utf-8-sig"
    )

    class_counts = df[TARGET_COLUMN].value_counts(dropna=False).sort_index()
    numeric_id = pd.to_numeric(
        df[ID_COLUMN].str.extract(r"(\d+)$", expand=False), errors="coerce"
    )
    label_transitions = int(df[TARGET_COLUMN].ne(df[TARGET_COLUMN].shift()).sum() - 1)
    total_time_identity = {
        str(task_id): bool(
            (
                numeric[f"total_time{task_id}"]
                == numeric[f"air_time{task_id}"] + numeric[f"paper_time{task_id}"]
            ).all()
        )
        for task_id in sorted(task_ids)
    }
    full_duplicate_count = int(df.duplicated(keep=False).sum())
    feature_duplicate_count = int(df.duplicated(subset=feature_columns, keep=False).sum())
    duplicate_id_count = int(df[ID_COLUMN].duplicated(keep=False).sum())

    audit = {
        "provenance": {
            "source_url": "https://archive.ics.uci.edu/dataset/732/darwin",
            "download_url": "https://archive.ics.uci.edu/static/public/732/darwin.zip",
            "dataset_doi": "10.24432/C55D0K",
            "license": "CC BY 4.0",
            "official_outer_zip_sha256": sha256(ROOT / "data" / "raw" / "DARWIN.zip"),
            "data_csv_sha256": sha256(RAW_CSV),
            "inner_csv_sha256": sha256(INNER_CSV) if INNER_CSV.exists() else None,
            "csv_copies_byte_identical": (
                sha256(RAW_CSV) == sha256(INNER_CSV) if INNER_CSV.exists() else None
            ),
        },
        "shape": {
            "participants": int(len(df)),
            "columns_total": int(df.shape[1]),
            "predictor_features": int(len(feature_columns)),
            "identifier_columns": 1,
            "target_columns": 1,
            "tasks": int(len(task_ids)),
            "features_per_task": int(len(feature_bases)),
        },
        "schema": {
            "task_ids": sorted(task_ids),
            "feature_bases": sorted(feature_bases),
            "expected_task_ids_match": task_ids == EXPECTED_TASKS,
            "all_task_feature_sets_equal": all(
                {parsed[c][0] for c in feature_columns if parsed[c][1] == task_id}
                == feature_bases
                for task_id in task_ids
            ),
            "column_names_unique": bool(df.columns.is_unique),
            "numeric_feature_dtypes": {
                str(dtype): int(count) for dtype, count in X.dtypes.value_counts().items()
            },
        },
        "labels": {
            "counts": {str(k): int(v) for k, v in class_counts.items()},
            "labels_match_expected": set(df[TARGET_COLUMN].dropna().unique())
            == EXPECTED_LABELS,
            "minority_to_majority_ratio": float(class_counts.min() / class_counts.max()),
            "majority_class_share": float(class_counts.max() / class_counts.sum()),
            "label_transitions_in_file_order": label_transitions,
        },
        "identifier": {
            "sequential_id_1_to_id_174": bool(
                numeric_id.equals(pd.Series(np.arange(1, len(df) + 1), dtype="int64"))
            ),
            "patient_id_range": [
                str(df.loc[df[TARGET_COLUMN] == "P", ID_COLUMN].iloc[0]),
                str(df.loc[df[TARGET_COLUMN] == "P", ID_COLUMN].iloc[-1]),
            ],
            "healthy_id_range": [
                str(df.loc[df[TARGET_COLUMN] == "H", ID_COLUMN].iloc[0]),
                str(df.loc[df[TARGET_COLUMN] == "H", ID_COLUMN].iloc[-1]),
            ],
            "warning": "ID encodes row order and perfectly separates the two contiguous class blocks; exclude it from predictors.",
        },
        "integrity": {
            "missing_cells_total": int(df.isna().sum().sum()),
            "blank_string_cells_total": int(
                df.select_dtypes(include="object").apply(
                    lambda s: s.str.strip().eq("").sum()
                ).sum()
            ),
            "numeric_coercion_failures": int(coercion_failures.sum().sum()),
            "non_finite_numeric_cells": int(finite_mask.size - finite_mask.sum()),
            "full_duplicate_rows_involved": full_duplicate_count,
            "feature_duplicate_rows_involved": feature_duplicate_count,
            "duplicate_id_rows_involved": duplicate_id_count,
            "unique_ids": int(df[ID_COLUMN].nunique(dropna=False)),
            "constant_feature_count": int((numeric.nunique(dropna=True) <= 1).sum()),
            "all_zero_feature_count": int(numeric.eq(0).all(axis=0).sum()),
            "negative_numeric_cells": int(numeric.lt(0).sum().sum()),
            "duplicate_feature_columns": int(numeric.T.duplicated(keep=False).sum()),
            "zero_pattern_task_participant_pairs": len(zero_pattern_rows),
        },
        "deterministic_relations": {
            "total_time_equals_air_plus_paper_by_task": total_time_identity,
            "all_25_tasks_match_time_identity": all(total_time_identity.values()),
        },
        "outliers_iqr_1_5": {
            "flagged_cells": int(outlier_mask.sum().sum()),
            "total_numeric_cells": int(outlier_mask.size),
            "flagged_cell_rate": float(outlier_mask.to_numpy().mean()),
            "participants_with_any_flag": int((row_outlier_counts > 0).sum()),
            "median_flags_per_participant": float(row_outlier_counts.median()),
            "max_flags_per_participant": int(row_outlier_counts.max()),
            "top_features": {
                str(k): int(v)
                for k, v in outlier_mask.sum().sort_values(ascending=False).head(10).items()
            },
            "mean_flags_by_class": {
                str(label): float(row_outlier_counts[df[TARGET_COLUMN] == label].mean())
                for label in sorted(EXPECTED_LABELS)
            },
        },
        "distribution": {
            "features_with_abs_skew_gt_1": int((feature_summary["skew"].abs() > 1).sum()),
            "features_with_abs_skew_gt_2": int((feature_summary["skew"].abs() > 2).sum()),
            "features_containing_zero": int((feature_summary["zero_count"] > 0).sum()),
            "features_containing_negative": int((feature_summary["negative_count"] > 0).sum()),
        },
        "environment": {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }

    # Hard integrity assertions: failure returns a non-zero exit code.
    assert audit["shape"]["participants"] == 174
    assert audit["shape"]["predictor_features"] == 450
    assert audit["shape"]["tasks"] == 25
    assert audit["shape"]["features_per_task"] == 18
    assert audit["schema"]["expected_task_ids_match"]
    assert audit["schema"]["all_task_feature_sets_equal"]
    assert audit["labels"]["labels_match_expected"]
    assert audit["integrity"]["missing_cells_total"] == 0
    assert audit["integrity"]["numeric_coercion_failures"] == 0
    assert audit["integrity"]["non_finite_numeric_cells"] == 0
    assert audit["integrity"]["duplicate_id_rows_involved"] == 0

    with (OUT_DIR / "audit_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
