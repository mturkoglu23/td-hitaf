"""Read-only integrity audit for the downloaded external writing datasets.

This script performs no model fitting or feature selection. It verifies the
official Zenodo checksums and records participant/task structure and missingness.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data" / "external"
OUTPUT = EXTERNAL / "external_dataset_audit.json"


def md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_record(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_record_files(record_path: Path, data_dir: Path) -> list[dict]:
    record = load_record(record_path)
    results = []
    for item in record["files"]:
        path = data_dir / item["key"]
        expected = item["checksum"].removeprefix("md5:")
        actual = md5(path) if path.exists() else None
        results.append(
            {
                "file": item["key"],
                "bytes": item["size"],
                "expected_md5": expected,
                "actual_md5": actual,
                "checksum_ok": actual == expected,
            }
        )
    return results


def audit_preti() -> dict:
    data_dir = EXTERNAL / "preti_bolognini_2026"
    record_path = data_dir / "zenodo_record_19498305.json"
    healthy = pd.read_excel(data_dir / "rawdata_HCs-pts.xlsx", sheet_name="HCs")
    dementia = pd.read_excel(
        data_dir / "rawdata_HCs-pts.xlsx", sheet_name="dementia patients"
    )
    return {
        "record_doi": "10.5281/zenodo.19498305",
        "license": "CC BY 4.0",
        "files": verify_record_files(record_path, data_dir),
        "healthy_participants": int(healthy["Subject "].nunique()),
        "dementia_participants": int(dementia["subject"].nunique()),
        "healthy_age_mean": float(healthy["Age"].mean()),
        "dementia_age_mean": float(dementia["age"].mean()),
        "healthy_age_82_plus": int((healthy["Age"] >= 82).sum()),
        "missing_cells": int(healthy.isna().sum().sum() + dementia.isna().sum().sum()),
        "duplicate_rows": int(healthy.duplicated().sum() + dementia.duplicated().sum()),
        "tasks": ["signature", "words", "sentence"],
        "diagnosis_limitation": "Hasta sayfası demans olarak etiketli; AD alt tipi verilmemiş.",
    }


def audit_inputlog() -> dict:
    data_dir = EXTERNAL / "inputlog_meulemans_2022"
    record_path = data_dir / "zenodo_record_5942517.json"
    participant = pd.read_csv(
        data_dir / "Participant_level.csv", sep=";", encoding="cp1252"
    )
    linguistic = pd.read_csv(
        data_dir / "Linguistic_analysis_word_level.csv",
        sep=";",
        encoding="cp1252",
    )
    participant_counts = (
        participant.groupby("group1")["participant_code"].nunique().to_dict()
    )
    tasks_per_participant = participant.groupby("participant_code")["task"].nunique()
    participant_ids = set(participant["participant_code"])
    linguistic_ids = set(linguistic["Participant"])
    return {
        "record_doi": "10.5281/zenodo.5942517",
        "concept_doi": "10.5281/zenodo.5942516",
        "license": "CC BY 4.0",
        "files": verify_record_files(record_path, data_dir),
        "participants": int(participant["participant_code"].nunique()),
        "participants_by_group": {str(k): int(v) for k, v in participant_counts.items()},
        "participant_task_rows": int(len(participant)),
        "participants_with_two_tasks": int((tasks_per_participant == 2).sum()),
        "participants_with_one_task": int((tasks_per_participant == 1).sum()),
        "participant_level_missing_cells": int(participant.isna().sum().sum()),
        "word_level_rows": int(len(linguistic)),
        "word_level_missing_cells": int(linguistic.isna().sum().sum()),
        "id_only_in_participant_file": sorted(participant_ids - linguistic_ids),
        "id_only_in_linguistic_file": sorted(linguistic_ids - participant_ids),
        "modality": "Klavye vuruş günlüğü; el yazısı değildir.",
    }


def main() -> None:
    audit = {
        "preti_bolognini_2026": audit_preti(),
        "inputlog_meulemans_2022": audit_inputlog(),
        "darwin_note": (
            "UCI DARWIN proje içinde zaten mevcut. Zenodo 18413419 aynı DARWIN "
            "temelli büyük türev paketler içerir ve bağımsız dış kohort değildir."
        ),
    }
    OUTPUT.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
