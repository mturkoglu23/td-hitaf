# TD-HiTAF

Leakage-controlled Alzheimer disease classification from handwriting dynamics using Task–Descriptor Hierarchical Fusion (TD-HiTAF).

This repository contains the experimental code and recorded outputs supporting the TD-HiTAF study. The method reorganizes the public DARWIN feature table into two crossed semantic views: 25 task experts model the 18 descriptors within each task, while 18 descriptor experts model the same descriptor across all 25 tasks. Their strictly out-of-fold probabilities are combined by an elastic-net logistic fusion layer.

## Main findings

Under 10 repetitions of five-fold outer cross-validation on DARWIN, the selected implementation obtained:

- Accuracy: **0.919 ± 0.011**
- ROC-AUC: **0.977 ± 0.005**
- PR-AUC: **0.979 ± 0.005**

These are developmental estimates from the same public cohort used during architecture development. Post-review controls showed that a full-feature ExtraTrees model reached 0.895 accuracy and 0.971 ROC-AUC. TD-HiTAF therefore represents a competitive and auditable structured modeling strategy, not established universal superiority or independently confirmed clinical performance.

## Repository structure

```text
scripts/                         Training, control, statistical, and figure scripts
results/                         Recorded fold-, repetition-, and participant-level outputs
data/audit/                      Dataset dictionary and non-raw audit summaries
DATASET_AUDIT.md                 DARWIN data-quality audit
TD_HITAF_PROTOCOL.md             Primary model protocol
TD_HITAF_RESULTS.md              Primary model results
ESSENTIAL_CONTROL_EXPERIMENTS.md Essential semantic and generic controls
FINAL_EVIDENCE_REPORT.md         Integrated evidence summary
REPRODUCIBILITY.md               Additional reproducibility notes
```

Raw datasets are intentionally not versioned. Download them from their official sources and retain the directory layout described below.

## Data

### DARWIN

Download the public DARWIN dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/732/darwin) and extract the CSV to:

```text
data/raw/darwin_original/DARWIN/DARWIN.csv
```

The UCI release contains 174 participants, 450 numerical predictors arranged as 25 handwriting tasks × 18 descriptors, a participant identifier, and a binary class label. It does not contain raw handwriting images or pen trajectories.

### Exploratory external datasets

The Preti–Bolognini and Inputlog analyses are low-resolution stress tests, not independent external clinical validation. Their acquisition details and expected paths are documented in `EXTERNAL_DATASETS.md`. Third-party data must be obtained under the terms of the corresponding source repositories.

## Environment

The reported runs used Python 3.12.7. Create an isolated environment and install the pinned core dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproducing the primary analysis

Run commands from the repository root. All learned preprocessing, feature selection, hyperparameter search, expert fitting, and fusion fitting are confined to the relevant outer-training partition.

```bash
python scripts/audit_dataset.py
python scripts/train_baselines.py --repeats 10 --outer-folds 5 --inner-folds 3
python scripts/train_hitaf.py --repeats 10 --outer-folds 5 --inner-folds 3
python scripts/train_ca_hitaf_ablation.py --repeats 10 --outer-folds 5 --inner-folds 3
python scripts/train_td_hitaf.py --repeats 10 --outer-folds 5 --inner-folds 3
```

The primary split seeds are 42–51. Scripts expose `--data`, `--output-dir`, `--jobs`, and model-specific options where applicable; use `python <script> --help` for the complete interface.

## Essential controls

The semantic grouping, generic stacking, random-partition, capacity, and protocol-sensitivity checks can be reproduced with:

```bash
python scripts/run_generic_tuned_stack.py
python scripts/run_random_grouping_control.py --partition-id 1
python scripts/analyze_essential_controls.py
python scripts/run_capacity_controls.py
python scripts/analyze_capacity_controls.py
python scripts/run_protocol_sensitivity.py
```

For the full random-grouping experiment, run `run_random_grouping_control.py` for partition IDs 1–20 before the analysis step.

## Recorded outputs

The `results/` directory contains the outputs used for the manuscript tables and statistical analyses, including held-out predictions, repetition metrics, configuration files, control results, and generated scientific figures. These files are included to make the reported numerical claims auditable without rerunning every compute-intensive experiment.

## Scientific scope

- DARWIN is small, single-source, and provides derived numerical features rather than raw signals.
- Repeated cross-validation does not create an independent cohort.
- The model was developed and evaluated on DARWIN; the estimate is internally held out but development dependent.
- Preti and Inputlog differ in task grid, cohort composition, and acquisition modality and are treated only as boundary/stress tests.
- The code must not be used as a stand-alone clinical diagnostic system.

## Citation

A formal citation and archival DOI will be added after manuscript acceptance and repository archiving. Until then, cite the repository title and commit hash used in your analysis.

## License

No open-source license has yet been assigned. The code is provided for review and reproducibility assessment; reuse or redistribution requires permission from the authors.

