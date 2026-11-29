# Subgroup Disparities in Privacy Risk of CTGAN and TVAE Synthetic Tabular Data

**Evidence from Education and Income Groups**

**Student:** Anusha Sunkara  
**Student ID:** 15448226  
**Programme:** MSc Data Science, Coventry University  
**Module:** 7005SCN Individual Research Project  
**Project status:** Final validated technical implementation

[![QA](https://github.com/Sunkaraa/Anusha_15448226_FINAL_TECHNICAL_PROJECT/actions/workflows/qa.yml/badge.svg)](https://github.com/Sunkaraa/Anusha_15448226_FINAL_TECHNICAL_PROJECT/actions/workflows/qa.yml)

---

## Project overview

This repository contains the complete reproducible implementation for a secondary-data research project examining whether **aggregate privacy measurements can conceal subgroup-specific privacy differences** in neural synthetic tabular data.

The study uses the official **2024 American Community Survey (ACS) 1-Year Public Use Microdata Sample (PUMS) person file** and compares two established synthetic-data generators:

- **CTGAN**
- **TVAE**

The experiment audits privacy across two pre-specified socioeconomic subgroup dimensions:

- **Educational attainment**
- **Income quintile**

The technical pipeline integrates source-data validation, deterministic preprocessing, matched neural generator training, direct membership-inference auditing, proximity-based privacy diagnostics, downstream utility testing, subgroup statistical inference, reproducibility manifests, and final automated validation.

## Research question

> **To what extent does record-level privacy risk vary across educational-attainment and income subgroups in CTGAN- and TVAE-generated synthetic tabular data, and can aggregate privacy indicators conceal subgroup-specific vulnerabilities?**

## Research design at a glance

| Component | Frozen project setting |
|---|---|
| Source | 2024 ACS 1-Year PUMS national person file |
| Population | Adults aged 25–64 |
| Analytical pool | 150,000 records |
| Generator-training members | 50,000 |
| Privacy non-members | 50,000 |
| Untouched utility holdout | 50,000 |
| Generators | CTGAN and TVAE |
| Seeds | 101, 202, 303, 404, 505 |
| Training | 300 epochs; batch size 500 |
| Synthetic release size | 50,000 rows per model/seed |
| Total neural generator runs | 10 |
| Direct privacy audit | DMIA-NN |
| Proximity diagnostics | DCR and NNDR |
| Utility protocol | Train-on-Synthetic, Test-on-Real |
| Utility models | Logistic Regression and XGBoost |
| Subgroup inference | Permutation tests, bootstrap CIs, Holm correction |
| Final validation | Automated cross-stage validator |

## Technical workflow

```mermaid
flowchart LR
    A[Official 2024 ACS PUMS] --> B[ZIP + SHA-256 + dictionary validation]
    B --> C[Age 25-64 + ADJINC income adjustment]
    C --> D[Deterministic 150k working pool]
    D --> E[50k member / 50k non-member / 50k holdout]
    E --> F[CTGAN x 5 seeds]
    E --> G[TVAE x 5 seeds]
    F --> H[Matched 50k synthetic releases]
    G --> H
    H --> I[DMIA-NN overall + subgroup privacy audit]
    H --> J[DCR / NNDR proximity diagnostics]
    H --> K[TSTR utility evaluation]
    I --> L[Bootstrap + permutation + Holm tests]
    J --> L
    K --> L
    L --> M[Automated validation + evidence pack]
```

## Data preparation

The source pipeline downloads the national ACS PUMS ZIP directly from the U.S. Census Bureau and records provenance and integrity information before analysis.

The project validates the required PUMS fields:

- `AGEP` — age
- `SCHL` — educational attainment
- `COW` — class of worker
- `MAR` — marital status
- `OCCP` — occupation
- `WKHP` — usual weekly hours
- `PINCP` — personal income
- `PWGTP` — person weight
- `ADJINC` — income adjustment factor

`PINCP` is converted to a consistent 2024-dollar basis using:

```text
adjusted PINCP = raw PINCP × (ADJINC / 1,000,000)
```

The income adjustment is applied **before** income subgroup construction and synthesis.

### Education groups

1. Below high school
2. High school / GED
3. Some college / associate
4. Bachelor's
5. Postgraduate / professional

### Income groups

Five `PWGTP`-weighted income quintiles (`Q1`–`Q5`) are calculated once from the frozen real analytical pool and then reused throughout the experiment.

## Privacy evaluation

### DMIA-NN

The primary direct privacy audit is **DMIA-NN: Distance-based Membership Inference Audit using the Nearest Synthetic Record**.

For a candidate real record, the pipeline computes its distance to the nearest synthetic record using a frozen mixed-type representation. Lower distance implies a higher membership score.

The primary reported metrics are:

- ROC-AUC
- Attack advantage (`TPR - FPR`)
- TPR at `FPR <= 1%`
- Stratified bootstrap 95% confidence intervals

Overall targets and subgroup targets are fixed and reused across every CTGAN/TVAE seed.

> In this project, **membership** means inclusion in the project's local generator-training split. It does **not** mean whether an individual participated in the original ACS survey.

### DCR and NNDR

`DCR` and `NNDR` are reported separately as **record-proximity diagnostics**. They are not treated as equivalent to direct membership-inference success.

## Subgroup statistical analysis

Five generator seeds are used to assess training stability, but the project does not rely on five seed observations alone for subgroup significance testing.

For subgroup inference, the pipeline:

1. reuses fixed target identities across all seeds;
2. averages each target's attack score across the five seeds of a generator;
3. runs membership-stratified omnibus permutation tests;
4. performs pairwise subgroup AUC comparisons;
5. calculates bootstrap confidence intervals; and
6. applies **Holm correction** within each generator/dimension family.

## Utility evaluation

The project evaluates synthetic-data utility with **Train-on-Synthetic, Test-on-Real (TSTR)** classification.

The target is whether adjusted personal income exceeds the frozen weighted median. Predictors include age, hours, education, class of worker, marital status and occupation. `PINCP`, `PWGTP`, `ADJINC` and derived income-group labels are excluded from predictors to avoid target leakage.

Two downstream models are used:

- Logistic Regression
- XGBoost

Metrics:

- AUROC
- AUPRC
- F1
- Balanced accuracy

## Validated real-run findings

The complete real-data experiment finished successfully and passed the final validator.

| Result | CTGAN | TVAE |
|---|---:|---:|
| Mean overall DMIA-NN ROC-AUC | 0.493890 | 0.497173 |
| Mean DCR | 0.572191 | 0.234090 |
| Mean NNDR | 0.781860 | 0.676355 |
| Logistic Regression TSTR AUROC | 0.795218 | 0.817473 |
| XGBoost TSTR AUROC | 0.799366 | 0.816787 |

Real-data TSTR baselines:

- Logistic Regression AUROC: **0.866307**
- XGBoost AUROC: **0.869616**

The strongest subgroup result occurred for **CTGAN income groups**:

- Omnibus subgroup test: **p = 0.023976**
- Q1 vs Q2 AUC difference: **-0.056330**
- 95% bootstrap CI: **[-0.094856, -0.020516]**
- Holm-adjusted p-value: **0.019980**

The main technical interpretation is deliberately narrow: aggregate membership-inference performance was approximately chance-level for both generators under DMIA-NN, while CTGAN nevertheless showed statistically detectable income-group heterogeneity. TVAE produced closer synthetic-to-real records under DCR/NNDR while retaining stronger downstream utility, illustrating that direct attack evidence, proximity diagnostics and analytical utility measure different properties.

See [`evidence/RESULTS_SUMMARY.md`](evidence/RESULTS_SUMMARY.md) and the CSV/JSON files under [`evidence/`](evidence/) for the compact validated evidence.

## Repository structure

```text
.
├── README.md
├── RUN_GUIDE.md
├── config.yaml
├── requirements.txt
├── run_all.py
├── make_evidence_pack.py
├── Anusha_Real_ACS_Run_Colab.ipynb
├── src/
│   ├── 00_download_data.py
│   ├── 01_prepare_data.py
│   ├── 02_train_synth.py
│   ├── 03_privacy_audit.py
│   ├── 04_utility_eval.py
│   ├── 05_stats_evidence.py
│   ├── 06_validate_outputs.py
│   └── common.py
├── tests/
│   └── test_core.py
├── docs/
│   ├── DATA_PROVENANCE.md
│   ├── METHODS_IMPLEMENTATION.md
│   ├── PATCH_NOTES.md
│   ├── DOUBLE_AUDIT_CHECKLIST.md
│   └── COLAB_PERSISTENCE.md
├── evidence/
│   ├── RESULTS_SUMMARY.md
│   ├── data/
│   ├── figures/
│   └── results/
├── data/raw/
├── models/
└── logs/
```

## Quick start

### 1. Create a Python environment

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run core QA tests

```bash
python tests/test_core.py
```

Expected final line:

```text
core tests passed
```

### 4. Run the full real-data pipeline

```bash
python run_all.py --download
```

A successful run ends with:

```text
COMPLETE: real-data pipeline finished and validation passed.
```

### 5. Create a lightweight evidence package

```bash
python make_evidence_pack.py
```

Detailed Google Colab execution and recovery steps are available in [`RUN_GUIDE.md`](RUN_GUIDE.md).

## Google Colab

A clean Colab runner is included:

[`Anusha_Real_ACS_Run_Colab.ipynb`](Anusha_Real_ACS_Run_Colab.ipynb)

For the full ten-run neural experiment, a CUDA-capable GPU such as a T4 is recommended. Running the project from a Google Drive folder allows completed hash-verified generator runs to persist across browser or Wi-Fi interruptions.

## Reproducibility controls

The implementation records and validates:

- source ZIP integrity and observed SHA-256;
- frozen configuration hash;
- identical member-training hash across generator runs;
- deterministic sampling and split seeds;
- stable SHA-256-derived random seeds;
- Python/NumPy/PyTorch deterministic controls where supported;
- exact CTGAN/TVAE model/seed grid;
- model and synthetic-release SHA-256 values;
- target reuse across models and seeds;
- package/software versions and CUDA/GPU information;
- metric bounds and output row counts; and
- final evidence hashes.

The completed real experiment passed **210 automated validation checks with zero recorded failures**.

## Data and repository policy

This public repository intentionally does **not** include:

- the ~575 MB raw ACS PUMS ZIP;
- the 150,000-row real analytical pool;
- the three 50,000-row real splits;
- trained CTGAN/TVAE binary model files;
- the ten full 50,000-row synthetic releases;
- raw target-level privacy score matrices;
- raw holdout prediction matrices; or
- long epoch-by-epoch loss tables.

These files are reproducibly generated by the pipeline and are excluded to keep the repository compact and avoid unnecessary redistribution of large record-level artefacts.

The repository contains no credentials, private keys or application secrets.

## Source documentation

- U.S. Census Bureau, 2024 ACS PUMS data:  
  https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/
- 2024 ACS PUMS User Guide:  
  https://www2.census.gov/programs-surveys/acs/tech_docs/pums/2024ACS_PUMS_User_Guide.pdf
- 2024 PUMS Data Dictionary:  
  https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2024.pdf

## Validation evidence

The most important technical completion file after a fresh run is:

```text
results/validation_report.json
```

The run is accepted only when the validator reports `PASS = true` and zero failures.

A compact, portable copy of the already completed real-run evidence is retained under [`evidence/`](evidence/). Key public audit files include [`evidence/data/preprocessing_summary.json`](evidence/data/preprocessing_summary.json), [`evidence/results/training_run_manifest_public.csv`](evidence/results/training_run_manifest_public.csv), and [`evidence/results/validation_summary.json`](evidence/results/validation_summary.json).

## Limitations

The project evaluates:

- one public socioeconomic microdata source;
- two neural synthetic-data generators;
- five seeds per generator;
- one fixed direct release-only membership-inference attack;
- two subgroup dimensions; and
- one downstream binary utility task.

Therefore, near-chance DMIA-NN performance is **not** a formal privacy guarantee and should not be interpreted as evidence that no stronger privacy attack could succeed.

## Project documentation

- [`RUN_GUIDE.md`](RUN_GUIDE.md) — exact execution and recovery steps
- [`docs/METHODS_IMPLEMENTATION.md`](docs/METHODS_IMPLEMENTATION.md) — frozen technical method
- [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) — source and preprocessing provenance
- [`docs/PATCH_NOTES.md`](docs/PATCH_NOTES.md) — final technical QA corrections
- [`docs/DOUBLE_AUDIT_CHECKLIST.md`](docs/DOUBLE_AUDIT_CHECKLIST.md) — final validation checklist
- [`docs/COLAB_PERSISTENCE.md`](docs/COLAB_PERSISTENCE.md) — long-run persistence/resume behaviour

---

**Final technical implementation for the 7005SCN Individual Research Project — Anusha Sunkara (15448226).**
