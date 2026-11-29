# Validated Real-Run Results — Compact Reference

The following values come from the completed real 2024 ACS experiment included in `evidence/`. They are supplied as reference evidence, not as substitutes for rerunning the pipeline.

- Source ZIP observed SHA-256: `afdc6d90c6e2f0bab365ed32d95ba4c4d8ac651162f46ac7861295b2dc469894`
- Source rows scanned: 3,422,888
- Eligible adults aged 25–64: 1,687,605
- Frozen analytical pool: 150,000 records
- Splits: 50,000 member / 50,000 non-member / 50,000 holdout
- Generator runs: 10 total (CTGAN and TVAE × seeds 101, 202, 303, 404, 505)
- Mean overall DMIA-NN ROC-AUC: CTGAN 0.493890; TVAE 0.497173
- Mean DCR: CTGAN 0.572191; TVAE 0.234090
- Mean NNDR: CTGAN 0.781860; TVAE 0.676355
- TSTR AUROC, Logistic Regression: CTGAN 0.795218; TVAE 0.817473; real baseline 0.866307
- TSTR AUROC, XGBoost: CTGAN 0.799366; TVAE 0.816787; real baseline 0.869616
- CTGAN income omnibus subgroup test: p = 0.023976
- CTGAN Q1 vs Q2 AUC difference: -0.056330; 95% CI [-0.094856, -0.020516]; Holm-adjusted p = 0.019980
- Final validation: PASS with zero recorded failures.

For exact values and full tables, use the CSV/JSON files in `evidence/results/`.
