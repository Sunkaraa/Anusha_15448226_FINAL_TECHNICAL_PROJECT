# Frozen technical implementation

## Analysis population and variables
Adults aged 25–64 from the 2024 ACS 1-Year PUMS national person file. Synthesis variables: AGEP, SCHL, COW, MAR, OCCP, WKHP and ADJINC-adjusted PINCP. PWGTP and ADJINC are support-only and are not synthesised.

## Subgroups
Education: five pre-specified SCHL groups. Income: five PWGTP-weighted quintiles of adjusted PINCP calculated once from the 150,000-row working pool and then frozen.

## Splits
Deterministic min-hash sample of 150,000 eligible records followed by a fixed seeded permutation into 50,000 member-training, 50,000 non-member audit and 50,000 utility-holdout records. ROW_ID overlap must be zero.

## Generators
CTGAN and TVAE receive exactly the same member-training CSV. Five seeds (101, 202, 303, 404, 505), 300 epochs, batch size 500, 50,000 synthetic rows per release. Every model, release, runtime, loss file where available, environment and hash is recorded.

## Privacy audit
Primary audit: DMIA-NN, a fixed black-box distance-based membership distinguishability audit. Candidate records are embedded with numeric min-max scaling and one-hot categorical encoding; each categorical block is divided by sqrt(2), so a categorical mismatch contributes squared distance 1. The score is negative distance to the nearest released synthetic record; a higher score means closer to the release and therefore greater predicted membership likelihood. The score direction and distance are frozen before results.

Overall metrics: ROC-AUC, attack advantage (max TPR-FPR), and TPR at FPR<=1%, all with stratified bootstrap 95% CIs. Education and income audits use fixed equal-size member/non-member target pools shared across all models and seeds. Per-target scores are retained for inferential testing.

DCR/NNDR are reported separately as proximity proxies and are not treated as direct membership-attack results.

## Statistical testing
Five seeds are retained for model stability/descriptive summaries. Because five paired seeds alone cannot support a conventional two-sided exact sign-flip p<0.05, subgroup inferential testing is instead performed at the fixed-target level after averaging each target's attack score across the five seeds for a generator. Membership-stratified group-label permutation tests assess omnibus subgroup AUC disparity; pairwise subgroup AUC differences use permutation p-values plus stratified bootstrap 95% CIs with Holm correction within each generator/dimension.

## Utility
TSTR income classification with Logistic Regression and XGBoost, tested on untouched real holdout. PINCP, PWGTP, ADJINC and derived income labels are excluded from predictors. Metrics: AUROC, AUPRC, F1 and balanced accuracy. Holdout probabilities are saved for reproducibility.
