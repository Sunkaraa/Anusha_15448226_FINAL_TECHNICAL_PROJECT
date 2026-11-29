# Final technical QA patch

The final QA pass made the following substantive corrections and controls:

- Applies ACS `ADJINC / 1,000,000` to `PINCP` before income grouping and synthesis.
- Adds source dictionary/range validation for AGEP, SCHL, COW, MAR, OCCP, WKHP, PINCP, PWGTP and ADJINC.
- Preserves OCCP leading zeros and structural categorical N/A as an explicit `NA` category; numeric N/A remains missing.
- Removes dependence on Python's process-randomized `hash()` and uses SHA-256-derived stable seeds.
- Enforces deterministic NumPy/Python/PyTorch settings where supported and records environment/CUDA/package versions.
- Adds resumable, hash-verified per-generator run manifests so long Colab runs can continue safely.
- Defines the primary privacy audit explicitly as `DMIA-NN`, not as the TAPAS toolkit itself.
- Equalizes categorical and numeric contributions in the mixed-type distance representation.
- Adds bootstrap CIs for ROC-AUC, attack advantage and TPR at low FPR.
- Saves per-target privacy scores and uses membership-stratified target-level permutation tests for subgroup disparities.
- Keeps five seeds for generator stability while avoiding invalid claims based only on a five-pair exact sign-flip p-value.
- Saves utility holdout probabilities and full software/environment information.
- Expands validation to raw ZIP integrity, source/split checks, subgroup coverage, exact model/seed grid, row counts, metric bounds, model/synthetic hashes, software versions and evidence hashes.
- Keeps large source data, real splits, model binaries and synthetic releases out of the lean repository by default.
