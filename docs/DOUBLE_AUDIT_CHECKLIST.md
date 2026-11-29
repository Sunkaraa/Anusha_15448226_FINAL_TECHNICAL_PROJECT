# Double-audit checklist

The automated validator must pass all of the following before any numerical result is used in the dissertation:

1. Raw ZIP opens, CRC passes and contains national `PSAM_PUS*.csv` person member(s).
2. Raw SHA-256 is recorded.
3. Required source columns exist.
4. AGEP/SCHL/COW/MAR/OCCP/WKHP/PINCP/PWGTP/ADJINC dictionary rules pass.
5. PINCP is adjusted using ADJINC before subgroup thresholds or synthesis.
6. Exactly 150,000 working-pool rows and 50,000 rows in each split.
7. Zero ROW_ID overlap across member/non-member/holdout.
8. All five education and five income groups occur in member and non-member splits with >=1,000 records each.
9. Exactly ten synthetic releases: CTGAN/TVAE x five seeds, each 50,000 rows and exactly seven synthesis columns.
10. Exactly ten non-empty model files and all manifest hashes match.
11. Same member-training SHA-256 is recorded for all ten runs.
12. Software versions, Python, CUDA/GPU and configuration hash are recorded.
13. Privacy output row counts and metric bounds pass.
14. Subgroup output has 100 rows (2 models x 5 seeds x 10 groups).
15. DCR non-negative; NNDR bounded by approximately [0,1].
16. TSTR output has 30 rows (3 training sources x 5 seeds x 2 utility models) and all metrics lie in [0,1].
17. Attack protocol and fixed target score files exist.
18. Omnibus and pairwise subgroup statistical outputs exist.
19. Evidence-manifest hashes verify.
20. Final `validation_report.json` reports PASS.
