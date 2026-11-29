# How to Run the Final Technical Project

## Recommended environment

Google Colab with a **T4 GPU** (or another CUDA-capable GPU) is recommended. The full experiment trains 10 neural generators and can take several hours. Keep the project folder in Google Drive so completed runs persist if the browser or Wi-Fi disconnects.

## A. Upload and extract in Google Drive

Upload `Anusha_15448226_FINAL_TECHNICAL_PROJECT.zip` to **My Drive**. Open a new Google Colab notebook, set **Runtime → Change runtime type → T4 GPU**, then run:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!mkdir -p "/content/drive/MyDrive/Anusha_Final_Project"
!unzip -o "/content/drive/MyDrive/Anusha_15448226_FINAL_TECHNICAL_PROJECT.zip" \
  -d "/content/drive/MyDrive/Anusha_Final_Project"
```

```python
%cd "/content/drive/MyDrive/Anusha_Final_Project/Anusha_15448226_FINAL_TECHNICAL_PROJECT"
```

## B. Verify GPU

```python
!nvidia-smi
```

## C. Install the frozen project dependencies

```python
!pip install -r requirements.txt
```

If Colab asks for a runtime restart, restart it, remount Drive and return to the project directory.

## D. Run the core QA test

```python
!python tests/test_core.py
```

Expected output:

```text
core tests passed
```

## E. Run the complete real-data experiment

```python
!python run_all.py --download
```

This runs:

1. Official 2024 ACS 1-Year national PUMS download and SHA-256/ZIP integrity recording.
2. Dictionary/range checks, age 25–64 filter and ADJINC-adjusted PINCP.
3. Frozen 150,000-row working pool and deterministic 50k member / 50k non-member / 50k holdout splits.
4. CTGAN × 5 seeds and TVAE × 5 seeds, each releasing 50,000 synthetic rows.
5. Overall and subgroup DMIA-NN privacy auditing with bootstrap confidence intervals.
6. DCR and NNDR proximity evaluation.
7. Train-on-Synthetic-Test-on-Real utility using Logistic Regression and XGBoost.
8. Subgroup permutation tests, pairwise tests and Holm correction.
9. Evidence/manifests/figures and final validation.

Successful completion ends with:

```text
COMPLETE: real-data pipeline finished and validation passed.
```

## F. If Colab or Wi-Fi disconnects

Reconnect, remount Drive, return to the same project directory, and run the same command again:

```python
!python run_all.py --download
```

Verified completed generator runs are reused; an unfinished generator run may need to restart from the beginning.

## G. Create a lightweight evidence ZIP after a successful run

```python
!python make_evidence_pack.py
```

The file will be created under `deliverables/`.

## Important repository rule

Do not commit the raw ACS ZIP, real record-level splits, trained model binaries, synthetic 50k releases, raw privacy target scores or raw holdout predictions to the public repository. Keep source code, configuration, documentation, tests, small result tables, figures and validation/provenance records.
