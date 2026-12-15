# Dyslexia Risk Screening — Explainable Tabular ML Pipeline

A reproducible, leakage-free machine learning pipeline for early **dyslexia risk screening** from gamified human-computer interaction (HCI) reading tasks (**Dytective** desktop + tablet dataset, 5,039 participants across 32 rounds), complete with **SHAP explainability** and an interactive **Streamlit** application.

> **Disclaimer:** This project is an educational/research ML screening aid and is **not** a clinical diagnostic tool.

---

## Problem Statement

Early screening for developmental dyslexia is expensive and often delayed in school-aged children (ages 7–17). Using click, hit, miss, and response-accuracy telemetry collected across 32 structured linguistic game rounds (`Dyt-desktop.csv` + `Dyt-tablet.csv`), we frame screening as an imbalanced binary classification task (**10.72% positive prevalence**, 540 positive / 4,499 negative cases).

### Data Engineering & Audit Fixes
During the engineering audit of the raw dataset and initial prototype, four critical issues were identified and resolved in `src/data.py`:
1. **Corrupted Decimal Formatting (2,521 cells fixed):** The public Dytective CSVs contain missing-decimal corruption on terminating fractions (e.g., `3/8 = 0.375` stored as `375`, `2/16 = 0.125` stored as `125`). Every `Accuracy_i` and `Missrate_i` column is cleanly recomputed from raw `Hits_i / Clicks_i` and `Misses_i / Clicks_i`.
2. **Inconsistent `Score` Semantics Removed:** On Desktop, `Score1 == Hits1` (95.4% of rows), whereas on Tablet, `Score1 == Clicks1` (100% of rows). Dropping `Score1..Score32` eliminates device-artifact leakage.
3. **Structured Tablet Missingness Preserved:** Tablet sessions omit several rounds (`45,650` `NULL` cells). Median imputation with missingness indicators (`SimpleImputer(add_indicator=True)`) is fit **strictly inside** the training fold `Pipeline`, alongside an explicit `Device` feature and 20 row-wise behavioral aggregates (early/mid/late accuracy trajectory, total clicks/hits/misses, zero-hit rounds, perfect rounds).
4. **Leakage-Free Split & Schema Isolation:** Removed the unrelated Autism screening CSV merge (which introduced target leakage via `Class`) and stratified the deduplicated Dytective cohort into **70% train (3,527) / 15% validation (756) / 15% holdout test (756)** with `SEED = 42`.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Dytective CSVs\n(Desktop: 3,644 + Tablet: 1,395)"] --> B["src/data.py\nRecompute 2,521 Corrupted Cells\nDrop Inconsistent Score*\n20 Row-Wise Behavioral Features"]
    B --> C["Stratified Split (SEED=42)\n70% Train / 15% Val / 15% Test"]
    C --> D["src/train.py\nColumnTransformer (Fit on Train Only)\nBaseline LR vs RF vs Tuned LightGBM"]
    D --> E["Val-Only Model & Threshold Selection\n(Maximize ROC-AUC & Macro F1)"]
    E --> F["src/evaluate.py\nHoldout Test Metrics + ROC/PR + CM"]
    E --> G["src/explain.py\nSHAP TreeExplainer Global & Local Plots"]
    E --> H["app.py\nStreamlit Live Screening + Local SHAP"]
```

---

## Holdout Test Set Results

All metrics below are observed directly on the untouched **756-participant holdout test set** (81 positive / 675 negative cases). Decision thresholds were selected **strictly on the validation set** to maximize Macro F1.

| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Accuracy | Test Balanced Acc | Test Macro F1 | Dyslexia F1 | Val Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.8360 | 0.8280 | 0.4227 | 0.8836 | 0.6746 | 0.6827 | 0.4359 | 0.690 |
| Random Forest | 0.8251 | 0.8127 | 0.4139 | 0.8730 | 0.6905 | 0.6838 | 0.4483 | 0.305 |
| **LightGBM (Tuned)** | **0.8597** | **0.8523** | **0.4801** | **0.9008** | **0.6946** | **0.7139** | **0.4828** | **0.595** |

*PR-AUC baseline (prevalence) is `0.1072`; Tuned LightGBM achieves **4.48x** lift over prevalence. Confusion matrix on holdout test set: **TN = 646, FP = 29, FN = 46, TP = 35**.*

### Evaluation Visuals

| Holdout Confusion Matrix | ROC & Precision-Recall Curves |
| :---: | :---: |
| ![Confusion Matrix](assets/metrics/confusion_matrix.png) | ![ROC and PR Curves](assets/metrics/roc_pr_curves.png) |

![Model Comparison](assets/metrics/model_comparison.png)

### SHAP Explainability

| Global Feature Impact (Beeswarm) | Local True-Positive Waterfall |
| :---: | :---: |
| ![SHAP Summary](assets/explainability/shap_summary.png) | ![Local SHAP Waterfall](assets/explainability/shap_local_positive.png) |

---

## Project Structure

```text
ML_Dislexiy/
├── app.py                        # Streamlit live screening + local SHAP demo
├── requirements.txt              # Minimal direct dependencies
├── LICENSE                       # MIT License
├── scripts/
│   └── download_data.py          # Programmatic dataset downloader (Kaggle / HTTP)
├── src/
│   ├── config.py                 # OS-agnostic pathlib paths and fixed seed
│   ├── data.py                   # Data cleaning, feature engineering, stratified split
│   ├── train.py                  # Baseline vs. tuned LightGBM + val threshold tuning
│   ├── evaluate.py               # Holdout test evaluation & plots
│   └── explain.py                # Global + local SHAP TreeExplainer
├── data/
│   └── sample/sample_inputs.csv  # 5 holdout test profiles (<50 KB) for instant smoke tests
├── models/
│   ├── dyslexia_pipeline.joblib  # Fitted winning sklearn+LightGBM pipeline (<1 MB)
│   └── metadata.json             # Feature schema, threshold, and comparison log
└── assets/
    ├── metrics/                  # Confusion matrix, ROC/PR, model comparison, metrics.json
    └── explainability/           # SHAP beeswarm, bar, and local waterfall plots
```

---

## Quickstart

### 1. Setup Environment
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Interactive Demo Immediately (Uses Bundled Sample & Trained Pipeline)
```bash
streamlit run app.py
```

### 3. Reproduce Full Training, Evaluation, and SHAP Pipeline
```bash
python scripts/download_data.py   # Skips automatically if data/raw/ CSVs exist
python -m src.train
python -m src.evaluate
python -m src.explain
```
