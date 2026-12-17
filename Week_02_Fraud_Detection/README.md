# Week 2 — Supervised Learning (Leak-Free Fraud Detection Pipeline)

Production **Fraud Detection Pipeline** built for [Data Science Project 2.pdf](Data%20Science%20Project%202.pdf), enforcing strict zero-leakage resampling and evaluation across highly imbalanced financial transaction data (`99.83%` Legitimate / `0.17%` Fraudulent).

---

## Architecture Overview

```
Imbalanced Financial Transactions (25,000 rows: 99.83% Legit / 0.17% Fraud)
   │
   ▼
[Stratified 80/20 Train-Test Split]  <-- Strictly BEFORE any scaling or SMOTE
   │
   ├── Train Fold (20,000 rows, 34 fraud)
   │      ▼
   │   [5-Fold StratifiedKFold + GridSearchCV (scoring='roc_auc')]
   │      ├─ Linear Pipeline:   StandardScaler -> SMOTE -> LogisticRegression
   │      └─ Ensemble Pipeline: SMOTE -> RandomForestClassifier (no scaler needed)
   │      ▼
   │   [Out-of-Fold CV Threshold Calibration (F1-optimal, zero test leakage)]
   │
   └── Untouched Test Fold (5,000 rows, 8 fraud)
          ▼
       Evaluate Precision, Recall, F1, ROC-AUC, PR-AUC & Confusion Matrix
```

---

## Key Verified Results

### 1. Trap #1 — The Accuracy Paradox (Dummy Baseline)
- Always predicting Legitimate achieves **`99.84%` Accuracy**, while catching **`0 / 8` frauds** (`Recall = 0.0000`, `ROC-AUC = 0.5000`).

### 2. Trap #2 — Pre-Split SMOTE Leakage vs. Leak-Free `imblearn` Pipeline
- **Leaky Pre-Split SMOTE**: Apparent test `ROC-AUC = 1.0000`, `Recall = 1.0000`, `Precision = 1.0000` (synthetically inflated by cross-partition leakage).
- **Leak-Free Post-Split Pipeline**: Honest evaluation on untouched test transactions (`ROC-AUC = 0.9997`).

### 3. Tuned `GridSearchCV` Models on Untouched 20% Test Data

| Pipeline | Best Params | 5-Fold CV ROC-AUC | Test Precision | Test Recall | Test F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Linear (`StandardScaler -> SMOTE -> LR` @ `0.50`) | `C=1.0, k=7` | `0.9880` | `0.1458` | `0.8750` | `0.2500` | `0.9845` | `0.5966` |
| Ensemble (`SMOTE -> RF` @ `0.50`) | `max_depth=20, k=7` | `0.9843` | `1.0000` | `0.3750` | `0.5455` | **`0.9999`** | **`0.9427`** |
| **Ensemble (`SMOTE -> RF` @ OOF Thr `0.2333`)** | `max_depth=20, k=7` | `0.9843` | **`0.8750`** | **`0.8750`** | **`0.8750`** | **`0.9999`** | **`0.9427`** |

---

## Visual Charts

![ROC and Precision-Recall Curves](outputs/charts/roc_pr_curves.png)
![Confusion Matrices Comparison](outputs/charts/confusion_matrices.png)
![Imbalance Handling Strategy Comparison](outputs/charts/resampling_comparison.png)
![Top 10 Fraud Predictive Features](outputs/charts/feature_importance.png)

---

## Files in `Week_02_Fraud_Detection/`

- [project2_fraud_pipeline.py](project2_fraud_pipeline.py) — Leak-free `imblearn` pipelines, Trap #1 & #2 demonstrations, 9 resampling/scaling comparisons, `GridSearchCV` tuning, OOF threshold calibration.
- [project2_visualizations.py](project2_visualizations.py) — Dark-theme ROC/PR curves, confusion matrices, resampling comparison, feature importance charts, and Markdown report generator.
- [Data_Science_Project_2.ipynb](Data_Science_Project_2.ipynb) — Walkthrough notebook with executed pipeline metrics.
- [outputs/PROJECT2_FRAUD_REPORT.md](outputs/PROJECT2_FRAUD_REPORT.md) — Full benchmark report.
- `outputs/fraud_transactions.csv` & `outputs/project2_results.json` — Benchmark dataset and metrics JSON.
- [tests/test_project2_pipeline.py](tests/test_project2_pipeline.py) — Unit & contract tests (`6` tests).

---

## Quickstart

```bash
cd Week_02_Fraud_Detection
python project2_fraud_pipeline.py
python project2_visualizations.py
python -m unittest discover -s tests -v
```
