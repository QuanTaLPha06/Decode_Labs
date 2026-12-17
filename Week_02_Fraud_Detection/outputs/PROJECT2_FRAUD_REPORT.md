# DecodeLabs Data Science Project 2 — Supervised Fraud Detection Report

## 1. Dataset & Imbalance Profile
- **Source**: `generated:fraud_transactions.csv` (`25,000` transactions)
- **Class Balance**: `24,958` Legitimate (`99.83%`) vs. `42` Fraudulent (`0.17%`)
- **Strict Stratified Split (80/20 BEFORE any scaling or SMOTE)**: Train = `20,000` (`34` fraud) | Untouched Test = `5,000` (`8` fraud)

## 2. Trap #1 — The Accuracy Paradox
- A `DummyClassifier(strategy='most_frequent')` predicting every transaction as Legitimate achieves **`99.84%` Accuracy** while catching **`0` / `8`** frauds (**Recall = `0.0000`**, **ROC-AUC = `0.5000`**).

## 3. Trap #2 — Pre-Split SMOTE Leakage vs. Leak-Free Pipeline
- **Leaky Pre-Split SMOTE** (oversampling before splitting): Apparent Test ROC-AUC = `1.0000`, Recall = `1.0000`, Precision = `1.0000` (artificially inflated by near-duplicate synthetic test pairs).
- **Leak-Free `imblearn` Pipeline** (SMOTE strictly inside training split): Honest Untouched Test ROC-AUC = `0.9997`.

## 4. Resampling & Scaling Strategy Comparison (Untouched Test Fold)
| Strategy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | LR Iters |
|---|---:|---:|---:|---:|---:|---:|
| `LR_Unscaled_NoSMOTE` | 0.7143 | 0.6250 | 0.6667 | 0.9777 | 0.6673 | 265 |
| `LR_Scaled_NoResample` | 0.7143 | 0.6250 | 0.6667 | 0.9801 | 0.6682 | 14 |
| `LR_Scaled_UnderSample` | 0.0348 | 1.0000 | 0.0672 | 0.9977 | 0.4324 | 18 |
| `LR_Scaled_OverSample` | 0.1321 | 0.8750 | 0.2295 | 0.9823 | 0.5633 | 22 |
| `LR_Scaled_SMOTE` | 0.1458 | 0.8750 | 0.2500 | 0.9862 | 0.5974 | 24 |
| `RF_NoResample` | 1.0000 | 0.3750 | 0.5455 | 0.9992 | 0.7262 | - |
| `RF_UnderSample` | 0.0656 | 1.0000 | 0.1231 | 1.0000 | 0.9861 | - |
| `RF_OverSample` | 0.0000 | 0.0000 | 0.0000 | 0.9999 | 0.9594 | - |
| `RF_SMOTE` | 1.0000 | 0.3750 | 0.5455 | 0.9999 | 0.9503 | - |

## 5. `GridSearchCV` + 5-Fold `StratifiedKFold` Results

### A. Linear Pipeline (`StandardScaler -> SMOTE -> LogisticRegression`)
- **Best Params**: `{'classifier__C': 1.0, 'smote__k_neighbors': 7}` | **5-Fold CV ROC-AUC**: `0.9880`
- **Test @0.50**: Precision = `0.1458`, Recall = `0.8750`, F1 = `0.2500`, **ROC-AUC = `0.9845`**, PR-AUC = `0.5966`
- **Test @OOF-Calibrated (1.0000)**: Precision = `0.5000`, Recall = `0.5000`, F1 = `0.5000`

### B. Ensemble Pipeline (`SMOTE -> RandomForestClassifier`)
- **Best Params**: `{'classifier__max_depth': 20, 'smote__k_neighbors': 7}` | **5-Fold CV ROC-AUC**: `0.9843`
- **Test @0.50**: Precision = `1.0000`, Recall = `0.3750`, F1 = `0.5455`, **ROC-AUC = `0.9999`**, PR-AUC = `0.9427`
- **Test @OOF-Calibrated (0.2333)**: **Precision = `0.8750`**, **Recall = `0.8750`**, **F1 = `0.8750`**, Confusion Matrix = `{'tn': 4991, 'fp': 1, 'fn': 1, 'tp': 7}`

## 6. Generated Visual Charts
- `outputs/charts/roc_pr_curves.png`
- `outputs/charts/confusion_matrices.png`
- `outputs/charts/resampling_comparison.png`
- `outputs/charts/feature_importance.png`