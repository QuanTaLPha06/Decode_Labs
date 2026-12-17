# DecodeLabs Data Science Industrial Training — Weekly Projects

Repository containing all weekly Data Science engineering milestones for **DecodeLabs (Batch 2026)**, structured cleanly by project folder.

---

## Weekly Projects Index

| Week | Project | Core Focus & Stack | Folder |
|---|---|---|---|
| **Week 1** | **Advanced EDA & Feature Engineering** | 3-Phase Enterprise IPO Pipeline, Missing Data Decision Matrix (`<5%` / `5–20%` / `>20%` KNN), IQR Winsorization, Vectorized NumPy/Pandas, OHE & Collinearity Eradication, Pandera-style `@check_io(lazy=True)`, Dual-Store Offline/Online Feature Serving | [Week_01_EDA_Feature_Engineering/](Week_01_EDA_Feature_Engineering/) |
| **Week 2** | **Supervised Learning — Leak-Free Fraud Detection** | Extreme Class Imbalance (`99.83% / 0.17%`), Accuracy Paradox & Pre-Split Leakage Proofs, `imblearn.pipeline.Pipeline` (`StandardScaler` + `SMOTE`), Logistic Regression vs. Random Forest, 5-Fold `StratifiedKFold` `GridSearchCV` (ROC-AUC / PR-AUC), OOF Threshold Calibration | [Week_02_Fraud_Detection/](Week_02_Fraud_Detection/) |

---

## Repository Structure

```
Decode_Labs/
├── README.md
├── requirements.txt
├── .gitignore
├── Week_01_EDA_Feature_Engineering/
│   ├── Data Science Project 1.pdf
│   ├── Dataset for Data Analytics.xlsx
│   ├── Data_Science_Project_1.ipynb
│   ├── project1_ipo_pipeline.py
│   ├── project1_eda_experiments.py
│   ├── README.md
│   ├── outputs/
│   └── tests/
└── Week_02_Fraud_Detection/
    ├── Data Science Project 2.pdf
    ├── Data_Science_Project_2.ipynb
    ├── project2_fraud_pipeline.py
    ├── project2_visualizations.py
    ├── README.md
    ├── outputs/
    └── tests/
```

---

## Setup & Verification

```bash
pip install -r requirements.txt

# Verify Week 1
python -m unittest discover -s Week_01_EDA_Feature_Engineering/tests -v

# Verify Week 2
python -m unittest discover -s Week_02_Fraud_Detection/tests -v
```
