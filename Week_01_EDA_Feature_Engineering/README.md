# DecodeLabs — Data Science Project 1: Advanced EDA & Feature Engineering

Enterprise **Input-Process-Output (IPO)** data engineering pipeline and experimental benchmark suite built for `Data Science Project 1.pdf` using `Dataset for Data Analytics.xlsx` (`1,200` orders x `14` columns, `1,189` unique customers).

---

## Architecture Overview

```
Raw Excel (1,200 x 14)
   │
   ▼
[PHASE 1: Input Fidelity]
   ├─ Missingness Signal Preservation (`CouponWasMissing`)
   ├─ Missing Data Decision Matrix (<5% drop | 5–20% group median/mode | >20% KNN k=5)
   └─ Non-Parametric IQR Winsorization (`numpy.clip` at Q3 + 1.5*IQR = 3330.41)
   │
   ▼
[PHASE 2: Vectorized Computation Engine]
   ├─ 100% Vectorized NumPy/Pandas Feature Engineering (10 new features)
   ├─ Point-in-Time Causal Customer History (`PriorCustomerOrders`, `PriorCustomerSpend`, T < T_event)
   ├─ Orthogonal Coordinate Space (One-Hot Encoding)
   └─ Target-Aware Collinearity Eradication (`|r| > 0.80` -> drop weaker predictor vs target)
   │
   ▼
[PHASE 3: Structural Contracts & Dual-Store Serving]
   ├─ `@check_io(lazy=True)` Runtime Contract Validation (collects all `failure_cases`)
   ├─ Offline Store (`outputs/cleaned_dataset.csv`, 1,200 x 40)
   ├─ Online Store (`outputs/online_feature_store.db`, indexed SQLite lookup)
   └─ Point-in-Time Retrieval (`get_historical_features_pit`, T <= T_event)
```

---

## Key Verified Results

### 1. Missing Data Imputation Benchmark (PDF Page 9 & Page 22)
- **`CouponCode` Real Missingness (`309 / 1,200 = 25.75% > 20%`)**:
  - **Global Mode Fill**: Total Variation Distance (`TVD`) = `0.16704`, Jensen-Shannon Divergence (`JSD`) = `0.020581` (distorts `FREESHIP` from `35.13%` to `51.83%`).
  - **Vectorized KNN (`k=5`)**: `TVD = 0.04704`, `JSD = 0.001823` (**3.5x lower TVD**, **11.3x lower JSD**).
- **Controlled `25.92%` Masked `TotalPrice` Benchmark** (True Std = `819.51`, Skew = `0.8914`):

| Method | Masked MAE | Masked RMSE | Std Preservation (`pred / true`) | \|Skew Shift\| |
|---|---:|---:|---:|---:|
| Global Mean | 663.97 | 798.15 | 0.8685 | 0.1461 |
| Global Median | 638.40 | 826.32 | 0.8775 | 0.3602 |
| Group-Wise Median (`Product`) | 660.93 | 839.91 | 0.8794 | 0.3052 |
| **KNN (`k=5`)** | **181.92** | **244.05** | **0.9701** | **0.0096** |

### 2. Outlier Neutralization: IQR vs. Z-Score (PDF Page 10–11)
- `TotalPrice` is right-skewed (`0.891`).
- Parametric `|Z| > 3` flags **0 outliers**.
- Non-parametric IQR (`Q3 + 1.5 * IQR = 3330.41`) detects and caps **8 upper-tail anomalies** via `numpy.clip`, preserving all `1,200` rows.

### 3. Vectorized Engine & Collinearity Eradication (PDF Page 12–16)
- **Vectorization vs. Iteration (`60,000` rows)**: Vectorized NumPy/Pandas completes in **`8.82 ms`** vs. Python `iterrows()` **`2,995.86 ms`** (**`339.8x` speedup**).
- **Collinearity Eradication (`|r| > 0.80`)**: Eliminated `CouponApplied` (`|r| = 1.0` with `CouponWasMissing`), leaving a full-rank continuous feature matrix (`rank = 8 / 8`).

### 4. Runtime Contracts & Feature Serving (PDF Page 18–20)
- **`@check_io(lazy=True)`**: Passed on final dataset (`0` failure cases); stress test with 4 injected defects simultaneously captured 5 rule violations without short-circuiting.
- **Online Store Lookup Latency**: Mean `0.059 ms`, P95 `0.080 ms`.

---

## Visual Charts

![CouponCode Imputation Comparison](outputs/charts/coupon_imputation_comparison.svg)
![TotalPrice IQR Distribution](outputs/charts/totalprice_iqr_distribution.svg)
![Revenue by Product](outputs/charts/eda_revenue_by_product.svg)
![Vectorization Speedup](outputs/charts/vectorization_speedup.svg)

---

## Project Structure

- [project1_ipo_pipeline.py](project1_ipo_pipeline.py) — Modular 3-Phase Enterprise IPO pipeline & CLI.
- [project1_eda_experiments.py](project1_eda_experiments.py) — Statistical experiments, benchmarks, SVG chart generator, and Markdown/JSON reporting.
- [Data_Science_Project_1.ipynb](Data_Science_Project_1.ipynb) — Walkthrough Jupyter Notebook covering EDA, pipeline phases, and benchmark outputs.
- [tests/test_project1_pipeline.py](tests/test_project1_pipeline.py) — Unit and integration test suite (`9` tests).
- [outputs/PROJECT1_EDA_REPORT.md](outputs/PROJECT1_EDA_REPORT.md) — Generated benchmark summary report.
- `outputs/cleaned_dataset.csv` — Offline Store output (`1,200 x 40`).
- `outputs/online_feature_store.db` — Online Store indexed SQLite database.
- `outputs/pipeline_audit.json` & `outputs/eda_and_experiments_summary.json` — Machine-readable audit & benchmark artifacts.

---

## Quickstart

```bash
pip install -r requirements.txt
python project1_ipo_pipeline.py
python project1_eda_experiments.py
python -m unittest discover -s tests -v
```
