# DecodeLabs Data Science Project 1 — EDA & Experimental Benchmark Report

## 1. Dataset Overview
- **Source**: `Dataset for Data Analytics.xlsx` (`1200` rows, `1189` unique customers, `2023-01-01` to `2025-06-30`)
- **Raw Total Revenue**: `$1,264,761.96` | **Post-Winsorization Revenue**: `$1,264,371.82`
- **Order Completion Rate (`Delivered` or `Shipped`)**: `38.83%`

## 2. Phase 1 Experiment — Imputation Method Comparison (Mean/Mode vs. Group-Wise vs. KNN)

### A. Real Missingness (`CouponCode`: 309 / 1,200 = 25.75% > 20% Trigger)
| CouponCode | Known Ground Truth | Global Mode Fill | KNN (k=5) Imputed |
|---|---:|---:|---:|
| `FREESHIP` | 35.13% | 51.83% | 39.83% |
| `SAVE10` | 32.10% | 23.83% | 30.75% |
| `WINTER15` | 32.77% | 24.33% | 29.42% |

- **Total Variation Distance (TVD vs. Known)**: Global Mode = `0.16704` vs. KNN (k=5) = `0.04704`
- **Jensen-Shannon Divergence (JSD vs. Known)**: Global Mode = `0.020581` vs. KNN (k=5) = `0.001823`

### B. Controlled 25.92% Masked Benchmark (`TotalPrice`: True Std=819.51, True Skew=0.8914)
| Imputation Method | Masked MAE | Masked RMSE | Std Preservation (`pred/true`) | |Skew Shift| |
|---|---:|---:|---:|---:|
| Global Mean | 663.97 | 798.15 | 0.8685 | 0.1461 |
| Global Median | 638.40 | 826.32 | 0.8775 | 0.3602 |
| Group-Wise Median (Product) | 660.93 | 839.91 | 0.8794 | 0.3052 |
| KNN (k=5) | 181.92 | 244.05 | 0.9701 | 0.0096 |

## 3. Outlier Isolation: IQR vs. Z-Score
- `TotalPrice` exhibits right skewness (`0.891`), causing parametric `|Z| > 3` to detect **0 outliers** while non-parametric IQR (`Q3 + 1.5 * IQR = 3330.41`) detects and caps **8 upper-tail anomalies** via `numpy.clip`, preserving all 1,200 rows.

## 4. Phase 2 Experiment — Vectorized Engine vs. Procedural Iteration
- **Workload**: `60,000` rows
- **Python `iterrows()`**: `1,267.22 ms`
- **Vectorized NumPy/Pandas**: `3.87 ms` (**327.3x faster**)

## 5. Phase 3 Verification — Lazy Contracts, Online Store & Point-in-Time Joins
- **Lazy Contract Stress Test**: Injected `4` simultaneous defects -> captured `5` rule violations in a single `failure_cases` pass without crashing on the first error.
- **Point-in-Time Temporal Join (`T <= T_event`)**: Repeat customer `C14847` had `0` prior orders at `T1` (`ORD200236`) and `1` at `T2` (`ORD200664`), guaranteeing zero future leakage.
- **Online Store Indexed Lookup Latency**: Mean `0.038 ms`, P95 `0.036 ms` (well below 10 ms SLA).

## 6. Generated Visual Charts
- `outputs/charts/coupon_imputation_comparison.svg`
- `outputs/charts/totalprice_iqr_distribution.svg`
- `outputs/charts/eda_revenue_by_product.svg`
- `outputs/charts/vectorization_speedup.svg`