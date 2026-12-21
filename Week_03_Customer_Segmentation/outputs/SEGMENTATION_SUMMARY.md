# Week 3 - Customer Segmentation Results

## 1. Input & Standardization
- Source: `generated:customer_data.csv` (2,400 customers, 20 numeric features + `CustomerID` and `Gender`).
- Unscaled scale imbalance: `ElectronicsSpend` and `ApparelSpend` account for `75.6%` of raw Euclidean variance.
- After `StandardScaler`: all 20 numeric features contribute equally (mean 0, unit variance).

## 2. PCA Dimensionality Reduction
- Cumulative explained variance threshold: `95%`.
- Retained components: `5` (out of 20), capturing `95.57%` total variance.
- 3D visualization subset (`PC1`..`PC3`): retains `93.12%` variance.

## 3. Choosing K (Elbow & Silhouette)
- Elbow inflection point (Kneedle curvature): `K = 4`.
- Highest Silhouette score: `K = 4` (`score = 0.6758`).

| K | WCSS | Silhouette Score |
|---:|---:|---:|
| 1 | 45,871.85 | - |
| 2 | 19,456.67 | 0.5278 |
| 3 | 11,207.05 | 0.5862 |
| 4 | 3,939.04 | 0.6758 |
| 5 | 3,633.78 | 0.5684 |
| 6 | 3,340.00 | 0.4557 |
| 7 | 3,064.28 | 0.3529 |
| 8 | 2,807.81 | 0.2433 |
| 9 | 2,691.25 | 0.2348 |
| 10 | 2,589.10 | 0.2218 |

## 4. Inverse-Transformed Centroids & Business Personas
| Cluster | Persona | Count | Avg Age | Avg Income | Spending Score | Female % | Recommended Action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Affluent Conservatives | 600 | 42.2 | $88.3k | 15.4 | 46.2% | Extended warranties, quality guarantees, and low-frequency curated outreach. |
| 1 | High-Value Regulars | 600 | 31.9 | $86.5k | 86.4 | 55.0% | Early product access, VIP loyalty tiers, and referral rewards. |
| 2 | Low-Activity Churn Risk | 600 | 45.8 | $25.9k | 16.6 | 42.2% | Simple staple bundles and targeted win-back promo codes. |
| 3 | Budget-Conscious Explorers | 600 | 24.7 | $25.7k | 81.2 | 56.2% | Flash sales, bundle discounts, and buy-now-pay-later options. |

## 5. Cluster-Scoped Nearest Neighbors Example
- Query customer `CUST3037` -> Cluster `2` (`Low-Activity Churn Risk`).
- Closest in-cluster peers: `CUST3202` (d=0.8158), `CUST2910` (d=0.9282), `CUST3243` (d=0.9406)

## 6. Plots
- `outputs/plots/pca_variance.png`
- `outputs/plots/k_selection.png`
- `outputs/plots/clusters_pca_3d.png`
- `outputs/plots/persona_profiles.png`