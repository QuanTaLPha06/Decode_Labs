# Week 3 - Customer Segmentation (PCA + K-Means)

Unsupervised customer segmentation pipeline on a 22-column retail dataset (`2,400` customers, `20` numerical behavioral features plus `CustomerID` and `Gender`).

## Pipeline Steps

1. **Standardization (`StandardScaler`)**: Scales all 20 numeric features to zero mean and unit variance so high-magnitude dollar columns (`ElectronicsSpend`, `ApparelSpend`, `AnnualIncomeK`) do not dominate Euclidean distance.
2. **Dimensionality Reduction (`PCA`)**: Retains components covering 95% cumulative explained variance (`20 -> 5` components, `95.57%` variance retained), plus a 3-component projection (`93.12%` variance) for 2D/3D inspection.
3. **Cluster Selection (`KMeans`, `K = 1..10`)**: Evaluates Within-Cluster Sum of Squares (Elbow curvature via normalized Kneedle distance) and Silhouette scores (`K = 2..10`). Both point to `K = 4` (`Silhouette = 0.6758`).
4. **Centroids to Personas**: Inverse-transforms cluster centers back through PCA and `StandardScaler` into original physical units (`Age`, `AnnualIncomeK`, `SpendingScore`, purchase frequency, recency, cart abandonment) and assigns business segments.

## Summary Results

| Cluster | Persona | Customers | Avg Age | Avg Income | Spending Score | Suggested Action |
|---:|---|---:|---:|---:|---:|---|
| 0 | Affluent Conservatives | 600 | 42.2 | $88.3k | 15.4 | Extended warranties, quality guarantees, low-frequency outreach |
| 1 | High-Value Regulars | 600 | 31.9 | $86.5k | 86.4 | Early product access, VIP loyalty tiers, referral rewards |
| 2 | Low-Activity Churn Risk | 600 | 45.8 | $25.9k | 16.6 | Simple staple bundles and targeted win-back promo codes |
| 3 | Budget-Conscious Explorers | 600 | 24.7 | $25.7k | 81.2 | Flash sales, bundle discounts, buy-now-pay-later options |

## Visual Outputs

![PCA Variance](outputs/plots/pca_variance.png)
![Elbow and Silhouette Selection](outputs/plots/k_selection.png)
![2D and 3D PCA Clusters](outputs/plots/clusters_pca_3d.png)
![Persona Profiles](outputs/plots/persona_profiles.png)

## Files

- [customer_segmentation.py](customer_segmentation.py) - Scaling, PCA compression, K selection, inverse centroid reconstruction, persona assignment, and cluster-local neighbor lookup.
- [segmentation_plots.py](segmentation_plots.py) - Generates the 4 PNG charts and `outputs/SEGMENTATION_SUMMARY.md`.
- [Data_Science_Project_3.ipynb](Data_Science_Project_3.ipynb) - Step-by-step notebook with pipeline outputs.
- [tests/test_segmentation.py](tests/test_segmentation.py) - Unit tests (`7` tests).

## Usage

```bash
cd Week_03_Customer_Segmentation
python customer_segmentation.py
python segmentation_plots.py
python -m unittest discover -s tests -v
```
