"""
Customer segmentation pipeline using StandardScaler, PCA, and K-Means clustering.

Workflow:
1. Scale numerical behavioral features so high-magnitude columns do not dominate distance.
2. Compress correlated dimensions with PCA using the 95% cumulative variance threshold.
3. Choose cluster count K with the Elbow (WCSS curvature) and Silhouette metrics.
4. Map PCA centroids back to original units and label business personas.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "Age",
    "AnnualIncomeK",
    "SpendingScore",
    "PurchasesPerMonth",
    "AvgOrderValue",
    "DaysSinceLastOrder",
    "WebsiteVisitsPerMonth",
    "MobileAppSessions",
    "EmailOpenRate",
    "CartAbandonRate",
    "SupportTickets",
    "ReturnRate",
    "TenureYears",
    "DiscountUsageRate",
    "ElectronicsSpend",
    "ApparelSpend",
    "GrocerySpend",
    "HomeSpend",
    "WeekendOrderRatio",
    "ReferralsCount",
]


def generate_retail_customers(n_customers: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Create a 22-column unlabeled retail customer dataset with 4 underlying segments."""
    rng = np.random.default_rng(seed)
    sizes = [n_customers // 4] * 3
    sizes.append(n_customers - sum(sizes))

    # Realistic correlated retail profiles across 4 behavioral regimes:
    # 0: High income, low spend frequency (Affluent Conservatives)
    # 1: High income, high spend frequency (High-Value Regulars)
    # 2: Lower income, high spend frequency (Budget-Conscious Explorers)
    # 3: Lower income, low activity (Low-Activity / Churn Risk)
    rows = []
    cust_idx = 1000
    specs = [
        # (age, incK, spend, engage, churn_risk, tenure, p_female)
        (41.5, 88.5, 17.5, -0.8, 0.2, 6.2, 0.48),
        (32.5, 86.5, 82.0, 1.4, -1.1, 5.8, 0.54),
        (25.0, 26.0, 79.5, 1.2, 0.4, 2.0, 0.60),
        (45.0, 26.5, 21.0, -1.3, 1.3, 3.1, 0.42),
    ]

    for cnt, (age_m, inc_m, spd_m, eng_m, ch_m, ten_m, p_fem) in zip(sizes, specs):
        # Latent factors create realistic inter-feature correlations
        income_z = rng.normal(0.0, 1.0, size=cnt)
        engage_z = rng.normal(eng_m, 0.45, size=cnt)
        churn_z = rng.normal(ch_m, 0.45, size=cnt)
        spend_factor = rng.normal(spd_m, 5.5, size=cnt)

        age = np.clip(np.round(rng.normal(age_m, 3.8, size=cnt) - 0.6 * engage_z), 18, 72)
        annual_inc = np.clip(inc_m + 6.5 * income_z, 14.0, 145.0)
        spending = np.clip(spend_factor + 2.0 * engage_z - 1.5 * churn_z, 1.0, 99.0)
        tenure = np.clip(rng.normal(ten_m, 0.8, size=cnt) + 0.3 * income_z, 0.2, 15.0)

        purchases = np.clip(1.2 + 0.065 * spending + 1.1 * engage_z + rng.normal(0, 0.35, cnt), 0.3, 15.0)
        aov = np.clip(32.0 + 2.1 * annual_inc - 12.0 * churn_z + rng.normal(0, 10.0, cnt), 15.0, 420.0)
        recency = np.clip(np.round(42.0 - 0.30 * spending + 22.0 * churn_z + rng.normal(0, 6.0, cnt)), 1, 180)

        web_visits = np.clip(np.round(9.0 + 5.5 * engage_z + 0.05 * spending + rng.normal(0, 1.2, cnt)), 0, 40)
        app_sessions = np.clip(np.round(11.0 + 7.0 * engage_z + 0.08 * spending + rng.normal(0, 1.5, cnt)), 0, 50)
        email_open = np.clip(0.32 + 0.14 * engage_z - 0.06 * churn_z + rng.normal(0, 0.04, cnt), 0.02, 0.96)
        cart_abandon = np.clip(0.45 - 0.12 * engage_z + 0.11 * churn_z + rng.normal(0, 0.04, cnt), 0.02, 0.95)
        support_tix = np.clip(np.round(1.5 + 0.9 * churn_z - 0.2 * engage_z + rng.normal(0, 0.5, cnt)), 0, 9)
        return_rate = np.clip(0.11 + 0.04 * churn_z - 0.015 * engage_z + rng.normal(0, 0.02, cnt), 0.0, 0.50)

        discount_use = np.clip(0.55 - 0.004 * annual_inc + 0.08 * engage_z + rng.normal(0, 0.05, cnt), 0.02, 0.96)
        elec_spend = np.clip(80.0 + 9.5 * annual_inc + 4.5 * spending + rng.normal(0, 65.0, cnt), 20.0, 2600.0)
        apparel_spend = np.clip(60.0 + 3.2 * annual_inc + 7.8 * spending + rng.normal(0, 55.0, cnt), 20.0, 2400.0)
        grocery_spend = np.clip(260.0 + 2.5 * annual_inc + 2.4 * spending + rng.normal(0, 45.0, cnt), 40.0, 1600.0)
        home_spend = np.clip(110.0 + 5.8 * annual_inc + 2.2 * spending + rng.normal(0, 50.0, cnt), 20.0, 1800.0)
        weekend_ratio = np.clip(0.48 + 0.14 * engage_z - 0.05 * churn_z + rng.normal(0, 0.05, cnt), 0.05, 0.98)
        referrals = np.clip(np.round(2.0 + 1.4 * engage_z + 0.015 * spending + rng.normal(0, 0.5, cnt)), 0, 14)

        data = np.column_stack([
            age, annual_inc, spending, purchases, aov, recency, web_visits, app_sessions,
            email_open, cart_abandon, support_tix, return_rate, tenure, discount_use,
            elec_spend, apparel_spend, grocery_spend, home_spend, weekend_ratio, referrals,
        ])
        genders = rng.choice(["Female", "Male"], size=cnt, p=[p_fem, 1.0 - p_fem])
        block = pd.DataFrame(np.round(data, 3), columns=FEATURE_COLUMNS)
        block.insert(0, "Gender", genders)
        block.insert(0, "CustomerID", [f"CUST{cust_idx + k}" for k in range(cnt)])
        cust_idx += cnt
        rows.append(block)

    df = pd.concat(rows, ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_customer_data(input_path: Path | None, default_out: Path) -> tuple[pd.DataFrame, list[str], str]:
    """Load an external customer CSV or create the default 22-column dataset."""
    if input_path is not None and input_path.exists():
        df = pd.read_csv(input_path)
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() not in {"customerid", "id"}]
        if len(num_cols) < 3:
            raise ValueError(f"Need at least 3 numeric columns in {input_path}, found {len(num_cols)}.")
        return df, num_cols, f"external:{input_path.name}"

    default_out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_retail_customers(n_customers=2400, seed=42)
    df.to_csv(default_out, index=False)
    return df, FEATURE_COLUMNS, f"generated:{default_out.name}"


def check_scale_distortion(X_raw: np.ndarray, X_scaled: np.ndarray, feature_names: list[str], k: int = 4) -> dict[str, Any]:
    """
    Compare cluster spread on unscaled vs standardized features to measure how large-unit
    columns (like spend in dollars vs open rate in [0, 1]) skew Euclidean distance.
    """
    km_raw = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_raw)
    km_scl = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)

    # Share of total raw variance explained by top 2 high-magnitude columns
    col_vars = np.var(X_raw, axis=0)
    top2_idx = np.argsort(col_vars)[::-1][:2]
    top2_var_share = float(col_vars[top2_idx].sum() / max(col_vars.sum(), 1e-12))

    sil_raw = float(silhouette_score(X_raw, km_raw.labels_))
    sil_scl = float(silhouette_score(X_scaled, km_scl.labels_))

    return {
        "top2_unscaled_variance_cols": [feature_names[i] for i in top2_idx],
        "top2_unscaled_variance_share": round(top2_var_share, 4),
        "unscaled_silhouette_on_raw": round(sil_raw, 4),
        "scaled_silhouette": round(sil_scl, 4),
        "raw_labels": km_raw.labels_,
    }


def detect_elbow_k(ks: list[int], wcss: list[float]) -> int:
    """
    Find the elbow K as the point with maximum perpendicular distance
    to the normalized line connecting the first and last points on the WCSS curve.
    """
    k_arr = np.asarray(ks, dtype=float)
    w_arr = np.asarray(wcss, dtype=float)
    k_norm = (k_arr - k_arr.min()) / max(float(k_arr.max() - k_arr.min()), 1e-12)
    w_norm = (w_arr - w_arr.min()) / max(float(w_arr.max() - w_arr.min()), 1e-12)

    p1 = np.array([k_norm[0], w_norm[0]])
    p2 = np.array([k_norm[-1], w_norm[-1]])
    line_vec = p2 - p1
    line_norm = float(np.linalg.norm(line_vec))
    if line_norm == 0:
        return ks[0]

    best_k = ks[0]
    best_dist = -1.0
    for k_raw, kx, wx in zip(ks, k_norm, w_norm):
        pt = np.array([kx, wx])
        dist = abs(line_vec[0] * (p1[1] - pt[1]) - (p1[0] - pt[0]) * line_vec[1]) / line_norm
        if dist > best_dist:
            best_dist = dist
            best_k = k_raw
    return int(best_k)


def evaluate_k_range(X_pca: np.ndarray, k_min: int = 1, k_max: int = 10, seed: int = 42) -> dict[str, Any]:
    """Run K-Means across K=1..10 and compute WCSS (Elbow) and Silhouette scores (K>=2)."""
    ks_all = list(range(k_min, k_max + 1))
    wcss: list[float] = []
    silhouettes: dict[int, float] = {}

    for k in ks_all:
        km = KMeans(n_clusters=k, n_init=15, random_state=seed)
        labels = km.fit_predict(X_pca)
        wcss.append(round(float(km.inertia_), 2))
        if k >= 2:
            silhouettes[k] = round(float(silhouette_score(X_pca, labels)), 4)

    elbow_k = detect_elbow_k(ks_all, wcss)
    silhouette_best_k = max(silhouettes, key=lambda k: silhouettes[k])

    return {
        "ks": ks_all,
        "wcss": wcss,
        "silhouette_scores": {str(k): v for k, v in silhouettes.items()},
        "elbow_k": elbow_k,
        "silhouette_best_k": int(silhouette_best_k),
        "chosen_k": int(silhouette_best_k),
    }


def assign_persona_labels(centroid_df: pd.DataFrame) -> list[dict[str, str]]:
    """Assign human-readable segment names and marketing actions from physical centroids."""
    inc_col = "AnnualIncomeK" if "AnnualIncomeK" in centroid_df.columns else centroid_df.columns[0]
    spd_col = "SpendingScore" if "SpendingScore" in centroid_df.columns else centroid_df.columns[min(1, len(centroid_df.columns) - 1)]

    inc_med = float(centroid_df[inc_col].median())
    spd_med = float(centroid_df[spd_col].median())

    personas: list[dict[str, str]] = []
    for _, row in centroid_df.iterrows():
        high_inc = float(row[inc_col]) >= inc_med
        high_spd = float(row[spd_col]) >= spd_med
        if high_inc and high_spd:
            personas.append({
                "persona": "High-Value Regulars",
                "action": "Early product access, VIP loyalty tiers, and referral rewards.",
            })
        elif high_inc and not high_spd:
            personas.append({
                "persona": "Affluent Conservatives",
                "action": "Extended warranties, quality guarantees, and low-frequency curated outreach.",
            })
        elif not high_inc and high_spd:
            personas.append({
                "persona": "Budget-Conscious Explorers",
                "action": "Flash sales, bundle discounts, and buy-now-pay-later options.",
            })
        else:
            personas.append({
                "persona": "Low-Activity Churn Risk",
                "action": "Simple staple bundles and targeted win-back promo codes.",
            })
    return personas


def find_similar_customers_in_cluster(
    df_out: pd.DataFrame,
    X_pca: np.ndarray,
    query_idx: int = 0,
    top_n: int = 3,
) -> dict[str, Any]:
    """Find nearest customers inside the same PCA cluster for cluster-scoped recommendations."""
    target_cluster = int(df_out.iloc[query_idx]["Cluster"])
    same_cluster_mask = (df_out["Cluster"] == target_cluster).to_numpy()
    candidate_indices = np.where(same_cluster_mask)[0]
    candidate_indices = candidate_indices[candidate_indices != query_idx]

    q_vec = X_pca[query_idx]
    dists = np.linalg.norm(X_pca[candidate_indices] - q_vec, axis=1)
    nearest_pos = np.argsort(dists)[:top_n]
    nearest_idx = candidate_indices[nearest_pos]

    neighbors = []
    for idx, dist in zip(nearest_idx, dists[nearest_pos]):
        neighbors.append({
            "customer_id": str(df_out.iloc[idx].get("CustomerID", idx)),
            "cluster": int(df_out.iloc[idx]["Cluster"]),
            "pca_distance": round(float(dist), 4),
            "annual_income_k": round(float(df_out.iloc[idx].get("AnnualIncomeK", 0.0)), 1),
            "spending_score": round(float(df_out.iloc[idx].get("SpendingScore", 0.0)), 1),
        })

    return {
        "query_customer_id": str(df_out.iloc[query_idx].get("CustomerID", query_idx)),
        "query_cluster": target_cluster,
        "query_persona": str(df_out.iloc[query_idx]["Persona"]),
        "nearest_same_cluster_neighbors": neighbors,
    }


def run_segmentation_pipeline(
    input_path: Path | None = None,
    output_dir: Path | None = None,
    variance_threshold: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the 4-phase Scale -> PCA -> K-Means -> Persona segmentation pipeline."""
    root = Path(__file__).resolve().parent
    out_dir = output_dir or (root / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = out_dir / "customer_data.csv"
    df, feat_cols, source_desc = load_customer_data(input_path, raw_csv)
    X_raw = df[feat_cols].to_numpy(dtype=float)

    # Phase 1: Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    scale_check = check_scale_distortion(X_raw, X_scaled, feat_cols, k=4)

    # Phase 2: PCA compression (95% cumulative variance + 3D projection for plotting)
    pca_full = PCA(random_state=seed).fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    pca = PCA(n_components=variance_threshold, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)

    pca_3d = PCA(n_components=3, random_state=seed)
    X_3d = pca_3d.fit_transform(X_scaled)

    # Phase 3: K-Means search across K = 1..10
    k_eval = evaluate_k_range(X_pca, k_min=1, k_max=10, seed=seed)
    chosen_k = k_eval["chosen_k"]

    kmeans = KMeans(n_clusters=chosen_k, n_init=20, random_state=seed)
    cluster_labels = kmeans.fit_predict(X_pca)

    # Phase 4: Reverse-engineer PCA centroids back to original units
    centroids_scaled = pca.inverse_transform(kmeans.cluster_centers_)
    centroids_original = scaler.inverse_transform(centroids_scaled)
    centroid_df = pd.DataFrame(centroids_original, columns=feat_cols).round(2)

    persona_meta = assign_persona_labels(centroid_df)
    cluster_to_persona = {idx: persona_meta[idx]["persona"] for idx in range(chosen_k)}
    cluster_to_action = {idx: persona_meta[idx]["action"] for idx in range(chosen_k)}

    df_out = df.copy()
    df_out["PC1"] = np.round(X_3d[:, 0], 4)
    df_out["PC2"] = np.round(X_3d[:, 1], 4)
    df_out["PC3"] = np.round(X_3d[:, 2], 4)
    df_out["Cluster"] = cluster_labels
    df_out["Persona"] = [cluster_to_persona[c] for c in cluster_labels]

    segmented_csv = out_dir / "segmented_customers.csv"
    df_out.to_csv(segmented_csv, index=False)

    # Build summary stats per cluster (empirical averages + reconstructed centroids)
    cluster_profiles = []
    for cid in range(chosen_k):
        sub = df_out[df_out["Cluster"] == cid]
        female_pct = float((sub["Gender"] == "Female").mean() * 100.0) if "Gender" in sub.columns else 0.0
        profile = {
            "cluster": cid,
            "persona": cluster_to_persona[cid],
            "recommended_action": cluster_to_action[cid],
            "customer_count": int(len(sub)),
            "share_pct": round(float(len(sub) / len(df_out) * 100.0), 2),
            "female_pct": round(female_pct, 1),
            "reconstructed_centroid": {c: float(centroid_df.loc[cid, c]) for c in feat_cols},
            "empirical_means": {c: round(float(sub[c].mean()), 2) for c in feat_cols},
        }
        cluster_profiles.append(profile)

    nearest_demo = find_similar_customers_in_cluster(df_out, X_pca, query_idx=0, top_n=3)

    summary = {
        "dataset": {
            "source": source_desc,
            "rows": int(len(df)),
            "numeric_feature_count": len(feat_cols),
            "features": feat_cols,
        },
        "phase1_scaling": {
            "top2_unscaled_variance_cols": scale_check["top2_unscaled_variance_cols"],
            "top2_unscaled_variance_share": scale_check["top2_unscaled_variance_share"],
            "unscaled_silhouette_on_raw": scale_check["unscaled_silhouette_on_raw"],
            "scaled_silhouette_20d": scale_check["scaled_silhouette"],
        },
        "phase2_pca": {
            "variance_threshold": variance_threshold,
            "components_retained": int(pca.n_components_),
            "retained_variance_ratio": round(float(pca.explained_variance_ratio_.sum()), 4),
            "per_component_evr": [round(float(v), 4) for v in pca_full.explained_variance_ratio_],
            "cumulative_evr": [round(float(v), 4) for v in cum_var],
            "pca_3d_variance_ratio": round(float(pca_3d.explained_variance_ratio_.sum()), 4),
        },
        "phase3_kmeans": k_eval,
        "phase4_personas": cluster_profiles,
        "cluster_scoped_neighbors_demo": nearest_demo,
    }

    summary_path = out_dir / "segmentation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[DATA] Loaded {len(df)} customers with {len(feat_cols)} numeric features ({source_desc})")
    print(f"[SCALE] Top 2 raw cols account for {scale_check['top2_unscaled_variance_share']*100:.1f}% of unscaled variance")
    print(f"[PCA] Compressed {len(feat_cols)} features -> {pca.n_components_} components ({pca.explained_variance_ratio_.sum()*100:.2f}% variance)")
    print(f"[KMEANS] Elbow K={k_eval['elbow_k']}, Silhouette peak K={k_eval['silhouette_best_k']} (score={k_eval['silhouette_scores'][str(chosen_k)]})")
    for prof in cluster_profiles:
        print(
            f"  Cluster {prof['cluster']} ({prof['persona']}): n={prof['customer_count']}, "
            f"Income=${prof['empirical_means'].get('AnnualIncomeK', 0):.1f}k, "
            f"Score={prof['empirical_means'].get('SpendingScore', 0):.1f}, "
            f"Age={prof['empirical_means'].get('Age', 0):.1f}"
        )
    print(f"[OUTPUT] Saved {segmented_csv} and {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Customer Segmentation Pipeline (PCA + K-Means)")
    parser.add_argument("--input", type=Path, default=None, help="Optional path to external customer CSV")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Output folder for segmented CSV and JSON summary",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_segmentation_pipeline(input_path=args.input, output_dir=args.output_dir)
