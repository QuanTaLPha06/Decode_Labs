"""
Charts and markdown report generator for Week 3 customer segmentation.
Reads outputs produced by `customer_segmentation.py` (or runs the pipeline first).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from customer_segmentation import run_segmentation_pipeline

PALETTE = ["#2b5c8f", "#c94c38", "#5f6c7b", "#d99b26"]


def _style_paper_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#fbfaf6")
    ax.tick_params(colors="#1e293b", labelsize=9)
    ax.xaxis.label.set_color("#0f172a")
    ax.yaxis.label.set_color("#0f172a")
    ax.title.set_color("#0f172a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#cbd5e1")
    ax.grid(color="#e2e8f0", linestyle="--", linewidth=0.7)


def plot_pca_variance(summary: dict[str, Any], out_path: Path) -> None:
    evr = summary["phase2_pca"]["per_component_evr"]
    cum = summary["phase2_pca"]["cumulative_evr"]
    n_ret = summary["phase2_pca"]["components_retained"]
    comps = np.arange(1, len(evr) + 1)

    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor="#f5f2ea")
    _style_paper_axes(ax)
    ax.bar(comps, evr, color="#94a3b8", alpha=0.65, label="Individual EVR")
    ax.plot(comps, cum, color="#132238", marker="o", markersize=4.5, linewidth=2.0, label="Cumulative EVR")
    ax.axhline(0.95, color="#c94c38", linestyle="--", linewidth=1.6, label="95% Threshold")
    ax.axvline(n_ret, color="#d99b26", linestyle=":", linewidth=1.8, label=f"Retained = {n_ret} PCs ({summary['phase2_pca']['retained_variance_ratio']*100:.1f}%)")
    ax.set_xticks(comps)
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("PCA Cumulative Explained Variance (20 Features -> 5 Components)", fontweight="bold")
    ax.legend(loc="center right", facecolor="#fbfaf6", edgecolor="#cbd5e1", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def plot_k_selection(summary: dict[str, Any], out_path: Path) -> None:
    km = summary["phase3_kmeans"]
    ks = km["ks"]
    wcss = km["wcss"]
    sil_ks = sorted(int(k) for k in km["silhouette_scores"])
    sils = [km["silhouette_scores"][str(k)] for k in sil_ks]
    elbow_k = km["elbow_k"]
    sil_k = km["silhouette_best_k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor="#f5f2ea")

    _style_paper_axes(ax1)
    ax1.plot(ks, wcss, color="#132238", marker="o", linewidth=2.2)
    elbow_wcss = wcss[ks.index(elbow_k)]
    ax1.scatter([elbow_k], [elbow_wcss], color="#c94c38", s=110, zorder=5, label=f"Elbow K = {elbow_k}")
    ax1.set_xticks(ks)
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (WCSS)")
    ax1.set_title("Elbow Method (Max Curvature)", fontweight="bold")
    ax1.legend(facecolor="#fbfaf6", edgecolor="#cbd5e1")

    _style_paper_axes(ax2)
    colors = ["#c94c38" if k == sil_k else "#2b5c8f" for k in sil_ks]
    bars = ax2.bar(sil_ks, sils, color=colors, width=0.58)
    for bar, val in zip(bars, sils):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=8.5, color="#0f172a")
    ax2.set_xticks(sil_ks)
    ax2.set_ylim(0, max(sils) * 1.18)
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Mean Silhouette Score")
    ax2.set_title(f"Silhouette Analysis (Peak at K = {sil_k})", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def plot_clusters_pca_3d(df_seg: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(13.5, 5.5), facecolor="#f5f2ea")

    ax2d = fig.add_subplot(1, 2, 1)
    _style_paper_axes(ax2d)

    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    ax3d.set_facecolor("#fbfaf6")

    clusters = sorted(df_seg["Cluster"].unique())
    for idx, cid in enumerate(clusters):
        sub = df_seg[df_seg["Cluster"] == cid]
        label = f"C{cid}: {sub['Persona'].iloc[0]} ({len(sub)})"
        color = PALETTE[idx % len(PALETTE)]
        ax2d.scatter(sub["PC1"], sub["PC2"], s=14, alpha=0.65, color=color, label=label)
        ax2d.scatter([sub["PC1"].mean()], [sub["PC2"].mean()], s=140, marker="X", color=color, edgecolor="#0f172a", linewidth=1.1, zorder=6)

        ax3d.scatter(sub["PC1"], sub["PC2"], sub["PC3"], s=12, alpha=0.55, color=color, label=label)

    ax2d.set_xlabel("PC1")
    ax2d.set_ylabel("PC2")
    ax2d.set_title("2D PCA Projection with Cluster Centroids", fontweight="bold")
    ax2d.legend(loc="best", fontsize=8, facecolor="#fbfaf6", edgecolor="#cbd5e1")

    ax3d.set_xlabel("PC1")
    ax3d.set_ylabel("PC2")
    ax3d.set_zlabel("PC3")
    ax3d.set_title("3D PCA Customer Segments", fontweight="bold", color="#0f172a")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def plot_persona_profiles(summary: dict[str, Any], out_path: Path) -> None:
    metrics = ["Age", "AnnualIncomeK", "SpendingScore", "PurchasesPerMonth", "DaysSinceLastOrder", "CartAbandonRate"]
    profiles = summary["phase4_personas"]

    raw_mat = np.array([[p["empirical_means"][m] for m in metrics] for p in profiles], dtype=float)
    mins = raw_mat.min(axis=0)
    spans = np.maximum(raw_mat.max(axis=0) - mins, 1e-9)
    norm_mat = (raw_mat - mins) / spans

    fig, ax = plt.subplots(figsize=(11.5, 4.8), facecolor="#f5f2ea")
    _style_paper_axes(ax)
    x = np.arange(len(metrics))
    w = 0.19
    for idx, prof in enumerate(profiles):
        offset = (idx - (len(profiles) - 1) / 2.0) * w
        ax.bar(
            x + offset,
            norm_mat[idx],
            width=w,
            color=PALETTE[idx % len(PALETTE)],
            label=f"C{prof['cluster']}: {prof['persona']}",
        )
    ax.set_xticks(x, labels=["Age", "Income ($k)", "Spending\nScore", "Purchases\n/ Mo", "Days Since\nOrder", "Cart\nAbandon"], fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Relative Level Across Segments (0 = Min, 1 = Max)")
    ax.set_title("Persona Profiles Across Physical Behavioral Metrics", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, facecolor="#fbfaf6", edgecolor="#cbd5e1", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def write_markdown_summary(summary: dict[str, Any], out_path: Path) -> None:
    ds = summary["dataset"]
    p1 = summary["phase1_scaling"]
    p2 = summary["phase2_pca"]
    p3 = summary["phase3_kmeans"]
    personas = summary["phase4_personas"]
    nbr = summary["cluster_scoped_neighbors_demo"]

    lines = [
        "# Week 3 - Customer Segmentation Results",
        "",
        "## 1. Input & Standardization",
        f"- Source: `{ds['source']}` ({ds['rows']:,} customers, {ds['numeric_feature_count']} numeric features + `CustomerID` and `Gender`).",
        f"- Unscaled scale imbalance: `{p1['top2_unscaled_variance_cols'][0]}` and `{p1['top2_unscaled_variance_cols'][1]}` account for `{p1['top2_unscaled_variance_share']*100:.1f}%` of raw Euclidean variance.",
        f"- After `StandardScaler`: all {ds['numeric_feature_count']} numeric features contribute equally (mean 0, unit variance).",
        "",
        "## 2. PCA Dimensionality Reduction",
        f"- Cumulative explained variance threshold: `{p2['variance_threshold']*100:.0f}%`.",
        f"- Retained components: `{p2['components_retained']}` (out of {ds['numeric_feature_count']}), capturing `{p2['retained_variance_ratio']*100:.2f}%` total variance.",
        f"- 3D visualization subset (`PC1`..`PC3`): retains `{p2['pca_3d_variance_ratio']*100:.2f}%` variance.",
        "",
        "## 3. Choosing K (Elbow & Silhouette)",
        f"- Elbow inflection point (Kneedle curvature): `K = {p3['elbow_k']}`.",
        f"- Highest Silhouette score: `K = {p3['silhouette_best_k']}` (`score = {p3['silhouette_scores'][str(p3['silhouette_best_k'])]}`).",
        "",
        "| K | WCSS | Silhouette Score |",
        "|---:|---:|---:|",
    ]
    for k, w in zip(p3["ks"], p3["wcss"]):
        sil = p3["silhouette_scores"].get(str(k), "-")
        lines.append(f"| {k} | {w:,.2f} | {sil} |")

    lines.extend([
        "",
        "## 4. Inverse-Transformed Centroids & Business Personas",
        "| Cluster | Persona | Count | Avg Age | Avg Income | Spending Score | Female % | Recommended Action |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    for prof in personas:
        m = prof["empirical_means"]
        lines.append(
            f"| {prof['cluster']} | {prof['persona']} | {prof['customer_count']} | "
            f"{m.get('Age', 0):.1f} | ${m.get('AnnualIncomeK', 0):.1f}k | "
            f"{m.get('SpendingScore', 0):.1f} | {prof['female_pct']:.1f}% | {prof['recommended_action']} |"
        )

    lines.extend([
        "",
        "## 5. Cluster-Scoped Nearest Neighbors Example",
        f"- Query customer `{nbr['query_customer_id']}` -> Cluster `{nbr['query_cluster']}` (`{nbr['query_persona']}`).",
        f"- Closest in-cluster peers: " + ", ".join(
            f"`{n['customer_id']}` (d={n['pca_distance']})" for n in nbr["nearest_same_cluster_neighbors"]
        ),
        "",
        "## 6. Plots",
        "- `outputs/plots/pca_variance.png`",
        "- `outputs/plots/k_selection.png`",
        "- `outputs/plots/clusters_pca_3d.png`",
        "- `outputs/plots/persona_profiles.png`",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_all_plots(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent
    out_dir = root / "outputs"
    summary_path = out_dir / "segmentation_summary.json"
    seg_csv = out_dir / "segmented_customers.csv"

    if summary_path.exists() and seg_csv.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        df_seg = pd.read_csv(seg_csv)
    else:
        summary = run_segmentation_pipeline(output_dir=out_dir)
        df_seg = pd.read_csv(seg_csv)

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_pca_variance(summary, plots_dir / "pca_variance.png")
    plot_k_selection(summary, plots_dir / "k_selection.png")
    plot_clusters_pca_3d(df_seg, plots_dir / "clusters_pca_3d.png")
    plot_persona_profiles(summary, plots_dir / "persona_profiles.png")
    write_markdown_summary(summary, out_dir / "SEGMENTATION_SUMMARY.md")
    print(f"[PLOTS] Wrote charts and summary report under {out_dir}")
    return summary


if __name__ == "__main__":
    build_all_plots()
