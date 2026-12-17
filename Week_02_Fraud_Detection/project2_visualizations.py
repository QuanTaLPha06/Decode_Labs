"""
DecodeLabs Data Science Project 2: Visualizations & Diagnostic Report
Generates publication-grade dark-theme plots and `PROJECT2_FRAUD_REPORT.md`
for the Leak-Free Fraud Detection Pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from project2_fraud_pipeline import run_project2_pipeline


def _style_dark_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#0c1c36")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e3a5f")
    ax.grid(color="#1e3a5f", linestyle="--", linewidth=0.6, alpha=0.6)


def plot_roc_and_pr_curves(
    results: dict[str, Any],
    curves: dict[str, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="#08162b")

    lr_m = results["tuned_gridsearch_models"]["logistic_regression_tuned"]["test_metrics"]
    rf_m = results["tuned_gridsearch_models"]["random_forest_tuned"]["test_metrics"]
    base_rate = results["dataset"]["fraud_rate_pct"] / 100.0

    # ROC Curve
    _style_dark_axes(ax1)
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Dummy (ROC-AUC = 0.5000)")
    ax1.plot(
        curves["logistic_regression"]["fpr"],
        curves["logistic_regression"]["tpr"],
        color="#22d3ee",
        linewidth=2.2,
        label=f"Tuned LR + SMOTE (ROC-AUC = {lr_m['roc_auc']:.4f})",
    )
    ax1.plot(
        curves["random_forest"]["fpr"],
        curves["random_forest"]["tpr"],
        color="#facc15",
        linewidth=2.4,
        label=f"Tuned RF + SMOTE (ROC-AUC = {rf_m['roc_auc']:.4f})",
    )
    ax1.set_title("ROC Curve (Untouched 20% Test Fold)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (False Declines)")
    ax1.set_ylabel("True Positive Rate (Fraud Recall)")
    ax1.legend(loc="lower right", facecolor="#08162b", edgecolor="#22d3ee", labelcolor="#f8fafc", fontsize=9)

    # Precision-Recall Curve
    _style_dark_axes(ax2)
    ax2.axhline(base_rate, linestyle="--", color="#64748b", label=f"Dummy Baseline (PR-AUC = {base_rate:.4f})")
    ax2.plot(
        curves["logistic_regression"]["recall"],
        curves["logistic_regression"]["precision"],
        color="#22d3ee",
        linewidth=2.2,
        label=f"Tuned LR + SMOTE (PR-AUC = {lr_m['pr_auc']:.4f})",
    )
    ax2.plot(
        curves["random_forest"]["recall"],
        curves["random_forest"]["precision"],
        color="#facc15",
        linewidth=2.4,
        label=f"Tuned RF + SMOTE (PR-AUC = {rf_m['pr_auc']:.4f})",
    )
    ax2.set_title("Precision-Recall Curve (Imbalanced Evaluation)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall (Fraud Caught)")
    ax2.set_ylabel("Precision (Alert Accuracy)")
    ax2.legend(loc="lower left", facecolor="#08162b", edgecolor="#22d3ee", labelcolor="#f8fafc", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="#08162b")
    plt.close(fig)


def plot_confusion_matrices(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), facecolor="#08162b")
    panels = [
        (
            "Trap #1: Dummy Baseline\n(Accuracy=99.84%, Recall=0.00%)",
            results["trap1_accuracy_paradox"]["confusion_matrix"],
        ),
        (
            f"Tuned LR + SMOTE (@0.50)\n(Recall={results['tuned_gridsearch_models']['logistic_regression_tuned']['test_metrics']['recall']:.1%}, Prec={results['tuned_gridsearch_models']['logistic_regression_tuned']['test_metrics']['precision']:.1%})",
            results["tuned_gridsearch_models"]["logistic_regression_tuned"]["test_metrics"]["confusion_matrix"],
        ),
        (
            f"Tuned RF + SMOTE (OOF Thr={results['tuned_gridsearch_models']['random_forest_tuned']['oof_optimal_threshold']:.2f})\n(Recall={results['tuned_gridsearch_models']['random_forest_tuned']['test_metrics_calibrated_thr']['recall']:.1%}, Prec={results['tuned_gridsearch_models']['random_forest_tuned']['test_metrics_calibrated_thr']['precision']:.1%})",
            results["tuned_gridsearch_models"]["random_forest_tuned"]["test_metrics_calibrated_thr"]["confusion_matrix"],
        ),
    ]
    for ax, (title, cm) in zip(axes, panels):
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.set_facecolor("#0c1c36")
        ax.imshow(np.log1p(mat), cmap="YlGnBu", aspect="auto")
        ax.set_xticks([0, 1], labels=["Pred Legit", "Pred Fraud"], color="#e2e8f0", fontsize=9)
        ax.set_yticks([0, 1], labels=["True Legit", "True Fraud"], color="#e2e8f0", fontsize=9)
        ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold", pad=10)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                txt_color = "#f8fafc" if np.log1p(val) > np.log1p(mat).max() * 0.50 else "#0f172a"
                ax.text(j, i, f"{labels[i][j]}\n{val:,}", ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e3a5f")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#08162b")
    plt.close(fig)


def plot_resampling_comparison(results: dict[str, Any], out_path: Path) -> None:
    comp = results["sampling_and_scaling_comparison"]
    keys = [
        "LR_Scaled_NoResample",
        "LR_Scaled_UnderSample",
        "LR_Scaled_OverSample",
        "LR_Scaled_SMOTE",
        "RF_NoResample",
        "RF_UnderSample",
        "RF_OverSample",
        "RF_SMOTE",
    ]
    recalls = [comp[k]["recall"] for k in keys]
    precisions = [comp[k]["precision"] for k in keys]
    pr_aucs = [comp[k]["pr_auc"] for k in keys]

    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(13, 5.2), facecolor="#08162b")
    _style_dark_axes(ax)
    ax.bar(x - w, recalls, width=w, color="#22d3ee", label="Recall")
    ax.bar(x, precisions, width=w, color="#facc15", label="Precision")
    ax.bar(x + w, pr_aucs, width=w, color="#f43f5e", label="PR-AUC")

    ax.set_xticks(x, labels=[k.replace("_", "\n") for k in keys], fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Imbalance Handling Comparison on Untouched Test Fold", fontsize=12, fontweight="bold")
    ax.legend(facecolor="#08162b", edgecolor="#22d3ee", labelcolor="#f8fafc", ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#08162b")
    plt.close(fig)


def plot_feature_importance(results: dict[str, Any], out_path: Path) -> None:
    top10 = results["tuned_gridsearch_models"]["random_forest_tuned"]["top_10_features"]
    names = [item["feature"] for item in reversed(top10)]
    vals = [item["importance"] for item in reversed(top10)]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), facecolor="#08162b")
    _style_dark_axes(ax)
    bars = ax.barh(names, vals, color="#22d3ee", edgecolor="#38bdf8")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.003, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", color="#facc15", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Gini Importance")
    ax.set_title("Top 10 Predictive Features — Tuned Random Forest + SMOTE", fontsize=12, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#08162b")
    plt.close(fig)


def write_project2_report(results: dict[str, Any], out_path: Path) -> None:
    ds = results["dataset"]
    t1 = results["trap1_accuracy_paradox"]
    t2 = results["trap2_leakage_comparison"]
    comp = results["sampling_and_scaling_comparison"]
    lr = results["tuned_gridsearch_models"]["logistic_regression_tuned"]
    rf = results["tuned_gridsearch_models"]["random_forest_tuned"]

    lines = [
        "# DecodeLabs Data Science Project 2 — Supervised Fraud Detection Report",
        "",
        "## 1. Dataset & Imbalance Profile",
        f"- **Source**: `{ds['source']}` (`{ds['total_transactions']:,}` transactions)",
        f"- **Class Balance**: `{ds['legitimate_count']:,}` Legitimate (`{100 - ds['fraud_rate_pct']:.2f}%`) vs. `{ds['fraud_count']}` Fraudulent (`{ds['fraud_rate_pct']:.2f}%`)",
        f"- **Strict Stratified Split (80/20 BEFORE any scaling or SMOTE)**: Train = `{ds['train_size']:,}` (`{ds['train_fraud_count']}` fraud) | Untouched Test = `{ds['test_size']:,}` (`{ds['test_fraud_count']}` fraud)",
        "",
        "## 2. Trap #1 — The Accuracy Paradox",
        f"- A `DummyClassifier(strategy='most_frequent')` predicting every transaction as Legitimate achieves **`{t1['misleading_accuracy']*100:.2f}%` Accuracy** while catching **`{t1['confusion_matrix']['tp']}` / `{ds['test_fraud_count']}`** frauds (**Recall = `{t1['recall']:.4f}`**, **ROC-AUC = `{t1['roc_auc']:.4f}`**).",
        "",
        "## 3. Trap #2 — Pre-Split SMOTE Leakage vs. Leak-Free Pipeline",
        f"- **Leaky Pre-Split SMOTE** (oversampling before splitting): Apparent Test ROC-AUC = `{t2['leaky_pre_split_smote_test']['roc_auc']:.4f}`, Recall = `{t2['leaky_pre_split_smote_test']['recall']:.4f}`, Precision = `{t2['leaky_pre_split_smote_test']['precision']:.4f}` (artificially inflated by near-duplicate synthetic test pairs).",
        f"- **Leak-Free `imblearn` Pipeline** (SMOTE strictly inside training split): Honest Untouched Test ROC-AUC = `{t2['leak_free_post_split_test']['roc_auc']:.4f}`.",
        "",
        "## 4. Resampling & Scaling Strategy Comparison (Untouched Test Fold)",
        "| Strategy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | LR Iters |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in comp.items():
        iters = str(m.get("converged_iters", "-"))
        lines.append(
            f"| `{name}` | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {iters} |"
        )

    lines.extend([
        "",
        "## 5. `GridSearchCV` + 5-Fold `StratifiedKFold` Results",
        "",
        "### A. Linear Pipeline (`StandardScaler -> SMOTE -> LogisticRegression`)",
        f"- **Best Params**: `{lr['best_params']}` | **5-Fold CV ROC-AUC**: `{lr['best_cv_roc_auc']:.4f}`",
        f"- **Test @0.50**: Precision = `{lr['test_metrics']['precision']:.4f}`, Recall = `{lr['test_metrics']['recall']:.4f}`, F1 = `{lr['test_metrics']['f1_score']:.4f}`, **ROC-AUC = `{lr['test_metrics']['roc_auc']:.4f}`**, PR-AUC = `{lr['test_metrics']['pr_auc']:.4f}`",
        f"- **Test @OOF-Calibrated ({lr['oof_optimal_threshold']:.4f})**: Precision = `{lr['test_metrics_calibrated_thr']['precision']:.4f}`, Recall = `{lr['test_metrics_calibrated_thr']['recall']:.4f}`, F1 = `{lr['test_metrics_calibrated_thr']['f1_score']:.4f}`",
        "",
        "### B. Ensemble Pipeline (`SMOTE -> RandomForestClassifier`)",
        f"- **Best Params**: `{rf['best_params']}` | **5-Fold CV ROC-AUC**: `{rf['best_cv_roc_auc']:.4f}`",
        f"- **Test @0.50**: Precision = `{rf['test_metrics']['precision']:.4f}`, Recall = `{rf['test_metrics']['recall']:.4f}`, F1 = `{rf['test_metrics']['f1_score']:.4f}`, **ROC-AUC = `{rf['test_metrics']['roc_auc']:.4f}`**, PR-AUC = `{rf['test_metrics']['pr_auc']:.4f}`",
        f"- **Test @OOF-Calibrated ({rf['oof_optimal_threshold']:.4f})**: **Precision = `{rf['test_metrics_calibrated_thr']['precision']:.4f}`**, **Recall = `{rf['test_metrics_calibrated_thr']['recall']:.4f}`**, **F1 = `{rf['test_metrics_calibrated_thr']['f1_score']:.4f}`**, Confusion Matrix = `{rf['test_metrics_calibrated_thr']['confusion_matrix']}`",
        "",
        "## 6. Generated Visual Charts",
        "- `outputs/charts/roc_pr_curves.png`",
        "- `outputs/charts/confusion_matrices.png`",
        "- `outputs/charts/resampling_comparison.png`",
        "- `outputs/charts/feature_importance.png`",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_project2_report_and_charts(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent
    out_dir = root / "outputs"
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    results, curves = run_project2_pipeline(output_dir=out_dir)
    plot_roc_and_pr_curves(results, curves, charts_dir / "roc_pr_curves.png")
    plot_confusion_matrices(results, charts_dir / "confusion_matrices.png")
    plot_resampling_comparison(results, charts_dir / "resampling_comparison.png")
    plot_feature_importance(results, charts_dir / "feature_importance.png")
    write_project2_report(results, out_dir / "PROJECT2_FRAUD_REPORT.md")
    print(f"[PROJECT 2 - CHARTS] Generated all charts and report in {out_dir}")
    return results


if __name__ == "__main__":
    generate_project2_report_and_charts()
