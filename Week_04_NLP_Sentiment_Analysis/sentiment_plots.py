"""
Charts and markdown summary generator for Week 4 NLP sentiment analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sentiment_pipeline import run_sentiment_pipeline


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#fbfaf6")
    ax.tick_params(colors="#1e293b", labelsize=9)
    ax.xaxis.label.set_color("#0f172a")
    ax.yaxis.label.set_color("#0f172a")
    ax.title.set_color("#0f172a")
    for spine in ax.spines.values():
        spine.set_edgecolor("#cbd5e1")
    ax.grid(color="#e2e8f0", linestyle="--", linewidth=0.7)


def plot_model_comparison(results: dict[str, Any], out_path: Path) -> None:
    models = results["models"]
    names = list(models.keys())
    accs = [models[n]["accuracy"] for n in names]
    f1s = [models[n]["f1_score"] for n in names]
    aucs = [models[n]["roc_auc"] for n in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor="#f5f2ea")
    _style_axes(ax)
    ax.bar(x - w, accs, width=w, color="#2b5c8f", label="Accuracy")
    ax.bar(x, f1s, width=w, color="#c94c38", label="F1-Score")
    ax.bar(x + w, aucs, width=w, color="#d99b26", label="ROC-AUC")

    ax.set_xticks(x, labels=[n.replace("_", "\n") for n in names], fontsize=9)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Test-Set Performance Across TF-IDF Classifiers", fontweight="bold")
    ax.legend(loc="lower right", ncol=3, facecolor="#fbfaf6", edgecolor="#cbd5e1")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def plot_confusion_matrices(results: dict[str, Any], out_path: Path) -> None:
    models = results["models"]
    chosen = ["MultinomialNB_Bigram", "ComplementNB_Bigram", "LinearSVC_Bigram"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor="#f5f2ea")

    for ax, name in zip(axes, chosen):
        cm = models[name]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1], labels=["Pred Neg", "Pred Pos"], color="#0f172a", fontsize=9)
        ax.set_yticks([0, 1], labels=["True Neg", "True Pos"], color="#0f172a", fontsize=9)
        ax.set_title(f"{name}\n(F1={models[name]['f1_score']:.4f})", color="#0f172a", fontsize=10, fontweight="bold")
        labels = [["TN", "FP"], ["FN", "TP"]]
        max_v = max(float(mat.max()), 1.0)
        for i in range(2):
            for j in range(2):
                val = int(mat[i, j])
                txt_color = "#ffffff" if val > max_v * 0.55 else "#0f172a"
                ax.text(j, i, f"{labels[i][j]}\n{val}", ha="center", va="center", color=txt_color, fontsize=10.5, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def plot_top_tfidf_tokens(results: dict[str, Any], out_path: Path) -> None:
    pos = results["top_informative_tokens"]["positive"][:10]
    neg = results["top_informative_tokens"]["negative"][:10]

    combined = list(reversed(neg)) + list(reversed(pos))
    terms = [item["term"] for item in combined]
    weights = [item["weight"] for item in combined]
    colors = ["#c94c38" if w < 0 else "#2b5c8f" for w in weights]

    fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor="#f5f2ea")
    _style_axes(ax)
    ax.barh(terms, weights, color=colors)
    ax.axvline(0.0, color="#0f172a", linewidth=1.0)
    ax.set_xlabel("LinearSVC Coefficient Weight (Negative vs Positive Polarity)")
    ax.set_title("Most Informative Unigram & Bigram TF-IDF Features", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def plot_sparse_memory_savings(results: dict[str, Any], out_path: Path) -> None:
    vec = results["vectorization"]
    csr_kb = vec["csr_bytes"] / 1024.0
    dense_kb = vec["dense_float64_bytes"] / 1024.0

    fig, ax = plt.subplots(figsize=(8.8, 3.8), facecolor="#f5f2ea")
    _style_axes(ax)
    labels = ["Dense float64 Array", "SciPy CSR Sparse Matrix"]
    vals = [dense_kb, csr_kb]
    colors = ["#c94c38", "#2b5c8f"]

    bars = ax.barh(labels, vals, color=colors, height=0.45)
    for bar, v in zip(bars, vals):
        ax.text(v + dense_kb * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:,.1f} KB", va="center", fontsize=9.5, color="#0f172a", fontweight="bold")

    ax.set_xlim(0, dense_kb * 1.18)
    ax.set_xlabel("RAM Footprint (KB)")
    ax.set_title(
        f"TF-IDF Memory Footprint: {vec['sparsity_pct']:.2f}% Sparsity ({vec['memory_reduction_factor']}x Reduction)",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="#f5f2ea")
    plt.close(fig)


def write_markdown_summary(results: dict[str, Any], out_path: Path) -> None:
    ds = results["dataset"]
    sg = results["preprocessing_safeguards"]
    vec = results["vectorization"]
    lap = results["laplace_smoothing_check"]
    imb = results["imbalanced_bayes_comparison"]

    lines = [
        "# Week 4 - NLP & Sentiment Analysis Summary",
        "",
        "## 1. Corpus & Preprocessing Checks",
        f"- Source: `{ds['source']}` ({ds['total_reviews']:,} reviews: {ds['positive_count']:,} positive, {ds['negative_count']:,} negative).",
        f"- Stopword negation guard on `\"{sg['stopword_trap_input']}\"`: default stopwords -> `{sg['tokens_without_negation_guard']}`, negation-safe stopwords -> `{sg['tokens_with_negation_guard']}`.",
        f"- POS-guided WordNet lemmatization: `\"went\"` without POS -> `\"{sg['lemma_went_default_noun']}\"`, with Verb POS (`'v'`) -> `\"{sg['lemma_went_with_verb_pos']}\"`.",
        "",
        "## 2. TF-IDF Vectorization & CSR Sparse Footprint",
        f"- Unigram vocab (`min_df=2, max_features=10000`): `{vec['unigram_vocab_size']}` terms.",
        f"- Unigram + Bigram vocab: `{vec['bigram_vocab_size']}` terms; training shape `{vec['train_matrix_shape']}`.",
        f"- Sparsity: `{vec['sparsity_pct']:.2f}%` ({vec['non_zero_entries']:,} non-zero entries).",
        f"- Memory: `{vec['csr_bytes']/1024:.1f} KB` (CSR) vs `{vec['dense_float64_bytes']/1024:.1f} KB` (dense float64) -> `{vec['memory_reduction_factor']}x` smaller.",
        f"- Laplace smoothing (`alpha=1.0`) OOV positive posterior check: `{lap['laplace_alpha_1_prob_pos']}` vs near-zero `alpha=1e-12`: `{lap['near_zero_alpha_prob_pos']}`.",
        "",
        "## 3. Classifier Comparison (20% Test Split)",
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in results["models"].items():
        lines.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | {m.get('roc_auc', 0.0):.4f} |"
        )

    lines.extend([
        "",
        f"## 4. Skewed Sentiment Check ({imb['imbalanced_positive_pct']:.1f}% Positive Split)",
        f"- Minority negative recall: `MultinomialNB` = `{imb['multinomial_nb_neg_recall']:.4f}`, `ComplementNB` = `{imb['complement_nb_neg_recall']:.4f}`.",
        "",
        "## 5. Sample Inference on Unseen Reviews",
        "| Raw Review | Cleaned Tokens | LinearSVC | MNB P(Pos) |",
        "|---|---|---|---:|",
    ])
    for item in results["sample_inference"]:
        lines.append(
            f"| {item['raw_review']} | `{item['cleaned_tokens']}` | {item['svm_prediction']} | {item['nb_prob_positive']:.4f} |"
        )

    lines.extend([
        "",
        "## 6. Plots",
        "- `outputs/plots/model_comparison.png`",
        "- `outputs/plots/confusion_matrices.png`",
        "- `outputs/plots/top_tfidf_tokens.png`",
        "- `outputs/plots/sparse_memory_savings.png`",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_sentiment_plots(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent
    out_dir = root / "outputs"
    json_path = out_dir / "sentiment_results.json"

    if json_path.exists():
        results = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        results = run_sentiment_pipeline(output_dir=out_dir)

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_model_comparison(results, plots_dir / "model_comparison.png")
    plot_confusion_matrices(results, plots_dir / "confusion_matrices.png")
    plot_top_tfidf_tokens(results, plots_dir / "top_tfidf_tokens.png")
    plot_sparse_memory_savings(results, plots_dir / "sparse_memory_savings.png")
    write_markdown_summary(results, out_dir / "SENTIMENT_SUMMARY.md")
    print(f"[PLOTS] Wrote sentiment charts and summary under {out_dir}")
    return results


if __name__ == "__main__":
    build_sentiment_plots()
