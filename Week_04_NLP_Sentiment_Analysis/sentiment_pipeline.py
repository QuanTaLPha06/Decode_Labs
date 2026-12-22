"""
NLP sentiment analysis pipeline for unstructured product reviews.

Stages:
1. Clean raw text (strip HTML/punctuation noise, lowercase, tokenize).
2. Filter stopwords while keeping negations ("not", "never", "no", contractions).
3. Apply Treebank-to-WordNet POS tagging before WordNetLemmatizer.
4. Vectorize into CSR sparse TF-IDF matrices (unigrams + bigrams, bounded vocabulary).
5. Train MultinomialNB, ComplementNB, and LinearSVC with Laplace smoothing and
   compare behavior on balanced vs imbalanced splits.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

NEGATION_WORDS = {
    "no",
    "nor",
    "not",
    "never",
    "neither",
    "nobody",
    "nothing",
    "nowhere",
    "hardly",
    "barely",
    "scarcely",
    "don't",
    "didn't",
    "doesn't",
    "isn't",
    "wasn't",
    "weren't",
    "aren't",
    "won't",
    "wouldn't",
    "couldn't",
    "shouldn't",
    "can't",
    "cannot",
    "dont",
    "didnt",
    "doesnt",
    "isnt",
    "wasnt",
    "wont",
    "cant",
    "havent",
    "hasnt",
    "hadnt",
}

CONTRACTION_MAP = {
    "n't": " not",
    "won't": "will not",
    "can't": "can not",
    "cannot": "can not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "isn't": "is not",
    "wasn't": "was not",
    "weren't": "were not",
    "aren't": "are not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
}


def ensure_nltk_resources() -> None:
    """Verify required NLTK corpora/taggers are available, downloading if missing."""
    required = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for path, name in required:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def build_stopword_set(keep_negations: bool = True) -> set[str]:
    """Load English stopwords; optionally preserve negation tokens."""
    ensure_nltk_resources()
    base = set(stopwords.words("english"))
    return base - NEGATION_WORDS if keep_negations else base


def treebank_to_wordnet_pos(tag: str) -> str:
    """Map Penn Treebank POS tags to WordNet constants (required for verb/adj reduction)."""
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def preprocess_text(
    text: str,
    stop_words: set[str] | None = None,
    lemmatizer: WordNetLemmatizer | None = None,
) -> list[str]:
    """
    Normalize raw review text and return POS-lemmatized tokens:
    HTML strip -> contraction expansion -> lowercase alpha tokenization ->
    negation-safe stopword filtering -> Treebank POS-guided lemmatization.
    """
    if stop_words is None:
        stop_words = build_stopword_set(keep_negations=True)
    if lemmatizer is None:
        ensure_nltk_resources()
        lemmatizer = WordNetLemmatizer()

    cleaned = re.sub(r"<[^>]+>", " ", str(text))
    cleaned = cleaned.lower()
    for contr, expanded in CONTRACTION_MAP.items():
        cleaned = cleaned.replace(contr, expanded)

    raw_tokens = re.findall(r"[a-z]+", cleaned)
    if not raw_tokens:
        return []

    tagged = nltk.pos_tag(raw_tokens)
    tokens: list[str] = []
    for word, tb_tag in tagged:
        if word in stop_words or len(word) < 2:
            continue
        wn_pos = treebank_to_wordnet_pos(tb_tag)
        lemma = lemmatizer.lemmatize(word, pos=wn_pos)
        if lemma not in stop_words and len(lemma) >= 2:
            tokens.append(lemma)
    return tokens


def preprocess_corpus(texts: list[str] | pd.Series) -> list[str]:
    """Preprocess a full series of reviews into space-joined lemmatized strings."""
    stop_words = build_stopword_set(keep_negations=True)
    lemmatizer = WordNetLemmatizer()
    return [" ".join(preprocess_text(t, stop_words=stop_words, lemmatizer=lemmatizer)) for t in texts]


def generate_product_reviews(n_reviews: int = 2400, seed: int = 42) -> pd.DataFrame:
    """
    Create a product review corpus with HTML tags, punctuation noise, mixed casing,
    irregular verbs, negation phrases ("not good", "not bad"), and rare singletons.
    """
    rng = np.random.default_rng(seed)
    products = ["wireless headphones", "mechanical keyboard", "usb hub", "smart watch", "coffee maker", "desk lamp"]

    pos_templates = [
        "Absolutely love this {p} - battery lasted three days and setup was effortless. Would recommend!",
        "Really pleased with this {p}. Feels sturdy and works smoothly right out of the box.",
        "Not bad at all! This {p} went above expectations and has no issues after two months.",
        "Good build quality on the {p}, not cheap looking and buttons feel crisp.",
        "Did not expect much at this price, ended up buying a second {p}. Very happy!",
        "No complaints about this {p}. Fast delivery, clean finish, and consistent performance.",
        "Never had any trouble with this {p}, works better than older models I tried.",
        "Five stars!! <br> Sound is balanced, not noisy, and definitely a good buy for a {p}.",
    ]

    neg_templates = [
        "This {p} is TERRIBLE!!! <br> Do NOT buy, complete waste of money.",
        "Not good at all. Expected good build on the {p}, but it is not worth the price.",
        "I am not happy with this {p}. Stopped charging after four days.",
        "Not satisfied with the {p}, quality feels flimsy and I would not recommend it.",
        "Looks good in photos, however this {p} did not work and broke within a week.",
        "Regret buying this {p}. Battery is not strong and customer support ignored emails.",
        "Very disappointing {p}!! Went dead right after delivery, not good performance.",
        "Came scratched and missing the power cable. <br> Not reliable, returning this {p}.",
    ]

    n_pos = n_reviews // 2
    n_neg = n_reviews - n_pos
    rows: list[dict[str, Any]] = []
    typo_counter = 0

    for label, count, templates in [(1, n_pos, pos_templates), (0, n_neg, neg_templates)]:
        for _ in range(count):
            prod = str(rng.choice(products))
            text = str(rng.choice(templates)).format(p=prod)
            # Single-occurrence typos verify that min_df=2 drops hapax noise
            if rng.random() < 0.05:
                typo_counter += 1
                text = f"{text} typo{typo_counter:04d}z"
            noisy_label = label if rng.random() >= 0.015 else 1 - label
            rating = int(rng.choice([4, 5])) if noisy_label == 1 else int(rng.choice([1, 2]))
            rows.append({
                "Product": prod.title(),
                "Rating": rating,
                "ReviewText": text,
                "Sentiment": noisy_label,
            })

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "ReviewID", [f"REV{10000 + i}" for i in range(len(df))])
    return df


def load_reviews_dataset(input_path: Path | None, default_out: Path) -> tuple[pd.DataFrame, str]:
    """Load external review CSV (expecting text + Sentiment columns) or generate benchmark reviews."""
    if input_path is not None and input_path.exists():
        df = pd.read_csv(input_path)
        text_col = next((c for c in ("ReviewText", "review", "text", "Text") if c in df.columns), None)
        label_col = next((c for c in ("Sentiment", "sentiment", "label", "Label") if c in df.columns), None)
        if text_col is None or label_col is None:
            raise ValueError(f"Expected text and sentiment columns in {input_path}")
        df = df.rename(columns={text_col: "ReviewText", label_col: "Sentiment"})
        return df, f"external:{input_path.name}"

    default_out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_product_reviews(n_reviews=2400, seed=42)
    df.to_csv(default_out, index=False)
    return df, f"generated:{default_out.name}"


def evaluate_classifier(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, Confusion Matrix, and ROC-AUC."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if scores is not None:
        res["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 4)
    return res


def check_preprocessing_safeguards() -> dict[str, Any]:
    """Demonstrate Stop-Word negation preservation and POS-guided lemmatization checks."""
    lemmatizer = WordNetLemmatizer()
    ensure_nltk_resources()

    default_sw = build_stopword_set(keep_negations=False)
    safe_sw = build_stopword_set(keep_negations=True)

    sample_neg = "I am not happy."
    toks_default = preprocess_text(sample_neg, stop_words=default_sw, lemmatizer=lemmatizer)
    toks_safe = preprocess_text(sample_neg, stop_words=safe_sw, lemmatizer=lemmatizer)

    lemma_no_pos = lemmatizer.lemmatize("went")
    lemma_with_pos = lemmatizer.lemmatize("went", pos=wordnet.VERB)

    return {
        "stopword_trap_input": sample_neg,
        "tokens_without_negation_guard": toks_default,
        "tokens_with_negation_guard": toks_safe,
        "lemma_went_default_noun": lemma_no_pos,
        "lemma_went_with_verb_pos": lemma_with_pos,
    }


def check_laplace_smoothing_oov(
    X_train_texts: list[str],
    y_train: np.ndarray,
    vocab: dict[str, int],
) -> dict[str, Any]:
    """Compare unsmoothed alpha=1e-12 vs Laplace alpha=1.0 when an unseen word appears."""
    vec = TfidfVectorizer(ngram_range=(1, 2), vocabulary=vocab)
    X_tr = vec.fit_transform(X_train_texts)
    X_oov = vec.transform(["not happy xyzunseenword"])

    nb_unsmoothed = MultinomialNB(alpha=1e-12).fit(X_tr, y_train)
    nb_laplace = MultinomialNB(alpha=1.0).fit(X_tr, y_train)

    return {
        "laplace_alpha_1_prob_pos": round(float(nb_laplace.predict_proba(X_oov)[0, 1]), 4),
        "near_zero_alpha_prob_pos": round(float(nb_unsmoothed.predict_proba(X_oov)[0, 1]), 4),
    }


def check_imbalanced_bayes(df_clean: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """
    Compare MultinomialNB vs ComplementNB on a 95% Positive / 5% Negative split.
    """
    pos_df = df_clean[df_clean["Sentiment"] == 1]
    neg_df = df_clean[df_clean["Sentiment"] == 0].sample(n=max(25, len(pos_df) // 19), random_state=seed)
    imb_df = pd.concat([pos_df, neg_df], ignore_index=True)

    X_tr, X_te, y_tr, y_te = train_test_split(
        imb_df["CleanedText"], imb_df["Sentiment"], test_size=0.20, stratify=imb_df["Sentiment"], random_state=seed
    )
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000, min_df=2)
    X_tr_m = vec.fit_transform(X_tr)
    X_te_m = vec.transform(X_te)

    mnb = MultinomialNB(alpha=1.0).fit(X_tr_m, y_tr)
    cnb = ComplementNB(alpha=1.0).fit(X_tr_m, y_tr)

    # Evaluate minority class (0 = Negative) recall explicitly as well as overall metrics
    mnb_pred = mnb.predict(X_te_m)
    cnb_pred = cnb.predict(X_te_m)
    return {
        "imbalanced_positive_pct": round(float(imb_df["Sentiment"].mean() * 100.0), 2),
        "multinomial_nb_neg_recall": round(float(recall_score(y_te, mnb_pred, pos_label=0)), 4),
        "complement_nb_neg_recall": round(float(recall_score(y_te, cnb_pred, pos_label=0)), 4),
        "multinomial_nb_metrics": evaluate_classifier(y_te.to_numpy(), mnb_pred, mnb.predict_proba(X_te_m)[:, 1]),
        "complement_nb_metrics": evaluate_classifier(y_te.to_numpy(), cnb_pred, cnb.predict_proba(X_te_m)[:, 1]),
    }


def run_sentiment_pipeline(
    input_path: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run preprocessing, sparse TF-IDF vectorization, model comparison, and evaluation."""
    root = Path(__file__).resolve().parent
    out_dir = output_dir or (root / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = out_dir / "reviews_data.csv"
    df, source_desc = load_reviews_dataset(input_path, raw_csv)

    safeguards = check_preprocessing_safeguards()
    df["CleanedText"] = preprocess_corpus(df["ReviewText"])
    df.to_csv(out_dir / "cleaned_reviews.csv", index=False)

    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        df["CleanedText"], df["Sentiment"].astype(int), test_size=0.20, stratify=df["Sentiment"], random_state=seed
    )

    # 1. Unigram-only baseline vs Unigram+Bigram TF-IDF (bounded vocabulary)
    vec_uni = TfidfVectorizer(ngram_range=(1, 1), max_features=10_000, min_df=2)
    X_tr_uni = vec_uni.fit_transform(X_tr_txt)
    X_te_uni = vec_uni.transform(X_te_txt)

    vec_bi = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000, min_df=2)
    X_tr_bi = vec_bi.fit_transform(X_tr_txt)
    X_te_bi = vec_bi.transform(X_te_txt)

    # Sparse CSR vs Dense RAM footprint comparison
    n_rows, n_feats = X_tr_bi.shape
    nnz = int(X_tr_bi.nnz)
    csr_bytes = int(X_tr_bi.data.nbytes + X_tr_bi.indices.nbytes + X_tr_bi.indptr.nbytes)
    dense_bytes = int(n_rows * n_feats * 8)
    sparsity_pct = (1.0 - nnz / max(n_rows * n_feats, 1)) * 100.0

    # Train classifiers strictly on training TF-IDF CSR matrix
    mnb_uni = MultinomialNB(alpha=1.0).fit(X_tr_uni, y_tr)
    mnb_bi = MultinomialNB(alpha=1.0).fit(X_tr_bi, y_tr)
    cnb_bi = ComplementNB(alpha=1.0).fit(X_tr_bi, y_tr)
    svm_bi = LinearSVC(C=1.0, random_state=seed).fit(X_tr_bi, y_tr)

    models_eval = {
        "MultinomialNB_Unigram": evaluate_classifier(y_te.to_numpy(), mnb_uni.predict(X_te_uni), mnb_uni.predict_proba(X_te_uni)[:, 1]),
        "MultinomialNB_Bigram": evaluate_classifier(y_te.to_numpy(), mnb_bi.predict(X_te_bi), mnb_bi.predict_proba(X_te_bi)[:, 1]),
        "ComplementNB_Bigram": evaluate_classifier(y_te.to_numpy(), cnb_bi.predict(X_te_bi), cnb_bi.predict_proba(X_te_bi)[:, 1]),
        "LinearSVC_Bigram": evaluate_classifier(y_te.to_numpy(), svm_bi.predict(X_te_bi), svm_bi.decision_function(X_te_bi)),
    }

    # Top informative tokens from LinearSVC weights
    terms = np.array(vec_bi.get_feature_names_out())
    weights = svm_bi.coef_[0]
    top_pos_idx = np.argsort(weights)[::-1][:12]
    top_neg_idx = np.argsort(weights)[:12]
    top_tokens = {
        "positive": [{"term": str(terms[i]), "weight": round(float(weights[i]), 4)} for i in top_pos_idx],
        "negative": [{"term": str(terms[i]), "weight": round(float(weights[i]), 4)} for i in top_neg_idx],
    }

    # Sample predictions on tricky unseen strings
    sample_inputs = [
        "This product is TERRIBLE!!! <br> Do not buy.",
        "I am not happy with the battery life.",
        "Not bad at all, went above expectations!",
        "Not good, stopped working after three days.",
    ]
    sample_cleaned = preprocess_corpus(sample_inputs)
    X_sample = vec_bi.transform(sample_cleaned)
    sample_preds = svm_bi.predict(X_sample)
    sample_probs_nb = mnb_bi.predict_proba(X_sample)[:, 1]
    inference_examples = [
        {
            "raw_review": raw,
            "cleaned_tokens": cln,
            "svm_prediction": "Positive" if int(pred) == 1 else "Negative",
            "nb_prob_positive": round(float(prob), 4),
        }
        for raw, cln, pred, prob in zip(sample_inputs, sample_cleaned, sample_preds, sample_probs_nb)
    ]

    laplace_check = check_laplace_smoothing_oov(X_tr_txt.tolist(), y_tr.to_numpy(), vec_bi.vocabulary_)
    imb_bayes = check_imbalanced_bayes(df, seed=seed)

    results = {
        "dataset": {
            "source": source_desc,
            "total_reviews": int(len(df)),
            "positive_count": int((df["Sentiment"] == 1).sum()),
            "negative_count": int((df["Sentiment"] == 0).sum()),
            "train_count": int(len(X_tr_txt)),
            "test_count": int(len(X_te_txt)),
        },
        "preprocessing_safeguards": safeguards,
        "vectorization": {
            "is_csr_sparse": bool(sparse.isspmatrix_csr(X_tr_bi)),
            "unigram_vocab_size": int(X_tr_uni.shape[1]),
            "bigram_vocab_size": int(X_tr_bi.shape[1]),
            "train_matrix_shape": [int(n_rows), int(n_feats)],
            "non_zero_entries": nnz,
            "sparsity_pct": round(float(sparsity_pct), 2),
            "csr_bytes": csr_bytes,
            "dense_float64_bytes": dense_bytes,
            "memory_reduction_factor": round(float(dense_bytes / max(csr_bytes, 1)), 1),
        },
        "laplace_smoothing_check": laplace_check,
        "imbalanced_bayes_comparison": imb_bayes,
        "models": models_eval,
        "top_informative_tokens": top_tokens,
        "sample_inference": inference_examples,
    }

    json_path = out_dir / "sentiment_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"[DATA] Loaded {len(df)} reviews ({source_desc})")
    print(f"[PREPROCESS] Stopword guard on '{safeguards['stopword_trap_input']}': {safeguards['tokens_with_negation_guard']} | went -> {safeguards['lemma_went_with_verb_pos']}")
    print(f"[TFIDF-CSR] Shape={X_tr_bi.shape}, Sparsity={sparsity_pct:.2f}%, Memory={csr_bytes/1024:.1f} KB vs Dense={dense_bytes/1024:.1f} KB ({results['vectorization']['memory_reduction_factor']}x smaller)")
    for name, m in models_eval.items():
        print(f"  {name}: Acc={m['accuracy']}, F1={m['f1_score']}, ROC-AUC={m.get('roc_auc')}")
    print(f"[OUTPUT] Saved {json_path}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NLP Sentiment Analysis Pipeline (TF-IDF + NB / SVM)")
    parser.add_argument("--input", type=Path, default=None, help="Optional path to external review CSV")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory for generated data and metrics JSON",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_sentiment_pipeline(input_path=args.input, output_dir=args.output_dir)
