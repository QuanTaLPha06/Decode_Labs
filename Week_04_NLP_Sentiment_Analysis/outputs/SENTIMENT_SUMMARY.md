# Week 4 - NLP & Sentiment Analysis Summary

## 1. Corpus & Preprocessing Checks
- Source: `generated:reviews_data.csv` (2,400 reviews: 1,200 positive, 1,200 negative).
- Stopword negation guard on `"I am not happy."`: default stopwords -> `['happy']`, negation-safe stopwords -> `['not', 'happy']`.
- POS-guided WordNet lemmatization: `"went"` without POS -> `"went"`, with Verb POS (`'v'`) -> `"go"`.

## 2. TF-IDF Vectorization & CSR Sparse Footprint
- Unigram vocab (`min_df=2, max_features=10000`): `104` terms.
- Unigram + Bigram vocab: `375` terms; training shape `[1920, 375]`.
- Sparsity: `94.94%` (36,426 non-zero entries).
- Memory: `434.4 KB` (CSR) vs `5625.0 KB` (dense float64) -> `12.9x` smaller.
- Laplace smoothing (`alpha=1.0`) OOV positive posterior check: `0.0846` vs near-zero `alpha=1e-12`: `0.0575`.

## 3. Classifier Comparison (20% Test Split)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `MultinomialNB_Unigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9875 |
| `MultinomialNB_Bigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9880 |
| `ComplementNB_Bigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9880 |
| `LinearSVC_Bigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9861 |

## 4. Skewed Sentiment Check (95.0% Positive Split)
- Minority negative recall: `MultinomialNB` = `1.0000`, `ComplementNB` = `1.0000`.

## 5. Sample Inference on Unseen Reviews
| Raw Review | Cleaned Tokens | LinearSVC | MNB P(Pos) |
|---|---|---|---:|
| This product is TERRIBLE!!! <br> Do not buy. | `product terrible not buy` | Negative | 0.0157 |
| I am not happy with the battery life. | `not happy battery life` | Negative | 0.1121 |
| Not bad at all, went above expectations! | `not bad go expectation` | Positive | 0.9937 |
| Not good, stopped working after three days. | `not good stop work three day` | Negative | 0.4592 |

## 6. Plots
- `outputs/plots/model_comparison.png`
- `outputs/plots/confusion_matrices.png`
- `outputs/plots/top_tfidf_tokens.png`
- `outputs/plots/sparse_memory_savings.png`