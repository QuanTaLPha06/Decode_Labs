# Week 4 - NLP & Sentiment Analysis

Text preprocessing, sparse TF-IDF vectorization, and binary sentiment classification (`Positive` vs `Negative`) on unstructured product reviews (`2,400` reviews).

## Pipeline Steps

1. **Text Cleaning & Negation-Safe Stopwords**: Strips HTML markup (`<br>`) and extra punctuation, expands contractions (`didn't -> did not`), lowercases, and filters NLTK English stopwords while retaining negation tokens (`not`, `no`, `never`).
2. **POS-Guided Lemmatization**: Converts Penn Treebank POS tags from `nltk.pos_tag` into WordNet POS tags before calling `WordNetLemmatizer` (`went` -> `go` instead of remaining `went`).
3. **TF-IDF CSR Vectorization**: Builds `TfidfVectorizer(ngram_range=(1, 2), max_features=10000, min_df=2)` matrices stored in SciPy CSR sparse format (`94.94%` sparsity, `434.4 KB` CSR vs `5,625.0 KB` dense float64, `12.9x` smaller). Single-occurrence typos are dropped by `min_df=2`.
4. **Classifiers & Smoothing**: Evaluates `MultinomialNB` (Unigram vs Bigram, Laplace `alpha=1.0`), `ComplementNB` (tested on both balanced `50/50` and skewed `95%/5%` splits), and `LinearSVC`.

## Results (20% Test Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `MultinomialNB_Unigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9875 |
| `MultinomialNB_Bigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9880 |
| `ComplementNB_Bigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9880 |
| `LinearSVC_Bigram` | 0.9833 | 0.9833 | 0.9833 | 0.9833 | 0.9861 |

Sample unseen predictions (`LinearSVC_Bigram` / `MultinomialNB_Bigram`):
- `"This product is TERRIBLE!!! <br> Do not buy."` -> `Negative` (`P(Pos) = 0.0157`)
- `"I am not happy with the battery life."` -> `Negative` (`P(Pos) = 0.1121`)
- `"Not bad at all, went above expectations!"` -> `Positive` (`P(Pos) = 0.9937`)
- `"Not good, stopped working after three days."` -> `Negative` (`P(Pos) = 0.4592`)

## Visual Outputs

![Classifier Comparison](outputs/plots/model_comparison.png)
![Confusion Matrices](outputs/plots/confusion_matrices.png)
![Informative TF-IDF Tokens](outputs/plots/top_tfidf_tokens.png)
![CSR Sparse Memory Savings](outputs/plots/sparse_memory_savings.png)

## Files

- [sentiment_pipeline.py](sentiment_pipeline.py) - Text cleaning, POS lemmatization, CSR TF-IDF, NB/SVM training, and diagnostics.
- [sentiment_plots.py](sentiment_plots.py) - Generates the 4 PNG charts and `outputs/SENTIMENT_SUMMARY.md`.
- [Data_Science_Project_4.ipynb](Data_Science_Project_4.ipynb) - Step-by-step notebook with pipeline outputs.
- [tests/test_sentiment.py](tests/test_sentiment.py) - Unit tests (`6` tests).

## Usage

```bash
cd Week_04_NLP_Sentiment_Analysis
python sentiment_pipeline.py
python sentiment_plots.py
python -m unittest discover -s tests -v
```
