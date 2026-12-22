"""Tests for Week 4 NLP sentiment analysis pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sentiment_pipeline import (
    build_stopword_set,
    check_preprocessing_safeguards,
    preprocess_text,
    run_sentiment_pipeline,
)


class TestSentimentPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.results = run_sentiment_pipeline(output_dir=Path(cls.tmp_dir.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    def test_negation_preserved_in_stopwords(self) -> None:
        sw = build_stopword_set(keep_negations=True)
        for neg in ("not", "no", "never"):
            self.assertNotIn(neg, sw)
        toks = preprocess_text("This is <br> NOT good at all!!", stop_words=sw)
        self.assertEqual(toks, ["not", "good"])

    def test_pos_guided_lemmatization_reduces_went_to_go(self) -> None:
        sg = check_preprocessing_safeguards()
        self.assertEqual(sg["lemma_went_default_noun"], "went")
        self.assertEqual(sg["lemma_went_with_verb_pos"], "go")
        toks = preprocess_text("The battery went dead immediately.")
        self.assertIn("go", toks)

    def test_tfidf_uses_csr_sparse_and_saves_memory(self) -> None:
        vec = self.results["vectorization"]
        self.assertTrue(vec["is_csr_sparse"])
        self.assertGreater(vec["bigram_vocab_size"], vec["unigram_vocab_size"])
        self.assertLess(vec["csr_bytes"], vec["dense_float64_bytes"])
        self.assertGreater(vec["sparsity_pct"], 80.0)

    def test_laplace_smoothing_avoids_zero_collapse(self) -> None:
        lap = self.results["laplace_smoothing_check"]
        self.assertGreater(lap["laplace_alpha_1_prob_pos"], 0.0)

    def test_models_achieve_high_f1_and_roc_auc(self) -> None:
        for name, metrics in self.results["models"].items():
            self.assertGreaterEqual(metrics["f1_score"], 0.90, msg=f"{name} F1 too low")
            self.assertGreaterEqual(metrics["roc_auc"], 0.95, msg=f"{name} ROC-AUC too low")

    def test_sample_negation_inference(self) -> None:
        preds = {s["raw_review"]: s["svm_prediction"] for s in self.results["sample_inference"]}
        self.assertEqual(preds["This product is TERRIBLE!!! <br> Do not buy."], "Negative")
        self.assertEqual(preds["I am not happy with the battery life."], "Negative")
        self.assertEqual(preds["Not bad at all, went above expectations!"], "Positive")
        self.assertEqual(preds["Not good, stopped working after three days."], "Negative")


if __name__ == "__main__":
    unittest.main()
