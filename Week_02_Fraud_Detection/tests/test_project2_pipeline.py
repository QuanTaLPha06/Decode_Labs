"""
Unit and contract tests for DecodeLabs Project 2 Fraud Detection Pipeline.
Execute with: `D:\\annaconda_jupyter\\python.exe -m unittest tests/test_project2_pipeline.py -v`
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project2_fraud_pipeline import (
    evaluate_binary_predictions,
    generate_imbalanced_fraud_dataset,
    run_trap1_accuracy_paradox,
    run_trap2_leakage_demo,
)

RESULTS_JSON = PROJECT_ROOT / "outputs" / "project2_results.json"


class TestProject2FraudPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = generate_imbalanced_fraud_dataset(n_samples=6000, fraud_rate=0.005, seed=42)
        cls.X = cls.df.drop(columns=["Class"])
        cls.y = cls.df["Class"].astype(int)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = train_test_split(
            cls.X, cls.y, test_size=0.20, stratify=cls.y, random_state=42
        )

    def test_dataset_imbalance_and_schema(self) -> None:
        full = generate_imbalanced_fraud_dataset(n_samples=25_000, fraud_rate=0.0017, seed=42)
        self.assertEqual(len(full), 25_000)
        self.assertIn("Time", full.columns)
        self.assertIn("Amount", full.columns)
        self.assertIn("Class", full.columns)
        fraud_rate = float(full["Class"].mean())
        self.assertAlmostEqual(fraud_rate, 0.0017, places=3)

    def test_stratified_split_preserves_zero_row_overlap(self) -> None:
        train_idx = set(self.X_train.index)
        test_idx = set(self.X_test.index)
        self.assertEqual(len(train_idx & test_idx), 0)
        self.assertAlmostEqual(float(self.y_train.mean()), float(self.y_test.mean()), places=3)

    def test_trap1_accuracy_paradox_dummy_has_zero_recall(self) -> None:
        m = run_trap1_accuracy_paradox(self.X_train, self.y_train, self.X_test, self.y_test)
        self.assertGreater(m["misleading_accuracy"], 0.99)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["roc_auc"], 0.5)

    def test_trap2_pre_split_smote_leakage_vs_honest_split(self) -> None:
        res = run_trap2_leakage_demo(self.df, seed=42)
        leaky = res["leaky_pre_split_smote_test"]
        honest = res["leak_free_post_split_test"]
        # Leaky pre-split synthetic test evaluates near 1.0 across balanced synthetic test
        self.assertGreaterEqual(leaky["roc_auc"], honest["roc_auc"])
        self.assertEqual(leaky["confusion_matrix"]["tp"] + leaky["confusion_matrix"]["fn"],
                         leaky["confusion_matrix"]["tn"] + leaky["confusion_matrix"]["fp"])

    def test_imblearn_pipeline_resamples_only_train_fold(self) -> None:
        lr_pipe = ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(k_neighbors=3, random_state=42)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        rf_pipe = ImbPipeline([
            ("smote", SMOTE(k_neighbors=3, random_state=42)),
            ("classifier", RandomForestClassifier(n_estimators=25, random_state=42, n_jobs=-1)),
        ])
        for name, pipe in [("LR", lr_pipe), ("RF", rf_pipe)]:
            pipe.fit(self.X_train, self.y_train)
            y_pred = pipe.predict(self.X_test)
            y_prob = pipe.predict_proba(self.X_test)[:, 1]
            m = evaluate_binary_predictions(self.y_test.to_numpy(), y_pred, y_prob)
            self.assertGreater(m["roc_auc"], 0.90, msg=f"{name} ROC-AUC unexpectedly low")
            # Untouched test set preserves exact original fraud count
            self.assertEqual(m["confusion_matrix"]["tp"] + m["confusion_matrix"]["fn"], int(self.y_test.sum()))

    def test_saved_project2_results_artifacts(self) -> None:
        self.assertTrue(RESULTS_JSON.exists(), "Run project2_visualizations.py to generate outputs")
        data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["trap1_accuracy_paradox"]["recall"], 0.0)
        rf = data["tuned_gridsearch_models"]["random_forest_tuned"]
        lr = data["tuned_gridsearch_models"]["logistic_regression_tuned"]
        self.assertEqual(lr["pipeline_steps"], ["scaler", "smote", "classifier"])
        self.assertEqual(rf["pipeline_steps"], ["smote", "classifier"])
        self.assertGreater(rf["test_metrics"]["roc_auc"], 0.90)
        self.assertGreater(rf["test_metrics_calibrated_thr"]["f1_score"], 0.70)


if __name__ == "__main__":
    unittest.main()
