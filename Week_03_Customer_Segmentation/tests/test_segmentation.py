"""Tests for Week 3 customer segmentation pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from customer_segmentation import (
    FEATURE_COLUMNS,
    detect_elbow_k,
    find_similar_customers_in_cluster,
    generate_retail_customers,
    run_segmentation_pipeline,
)


class TestCustomerSegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.summary = run_segmentation_pipeline(output_dir=Path(cls.tmp_dir.name))
        cls.seg_df = pd.read_csv(Path(cls.tmp_dir.name) / "segmented_customers.csv")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    def test_feature_count_and_no_missing_values(self) -> None:
        df = generate_retail_customers(n_customers=400, seed=7)
        self.assertGreaterEqual(len(FEATURE_COLUMNS), 20)
        self.assertEqual(len(df), 400)
        self.assertEqual(int(df.isna().sum().sum()), 0)

    def test_scale_distortion_detected(self) -> None:
        share = self.summary["phase1_scaling"]["top2_unscaled_variance_share"]
        self.assertGreater(share, 0.50)

    def test_pca_retains_95_percent_variance_with_fewer_components(self) -> None:
        pca_info = self.summary["phase2_pca"]
        self.assertGreaterEqual(pca_info["retained_variance_ratio"], 0.95)
        self.assertLess(pca_info["components_retained"], len(FEATURE_COLUMNS))

    def test_elbow_and_silhouette_pick_four_clusters(self) -> None:
        km = self.summary["phase3_kmeans"]
        self.assertEqual(km["elbow_k"], 4)
        self.assertEqual(km["silhouette_best_k"], 4)
        self.assertGreater(km["silhouette_scores"]["4"], 0.45)

    def test_kneedle_synthetic_curve(self) -> None:
        ks = [1, 2, 3, 4, 5, 6, 7]
        wcss = [1000.0, 520.0, 220.0, 95.0, 82.0, 74.0, 68.0]
        self.assertEqual(detect_elbow_k(ks, wcss), 3)

    def test_reconstructed_centroids_match_empirical_means(self) -> None:
        for prof in self.summary["phase4_personas"]:
            emp = prof["empirical_means"]
            rec = prof["reconstructed_centroid"]
            self.assertAlmostEqual(emp["AnnualIncomeK"], rec["AnnualIncomeK"], delta=3.0)
            self.assertAlmostEqual(emp["SpendingScore"], rec["SpendingScore"], delta=3.0)

    def test_cluster_scoped_neighbors_share_cluster(self) -> None:
        pca_cols = ["PC1", "PC2", "PC3"]
        res = find_similar_customers_in_cluster(self.seg_df, self.seg_df[pca_cols].to_numpy(), query_idx=0, top_n=4)
        for nbr in res["nearest_same_cluster_neighbors"]:
            self.assertEqual(nbr["cluster"], res["query_cluster"])
            self.assertNotEqual(nbr["customer_id"], res["query_customer_id"])


if __name__ == "__main__":
    unittest.main()
