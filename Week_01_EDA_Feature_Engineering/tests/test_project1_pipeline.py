"""
Unit and integration tests for DecodeLabs Project 1 IPO Pipeline and Experiments.
Compatible with both `unittest` (`python -m unittest discover -s tests -v`) and `pytest`.
"""

from __future__ import annotations

from contextlib import closing
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project1_eda_experiments import experiment_imputation_comparison
from project1_ipo_pipeline import (
    DataContractError,
    get_historical_features_pit,
    phase1_input_fidelity,
    phase2_process_engine,
    phase3_enforce_contract,
    run_pipeline,
    validate_dataframe_contract,
)

RAW_DATASET = PROJECT_ROOT / "Dataset for Data Analytics.xlsx"


class TestProject1IPOPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = pd.read_excel(RAW_DATASET)
        cls.clean_df, cls.p1_audit = phase1_input_fidelity(cls.raw_df)
        cls.processed_df, cls.p2_report = phase2_process_engine(cls.clean_df, corr_threshold=0.80)

    def test_phase1_missingness_matrix_and_signal_preservation(self) -> None:
        self.assertEqual(len(self.clean_df), 1200)
        self.assertEqual(int(self.clean_df.isna().sum().sum()), 0)
        self.assertIn("CouponCode", self.p1_audit["missing_actions"])
        self.assertIn("KNN imputation", self.p1_audit["missing_actions"]["CouponCode"])
        self.assertEqual(int(self.clean_df["CouponWasMissing"].sum()), 309)

    def test_phase1_missing_matrix_low_and_mid_branches(self) -> None:
        toy = self.raw_df.head(100).copy()
        # < 5% missing in Product (2%) -> drops 2 rows
        toy.loc[[0, 1], "Product"] = np.nan
        # 5-20% missing in UnitPrice (10%) -> group-wise median by Product
        toy.loc[10:19, "UnitPrice"] = np.nan
        cleaned, audit = phase1_input_fidelity(toy)
        self.assertEqual(len(cleaned), 98)
        self.assertEqual(int(cleaned.isna().sum().sum()), 0)
        self.assertIn("Dropped rows", audit["missing_actions"]["Product"])
        self.assertIn("Group-wise median", audit["missing_actions"]["UnitPrice"])

    def test_phase1_iqr_winsorization_preserves_rows(self) -> None:
        tp_cap = self.p1_audit["outlier_caps"]["TotalPrice"]
        self.assertEqual(tp_cap["iqr_outliers_capped"], 8)
        self.assertEqual(tp_cap["zscore_gt3_count"], 0)
        self.assertLessEqual(float(self.clean_df["TotalPrice"].max()), tp_cap["upper"] + 1e-6)

    def test_phase2_features_collinearity_and_full_rank(self) -> None:
        self.assertGreaterEqual(len(self.p2_report["engineered_features"]), 3)
        dropped_names = {d["dropped"] for d in self.p2_report["dropped_collinear"]}
        self.assertIn("CouponApplied", dropped_names)
        self.assertTrue(self.p2_report["matrix_rank_check"]["is_full_rank"])

        # Verify no remaining predictor pair exceeds threshold 0.80
        exclude = {
            "OrderID", "CustomerID", "TrackingNumber",
            "ShippingAddress", "Date", "OrderStatus", "IsCompletedOrder",
        }
        preds = [
            c for c in self.processed_df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(self.processed_df[c])
        ]
        corr = self.processed_df[preds].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        max_pair_corr = float(upper.max().max())
        self.assertLessEqual(max_pair_corr, 0.80 + 1e-9)

    def test_phase2_point_in_time_customer_history_zero_leakage(self) -> None:
        first_orders = self.processed_df.groupby("CustomerID", sort=False).first()
        self.assertTrue((first_orders["PriorCustomerOrders"] == 0).all())
        self.assertTrue(np.allclose(first_orders["PriorCustomerSpend"], 0.0))

        repeat_cids = self.processed_df["CustomerID"].value_counts()
        multi_cid = repeat_cids[repeat_cids >= 2].index[0]
        sub = self.processed_df[self.processed_df["CustomerID"] == multi_cid].sort_values("Date")
        self.assertEqual(int(sub.iloc[0]["PriorCustomerOrders"]), 0)
        self.assertEqual(int(sub.iloc[1]["PriorCustomerOrders"]), 1)

    def test_phase3_lazy_contract_collects_all_failure_cases(self) -> None:
        tp_upper = self.p1_audit["outlier_caps"]["TotalPrice"]["upper"]
        validated = phase3_enforce_contract(self.processed_df, total_price_upper=tp_upper)
        self.assertEqual(validated.shape, self.processed_df.shape)

        corrupt = self.processed_df.copy()
        corrupt.loc[0, "Quantity"] = 0
        corrupt.loc[1, "UnitPrice"] = -5.0
        corrupt.loc[2, "IsCompletedOrder"] = 2
        with self.assertRaises(DataContractError) as ctx:
            phase3_enforce_contract(corrupt, total_price_upper=tp_upper)
        self.assertGreaterEqual(len(ctx.exception.failure_cases), 3)
        failures = validate_dataframe_contract(corrupt, total_price_upper=tp_upper)
        self.assertEqual(len(failures), len(ctx.exception.failure_cases))

    def test_point_in_time_join_seals_future_data(self) -> None:
        repeat_cids = self.processed_df["CustomerID"].value_counts()
        cid = repeat_cids[repeat_cids >= 2].index[0]
        cust_rows = self.processed_df[self.processed_df["CustomerID"] == cid].sort_values("Date")
        t1 = pd.to_datetime(cust_rows.iloc[0]["Date"])
        t_before = t1 - pd.Timedelta(days=1)
        spine = pd.DataFrame({"CustomerID": [cid, cid], "event_timestamp": [t_before, t1]})
        joined = get_historical_features_pit(
            spine,
            self.processed_df[["CustomerID", "Date", "OrderID", "PriorCustomerOrders"]],
        )
        self.assertTrue(pd.isna(joined.iloc[0]["OrderID"]))
        self.assertEqual(joined.iloc[1]["OrderID"], cust_rows.iloc[0]["OrderID"])

    def test_end_to_end_pipeline_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_csv = tmp_dir / "cleaned.csv"
            out_db = tmp_dir / "online.db"
            out_audit = tmp_dir / "audit.json"
            df_out, audit = run_pipeline(RAW_DATASET, out_csv, out_db, out_audit)
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_db.exists())
            self.assertTrue(out_audit.exists())
            self.assertEqual(audit["phase3_contract"]["status"], "PASSED")
            with closing(sqlite3.connect(out_db)) as conn:
                cnt = conn.execute("SELECT COUNT(*) FROM order_features_online").fetchone()[0]
            self.assertEqual(cnt, len(df_out))

    def test_imputation_benchmark_knn_preserves_distribution_better_than_mode(self) -> None:
        exp = experiment_imputation_comparison(self.raw_df)
        cat = exp["categorical_coupon_code"]
        self.assertLess(cat["knn_tvd"], cat["mode_tvd"])
        self.assertLess(cat["knn_jsd"], cat["mode_jsd"])
        num_methods = exp["numeric_masked_total_price"]["methods"]
        self.assertGreater(
            num_methods["KNN (k=5)"]["std_preservation_ratio"],
            num_methods["Global Mean"]["std_preservation_ratio"],
        )


if __name__ == "__main__":
    unittest.main()
