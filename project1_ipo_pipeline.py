"""
DecodeLabs Data Science Project 1: Advanced EDA & Feature Engineering
Enterprise IPO (Input-Process-Output) Pipeline for `Dataset for Data Analytics.xlsx`

Implements the full 3-Phase Enterprise Architecture from `Data Science Project 1.pdf`:
  - Phase 1 (Input Fidelity): Missingness Decision Matrix (<5% / 5-20% / >20% KNN)
    and non-parametric IQR Winsorization via `numpy.clip`.
  - Phase 2 (Vectorized Computation Engine): Strictly vectorized NumPy/Pandas
    transformations, Point-in-Time (T <= T_event) historical customer features,
    One-Hot Encoding (orthogonal coordinate space), and Collinearity Eradication.
  - Phase 3 (Structural Contracts & Serving): Pandera-style `@check_io(lazy=True)`
    runtime contract assertions collecting all `failure_cases`, plus Dual-Store
    output (Offline CSV store + Online SQLite lookup store) and Point-in-Time retrieval.
"""

from __future__ import annotations

from contextlib import closing
import argparse
import functools
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


class DataContractError(ValueError):
    """Raised when one or more lazy runtime schema/statistical assertions fail."""

    def __init__(self, failure_cases: list[dict[str, Any]]) -> None:
        self.failure_cases = failure_cases
        summary = "; ".join(f"{f['rule']} (cases={f['failure_cases']})" for f in failure_cases)
        super().__init__(f"Runtime Data Contract failed with {len(failure_cases)} rule(s): {summary}")


# ==============================================================================
# PHASE 1: INPUT FIDELITY (Missingness Decision Matrix & IQR Winsorization)
# ==============================================================================
def compute_euclidean_distance_matrix(X_missing: np.ndarray, X_known: np.ndarray) -> np.ndarray:
    """
    Pure NumPy vectorized Euclidean distance matrix between missing and known samples
    using ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b (zero SciPy dependency).
    """
    diff = X_missing[:, np.newaxis, :] - X_known[np.newaxis, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def knn_impute_categorical(
    df: pd.DataFrame,
    target_col: str,
    numeric_cols: list[str],
    cat_cols: list[str],
    k: int = 5,
) -> pd.Series:
    """
    Vectorized K-Nearest Neighbors (KNN) imputation for categorical columns
    with >20% missingness using standardized Euclidean distance in mixed
    numeric + orthogonal one-hot coordinate space.
    """
    work_num = df[numeric_cols].copy()
    stds = work_num.std(ddof=0).replace(0, 1.0)
    work_num = (work_num - work_num.mean()) / stds

    work_cat = pd.get_dummies(df[cat_cols], drop_first=False, dtype=float)
    feature_matrix = np.hstack([work_num.to_numpy(dtype=float), work_cat.to_numpy(dtype=float)])

    known_mask = df[target_col].notna().to_numpy()
    missing_mask = ~known_mask

    if not missing_mask.any():
        return df[target_col]
    if not known_mask.any():
        raise ValueError(f"Cannot KNN-impute `{target_col}`: all values are missing.")

    effective_k = min(k, int(known_mask.sum()))
    dist_matrix = compute_euclidean_distance_matrix(feature_matrix[missing_mask], feature_matrix[known_mask])
    kth = min(effective_k - 1, dist_matrix.shape[1] - 1)
    nn_indices = np.argpartition(dist_matrix, kth=kth, axis=1)[:, :effective_k]
    known_values = df.loc[known_mask, target_col].to_numpy()

    # Majority vote across k nearest neighbors (deterministic sorted tie-break)
    neighbor_labels = known_values[nn_indices]
    categories = np.unique(known_values)
    vote_counts = np.stack([(neighbor_labels == cat).sum(axis=1) for cat in categories], axis=1)
    imputed_values = categories[np.argmax(vote_counts, axis=1)]

    result = df[target_col].copy()
    result.loc[missing_mask] = imputed_values
    return result


def phase1_input_fidelity(df: pd.DataFrame, knn_k: int = 5) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply the Missing Data Decision Matrix (<5% drop, 5-20% median/group-wise, >20% KNN)
    and non-parametric IQR Winsorization via `numpy.clip`.
    """
    df = df.copy()
    audit: dict[str, Any] = {
        "initial_rows": int(len(df)),
        "duplicate_rows_removed": int(df.duplicated().sum()),
        "missing_actions": {},
        "outlier_caps": {},
    }
    if audit["duplicate_rows_removed"] > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Preserve original missingness signal before imputation
    df["CouponWasMissing"] = df["CouponCode"].isna().astype(int)

    # 1. Missing Data Decision Matrix (<5% drop, 5-20% median/group, >20% KNN)
    missing_pct = df.isna().mean() * 100.0
    for col, pct in missing_pct.items():
        if pct == 0:
            continue
        if pct < 5.0:
            df = df.dropna(subset=[col])
            audit["missing_actions"][col] = f"Dropped rows ({pct:.2f}% < 5%)"
        elif pct <= 20.0:
            if pd.api.types.is_numeric_dtype(df[col]):
                skew = float(df[col].skew())
                if "Product" in df.columns and df["Product"].notna().all():
                    group_med = df.groupby("Product")[col].transform("median")
                    df[col] = df[col].fillna(group_med).fillna(df[col].median())
                    audit["missing_actions"][col] = (
                        f"Group-wise median by Product ({pct:.2f}%, skew={skew:.2f})"
                    )
                else:
                    df[col] = df[col].fillna(df[col].median())
                    audit["missing_actions"][col] = f"Global median ({pct:.2f}%, skew={skew:.2f})"
            else:
                if "Product" in df.columns and col != "Product":
                    group_mode = df.groupby("Product")[col].transform(
                        lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan
                    )
                    df[col] = df[col].fillna(group_mode).fillna(df[col].mode().iloc[0])
                    audit["missing_actions"][col] = f"Group-wise mode by Product ({pct:.2f}%)"
                else:
                    df[col] = df[col].fillna(df[col].mode().iloc[0])
                    audit["missing_actions"][col] = f"Global mode ({pct:.2f}%)"
        else:
            if pd.api.types.is_numeric_dtype(df[col]):
                # Numeric fallback via standardized KNN regression
                num_cols = [
                    c for c in ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice"]
                    if c in df.columns and c != col and df[c].notna().all()
                ]
                work = df[num_cols].copy()
                work = (work - work.mean()) / work.std(ddof=0).replace(0, 1.0)
                mat = work.to_numpy(dtype=float)
                known = df[col].notna().to_numpy()
                miss = ~known
                dmat = compute_euclidean_distance_matrix(mat[miss], mat[known])
                eff_k = min(knn_k, int(known.sum()))
                idx = np.argpartition(dmat, kth=min(eff_k - 1, dmat.shape[1] - 1), axis=1)[:, :eff_k]
                df.loc[miss, col] = df.loc[known, col].to_numpy()[idx].mean(axis=1)
                audit["missing_actions"][col] = f"Numeric KNN imputation k={eff_k} ({pct:.2f}% > 20%)"
            else:
                df[col] = knn_impute_categorical(
                    df,
                    target_col=col,
                    numeric_cols=["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice"],
                    cat_cols=["Product", "PaymentMethod", "ReferralSource"],
                    k=knn_k,
                )
                audit["missing_actions"][col] = f"KNN imputation k={knn_k} ({pct:.2f}% > 20%)"

    # 2. Outlier Neutralization via IQR Winsorization (numpy.clip) vs Z-Score audit
    numeric_cols = ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice"]
    for col in numeric_cols:
        series = df[col].to_numpy(dtype=float)
        q1, q3 = np.quantile(series, [0.25, 0.75])
        iqr = q3 - q1
        lower, upper = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)

        std = float(series.std(ddof=0))
        z_outliers = int((np.abs((series - series.mean()) / (std if std > 0 else 1.0)) > 3.0).sum())
        n_outliers = int(((series < lower) | (series > upper)).sum())

        if n_outliers > 0:
            df[col] = np.clip(series, lower, upper)

        audit["outlier_caps"][col] = {
            "q1": round(float(q1), 2),
            "q3": round(float(q3), 2),
            "iqr": round(float(iqr), 2),
            "lower": round(lower, 2),
            "upper": round(upper, 2),
            "iqr_outliers_capped": n_outliers,
            "zscore_gt3_count": z_outliers,
        }

    audit["final_rows"] = int(len(df))
    return df, audit


# ==============================================================================
# PHASE 2: VECTORIZED COMPUTATION ENGINE & FEATURE ENGINEERING
# ==============================================================================
def phase2_process_engine(df: pd.DataFrame, corr_threshold: float = 0.80) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Execute vectorized feature engineering, Point-in-Time temporal customer history,
    orthogonal One-Hot Encoding, and target-aware Collinearity Eradication.
    """
    df = df.copy()
    report: dict[str, Any] = {
        "engineered_features": [],
        "dropped_collinear": [],
        "matrix_rank_check": {},
    }

    # Sort chronologically so cumulative customer metrics never leak future orders (T < T_event)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "OrderID"], kind="mergesort").reset_index(drop=True)

    # 1. Vectorized Feature Engineering (>= 3 predictive features)
    df["OrderMonth"] = df["Date"].dt.month.astype(int)
    df["OrderDayOfWeek"] = df["Date"].dt.day_of_week.astype(int)
    df["IsWeekend"] = (df["OrderDayOfWeek"] >= 5).astype(int)
    df["CartConversionRatio"] = np.where(df["ItemsInCart"] > 0, df["Quantity"] / df["ItemsInCart"], 0.0)
    df["PricePerCartItem"] = np.where(df["ItemsInCart"] > 0, df["TotalPrice"] / df["ItemsInCart"], 0.0)
    df["CouponApplied"] = (1 - df["CouponWasMissing"]).astype(int)
    df["IsHighValueOrder"] = (df["TotalPrice"] > df["TotalPrice"].median()).astype(int)

    # Point-in-Time strictly causal historical features per customer (T < T_event)
    df["PriorCustomerOrders"] = df.groupby("CustomerID").cumcount().astype(int)
    df["PriorCustomerSpend"] = (
        df.groupby("CustomerID")["TotalPrice"].cumsum() - df["TotalPrice"]
    ).astype(float)

    # Binary classification target
    df["IsCompletedOrder"] = df["OrderStatus"].isin(["Delivered", "Shipped"]).astype(int)

    report["engineered_features"] = [
        "OrderMonth",
        "OrderDayOfWeek",
        "IsWeekend",
        "CartConversionRatio",
        "PricePerCartItem",
        "CouponApplied",
        "IsHighValueOrder",
        "PriorCustomerOrders",
        "PriorCustomerSpend",
        "IsCompletedOrder",
    ]

    # 2. One-Hot Encoding for nominal categories (orthogonal coordinate space)
    ohe_cols = ["Product", "PaymentMethod", "CouponCode", "ReferralSource"]
    df_encoded = pd.get_dummies(df, columns=ohe_cols, drop_first=False, dtype=int)

    # 3. Collinearity Eradication Algorithm (Target: IsCompletedOrder)
    target_col = "IsCompletedOrder"
    exclude_cols = {
        "OrderID",
        "CustomerID",
        "TrackingNumber",
        "ShippingAddress",
        "Date",
        "OrderStatus",
        target_col,
    }
    numeric_predictors = [
        c for c in df_encoded.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_encoded[c])
    ]

    corr_matrix = df_encoded[numeric_predictors].corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    target_corr = df_encoded[numeric_predictors].apply(
        lambda s: abs(float(s.corr(df_encoded[target_col]))) if s.std(ddof=0) > 0 else 0.0
    )
    to_drop: set[str] = set()

    for col in upper_tri.columns:
        high_corr_rows = upper_tri.index[upper_tri[col] > corr_threshold].tolist()
        for row in high_corr_rows:
            if row in to_drop or col in to_drop:
                continue
            r_val = float(upper_tri.loc[row, col])
            weaker = row if target_corr[row] < target_corr[col] else col
            kept = col if weaker == row else row
            to_drop.add(weaker)
            report["dropped_collinear"].append({
                "pair": [row, col],
                "abs_corr": round(r_val, 4),
                "kept": kept,
                "dropped": weaker,
                "reason": f"Lower |corr| with {target_col} ({target_corr[weaker]:.4f} vs {target_corr[kept]:.4f})",
            })

    if to_drop:
        df_encoded = df_encoded.drop(columns=sorted(to_drop))

    # Full-rank audit for continuous numerical predictors
    continuous_cols = [
        c for c in ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice",
                    "CartConversionRatio", "PricePerCartItem", "PriorCustomerOrders", "PriorCustomerSpend"]
        if c in df_encoded.columns
    ]
    if continuous_cols:
        mat = df_encoded[continuous_cols].to_numpy(dtype=float)
        mat_std = (mat - mat.mean(axis=0)) / np.where(mat.std(axis=0) == 0, 1.0, mat.std(axis=0))
        rank = int(np.linalg.matrix_rank(mat_std))
        report["matrix_rank_check"] = {
            "continuous_features": len(continuous_cols),
            "matrix_rank": rank,
            "is_full_rank": rank == len(continuous_cols),
        }

    return df_encoded, report


# ==============================================================================
# PHASE 3: STRUCTURAL CONTRACTS (@check_io(lazy=True)) & DUAL-STORE SERVING
# ==============================================================================
def validate_dataframe_contract(df: pd.DataFrame, total_price_upper: float | None = None) -> list[dict[str, Any]]:
    """
    Lazy runtime contract assertion (mirrors Pandera `lazy=True`).
    Evaluates every structural and statistical rule and aggregates all `failure_cases`
    without crashing on the first violation.
    """
    failures: list[dict[str, Any]] = []

    required_cols = [
        "OrderID", "Date", "CustomerID", "Quantity", "UnitPrice",
        "ItemsInCart", "CartConversionRatio", "IsCompletedOrder",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        failures.append({"rule": f"Required columns present ({missing_cols})", "failure_cases": len(missing_cols)})
        return failures

    checks: list[tuple[str, bool, int]] = [
        ("No missing values anywhere", int(df.isna().sum().sum()) == 0, int(df.isna().sum().sum())),
        ("Unique OrderID primary key", bool(df["OrderID"].is_unique), int(df["OrderID"].duplicated().sum())),
        ("Quantity >= 1", bool((df["Quantity"] >= 1).all()), int((df["Quantity"] < 1).sum())),
        ("UnitPrice > 0", bool((df["UnitPrice"] > 0).all()), int((df["UnitPrice"] <= 0).sum())),
        ("ItemsInCart >= Quantity", bool((df["ItemsInCart"] >= df["Quantity"]).all()), int((df["ItemsInCart"] < df["Quantity"]).sum())),
        (
            "CartConversionRatio in (0, 1]",
            bool(((df["CartConversionRatio"] > 0) & (df["CartConversionRatio"] <= 1.0 + 1e-9)).all()),
            int(((df["CartConversionRatio"] <= 0) | (df["CartConversionRatio"] > 1.0 + 1e-9)).sum()),
        ),
        ("IsCompletedOrder in {0, 1}", bool(df["IsCompletedOrder"].isin([0, 1]).all()), int((~df["IsCompletedOrder"].isin([0, 1])).sum())),
    ]

    if "TotalPrice" in df.columns and total_price_upper is not None:
        checks.append((
            f"TotalPrice <= {total_price_upper} (IQR Upper Bound)",
            bool((df["TotalPrice"] <= total_price_upper + 1e-6).all()),
            int((df["TotalPrice"] > total_price_upper + 1e-6).sum()),
        ))

    if "PriorCustomerOrders" in df.columns:
        checks.append((
            "PriorCustomerOrders >= 0",
            bool((df["PriorCustomerOrders"] >= 0).all()),
            int((df["PriorCustomerOrders"] < 0).sum()),
        ))

    if "PriorCustomerSpend" in df.columns:
        checks.append((
            "PriorCustomerSpend >= 0",
            bool((df["PriorCustomerSpend"] >= -1e-9).all()),
            int((df["PriorCustomerSpend"] < -1e-9).sum()),
        ))

    num_df = df.select_dtypes(include=[np.number])
    inf_count = int(np.isinf(num_df.to_numpy(dtype=float)).sum())
    checks.append(("Zero +/-inf numeric values", inf_count == 0, inf_count))

    for rule, passed, count in checks:
        if not passed:
            failures.append({"rule": rule, "failure_cases": count})
    return failures


def check_io(lazy: bool = True) -> Callable:
    """
    Pandera-compatible decorator interface (`@check_io(lazy=True)`) enforcing
    runtime output contract validation on pipeline stages returning DataFrames.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = func(*args, **kwargs)
            df_out = result[0] if isinstance(result, tuple) else result
            tp_upper = kwargs.get("total_price_upper")
            if isinstance(df_out, pd.DataFrame):
                failures = validate_dataframe_contract(df_out, total_price_upper=tp_upper)
                if failures and not lazy:
                    raise DataContractError([failures[0]])
                if failures and lazy:
                    raise DataContractError(failures)
            return result
        return wrapper
    return decorator


@check_io(lazy=True)
def phase3_enforce_contract(df: pd.DataFrame, total_price_upper: float | None = None) -> pd.DataFrame:
    """Apply runtime structural contract enforcement on the engineered feature table."""
    return df


def materialize_online_store(df: pd.DataFrame, db_path: Path) -> None:
    """
    Materialize Online Store (SQLite point-lookup store simulating Redis/DynamoDB
    low-latency serving) alongside the Offline Store (CSV).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    online_df = df.copy()
    online_df["Date"] = pd.to_datetime(online_df["Date"]).dt.strftime("%Y-%m-%d")

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            online_df.to_sql("order_features_online", conn, if_exists="replace", index=False)
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_order_id ON order_features_online(OrderID)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_customer_date ON order_features_online(CustomerID, Date)")


def get_historical_features_pit(
    entity_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    entity_col: str = "CustomerID",
    timestamp_col: str = "event_timestamp",
) -> pd.DataFrame:
    """
    Point-in-Time (T <= T_event) temporal join matching an entity spine against
    historical feature snapshots, cryptographically sealing future information.
    """
    left = entity_df.copy()
    right = feature_df.copy()
    left[timestamp_col] = pd.to_datetime(left[timestamp_col])
    right["Date"] = pd.to_datetime(right["Date"])

    left = left.sort_values(timestamp_col)
    right = right.sort_values("Date")

    joined = pd.merge_asof(
        left,
        right,
        left_on=timestamp_col,
        right_on="Date",
        by=entity_col,
        direction="backward",
        allow_exact_matches=True,
    )
    return joined


def run_pipeline(
    input_path: Path,
    output_csv: Path,
    online_db: Path | None = None,
    audit_json: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the complete end-to-end IPO pipeline."""
    raw_df = pd.read_excel(input_path)
    print(f"[INPUT] Loaded {raw_df.shape[0]} rows x {raw_df.shape[1]} columns from {input_path.name}")

    clean_df, p1_audit = phase1_input_fidelity(raw_df)
    print("[PHASE 1] Missing actions:", p1_audit["missing_actions"])
    print("[PHASE 1] Outlier caps:", p1_audit["outlier_caps"])

    processed_df, p2_report = phase2_process_engine(clean_df, corr_threshold=0.80)
    print(f"[PHASE 2] Engineered {len(p2_report['engineered_features'])} features:", p2_report["engineered_features"])
    print("[PHASE 2] Collinearity drops:", p2_report["dropped_collinear"])
    print("[PHASE 2] Matrix rank check:", p2_report["matrix_rank_check"])

    tp_upper = p1_audit["outlier_caps"]["TotalPrice"]["upper"]
    validated_df = phase3_enforce_contract(processed_df, total_price_upper=tp_upper)
    print(f"[PHASE 3] Lazy contract validation PASSED (0 failure cases). Output shape: {validated_df.shape}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_csv(output_csv, index=False)
    print(f"[OUTPUT - OFFLINE STORE] Saved cleaned dataset to {output_csv}")

    if online_db is not None:
        materialize_online_store(validated_df, online_db)
        print(f"[OUTPUT - ONLINE STORE] Materialized indexed feature table to {online_db}")

    full_audit = {
        "input_file": str(input_path.name),
        "phase1_input_fidelity": p1_audit,
        "phase2_process_engine": p2_report,
        "phase3_contract": {
            "status": "PASSED",
            "failure_cases": [],
            "output_shape": list(validated_df.shape),
        },
    }
    if audit_json is not None:
        audit_json.parent.mkdir(parents=True, exist_ok=True)
        audit_json.write_text(json.dumps(full_audit, indent=2), encoding="utf-8")
        print(f"[AUDIT] Wrote pipeline audit to {audit_json}")

    return validated_df, full_audit


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="DecodeLabs Project 1: Enterprise IPO Pipeline")
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "Dataset for Data Analytics.xlsx",
        help="Path to raw Excel dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "outputs" / "cleaned_dataset.csv",
        help="Path to Offline Store CSV output",
    )
    parser.add_argument(
        "--online-db",
        type=Path,
        default=project_dir / "outputs" / "online_feature_store.db",
        help="Path to Online Store SQLite output",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=project_dir / "outputs" / "pipeline_audit.json",
        help="Path to JSON audit report",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        input_path=args.input,
        output_csv=args.output,
        online_db=args.online_db,
        audit_json=args.audit_json,
    )
