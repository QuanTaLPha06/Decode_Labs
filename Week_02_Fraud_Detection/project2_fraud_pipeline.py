"""
DecodeLabs Data Science Project 2: Supervised Learning (Fraud Detection Pipeline)
"The Leak-Free Pipeline: Architecting Robust Fraud Detection Systems with SMOTE and Imblearn"

Implements every requirement from `Data Science Project 2.pdf`:
  1. High-Imbalance Financial Dataset (99.83% Legitimate / 0.17% Fraudulent) or custom CSV via `--input`.
  2. Trap #1 Verification: Accuracy Illusion Dummy Classifier (99.83% accuracy, 0.00% Recall).
  3. Trap #2 Verification: Quantifying Pre-Split SMOTE Leakage vs. Leak-Free Splits.
  4. Sampling Strategy Comparison: None vs. RandomUnderSampler vs. RandomOverSampler vs. SMOTE.
  5. Linear Pipeline (`StandardScaler -> SMOTE -> LogisticRegression`) vs.
     Ensemble Pipeline (`SMOTE -> RandomForestClassifier`) inside `imblearn.pipeline.Pipeline`.
  6. Golden Rule of Validation: 5-Fold `StratifiedKFold` inside `GridSearchCV` optimizing ROC-AUC
     (zero leakage to scaling or validation folds), evaluated on untouched 20% test data with
     Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler


def generate_imbalanced_fraud_dataset(
    n_samples: int = 25_000,
    fraud_rate: float = 0.0017,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a realistic credit-card-style transaction dataset mirroring Slide 5
    (99.83% Legitimate / 0.17% Fraudulent) with multi-scale `Time`, `V1..V28`,
    and heavy-tailed `Amount` plus two non-linear fraud regimes.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(15, int(round(n_samples * fraud_rate)))
    n_legit = n_samples - n_fraud

    # Legitimate baseline transactions
    legit_v = rng.normal(0.0, 1.0, size=(n_legit, 28))
    legit_time = rng.uniform(0.0, 172_792.0, size=n_legit)
    legit_amount = np.clip(rng.lognormal(mean=3.3, sigma=1.35, size=n_legit), 0.50, 25_000.0)

    # Fraudulent transactions split across two opposite non-linear regimes
    # (so linear boundaries struggle while Random Forest partitions cleanly):
    n_regime_a = n_fraud // 2
    n_regime_b = n_fraud - n_regime_a

    fraud_v = rng.normal(0.0, 1.15, size=(n_fraud, 28))
    # Regime A: Positive (V4, V11, V12) & negative V14
    fraud_v[:n_regime_a, 3] += rng.normal(2.35, 0.70, size=n_regime_a)   # V4
    fraud_v[:n_regime_a, 10] += rng.normal(2.20, 0.70, size=n_regime_a)  # V11
    fraud_v[:n_regime_a, 11] += rng.normal(2.10, 0.70, size=n_regime_a)  # V12
    fraud_v[:n_regime_a, 13] -= rng.normal(2.45, 0.75, size=n_regime_a)  # V14

    # Regime B: Opposite quadrant non-linear shift in (V1, V3, V10, V17)
    fraud_v[n_regime_a:, 0] -= rng.normal(2.35, 0.70, size=n_regime_b)   # V1
    fraud_v[n_regime_a:, 2] -= rng.normal(2.40, 0.70, size=n_regime_b)   # V3
    fraud_v[n_regime_a:, 9] -= rng.normal(2.25, 0.70, size=n_regime_b)   # V10
    fraud_v[n_regime_a:, 16] += rng.normal(2.30, 0.75, size=n_regime_b)  # V17

    fraud_time = np.concatenate([
        rng.uniform(0.0, 65_000.0, size=n_regime_a),
        rng.uniform(85_000.0, 172_792.0, size=n_regime_b),
    ])
    fraud_amount = np.concatenate([
        np.clip(rng.lognormal(mean=1.4, sigma=0.70, size=n_regime_a), 0.50, 85.0),
        np.clip(rng.lognormal(mean=6.3, sigma=0.90, size=n_regime_b), 120.0, 18_000.0),
    ])

    all_v = np.vstack([legit_v, fraud_v])
    all_time = np.concatenate([legit_time, fraud_time])
    all_amount = np.concatenate([legit_amount, fraud_amount])
    all_class = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    cols: dict[str, Any] = {"Time": np.round(all_time, 1)}
    for idx in range(28):
        cols[f"V{idx + 1}"] = np.round(all_v[:, idx], 6)
    cols["Amount"] = np.round(all_amount, 2)
    cols["Class"] = all_class

    df = pd.DataFrame(cols).sort_values("Time", kind="mergesort").reset_index(drop=True)
    return df


def load_fraud_dataset(input_path: Path | None, generated_out_path: Path) -> tuple[pd.DataFrame, str]:
    """Load an external fraud CSV (e.g., `creditcard.csv`) or generate the 99.83%/0.17% dataset."""
    if input_path is not None and input_path.exists():
        df = pd.read_csv(input_path)
        if "Class" not in df.columns:
            for candidate in ("is_fraud", "IsFraud", "fraud", "target"):
                if candidate in df.columns:
                    df = df.rename(columns={candidate: "Class"})
                    break
        if "Class" not in df.columns:
            raise ValueError(f"Expected binary target column `Class` in {input_path}")
        return df, f"external:{input_path.name}"

    generated_out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_imbalanced_fraud_dataset(n_samples=25_000, fraud_rate=0.0017, seed=42)
    df.to_csv(generated_out_path, index=False)
    return df, f"generated:{generated_out_path.name}"


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """
    Compute strict Fraud Detection metrics (Precision, Recall, F1, ROC-AUC, PR-AUC,
    and Confusion Matrix), plus Accuracy solely to expose the Accuracy Paradox.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "misleading_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def run_trap1_accuracy_paradox(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Demonstrate Trap #1: Dummy Classifier always predicting Legitimate (0)."""
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_pred = dummy.predict(X_test)
    y_prob = dummy.predict_proba(X_test)[:, 1]
    return evaluate_binary_predictions(y_test.to_numpy(), y_pred, y_prob)


def run_trap2_leakage_demo(df: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """
    Demonstrate Trap #2: Applying SMOTE globally BEFORE `train_test_split` leaks synthetic
    interpolations grounded in test/train neighbors across partitions, inflating metrics
    compared to honest evaluation on untouched imbalanced test data.
    """
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # Leaky flow: Scale + SMOTE globally BEFORE splitting
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    smote = SMOTE(random_state=seed)
    X_res, y_res = smote.fit_resample(X_scaled, y)
    X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
        X_res, y_res, test_size=0.20, stratify=y_res, random_state=seed
    )
    rf_leaky = RandomForestClassifier(n_estimators=60, max_depth=20, random_state=seed, n_jobs=-1)
    rf_leaky.fit(X_tr_l, y_tr_l)
    leaky_test_metrics = evaluate_binary_predictions(
        y_te_l.to_numpy(),
        rf_leaky.predict(X_te_l),
        rf_leaky.predict_proba(X_te_l)[:, 1],
    )

    # Honest reality check: evaluate that same globally trained model on untouched raw fraud cases
    X_tr_h, X_te_h, y_tr_h, y_te_h = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    leak_free_pipe = ImbPipeline([
        ("smote", SMOTE(random_state=seed)),
        ("classifier", RandomForestClassifier(n_estimators=60, max_depth=20, random_state=seed, n_jobs=-1)),
    ])
    leak_free_pipe.fit(X_tr_h, y_tr_h)
    honest_metrics = evaluate_binary_predictions(
        y_te_h.to_numpy(),
        leak_free_pipe.predict(X_te_h),
        leak_free_pipe.predict_proba(X_te_h)[:, 1],
    )

    return {
        "leaky_pre_split_smote_test": leaky_test_metrics,
        "leak_free_post_split_test": honest_metrics,
    }


def run_sampling_strategy_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """
    Compare Imbalanced Handling Strategies inside leak-free `imblearn.pipeline.Pipeline`
    plus scaling sensitivity check for LogisticRegression (Slide 8 & Slide 13).
    """
    strategies: dict[str, ImbPipeline] = {
        "LR_Unscaled_NoSMOTE": ImbPipeline([
            ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "LR_Scaled_NoResample": ImbPipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "LR_Scaled_UnderSample": ImbPipeline([
            ("scaler", StandardScaler()),
            ("sampler", RandomUnderSampler(random_state=seed)),
            ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "LR_Scaled_OverSample": ImbPipeline([
            ("scaler", StandardScaler()),
            ("sampler", RandomOverSampler(random_state=seed)),
            ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "LR_Scaled_SMOTE": ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(k_neighbors=5, random_state=seed)),
            ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
        ]),
        "RF_NoResample": ImbPipeline([
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=20, random_state=seed, n_jobs=-1)),
        ]),
        "RF_UnderSample": ImbPipeline([
            ("sampler", RandomUnderSampler(random_state=seed)),
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=20, random_state=seed, n_jobs=-1)),
        ]),
        "RF_OverSample": ImbPipeline([
            ("sampler", RandomOverSampler(random_state=seed)),
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=20, random_state=seed, n_jobs=-1)),
        ]),
        "RF_SMOTE": ImbPipeline([
            ("smote", SMOTE(k_neighbors=5, random_state=seed)),
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=20, random_state=seed, n_jobs=-1)),
        ]),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, pipe in strategies.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_binary_predictions(y_test.to_numpy(), y_pred, y_prob)
        if hasattr(pipe[-1], "n_iter_"):
            metrics["converged_iters"] = int(np.max(pipe[-1].n_iter_))
        results[name] = metrics
    return results


def build_tuned_pipelines_and_tune(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_splits: int = 5,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """
    Construct the production Linear (`StandardScaler -> SMOTE -> LogisticRegression`) and
    Ensemble (`SMOTE -> RandomForestClassifier`) `imblearn` pipelines and tune both
    preprocessing (`smote__k_neighbors`) and classifier hyperparameters holistically
    inside 5-fold `StratifiedKFold` `GridSearchCV` optimizing ROC-AUC (Slides 14-18).
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    # 1. Linear Pipeline (StandardScaler MUST live inside pipeline)
    lr_pipe = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=seed)),
        ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
    ])
    lr_grid = {
        "smote__k_neighbors": [3, 5, 7],
        "classifier__C": [0.01, 0.1, 1.0],
    }
    lr_search = GridSearchCV(
        estimator=lr_pipe,
        param_grid=lr_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)
    lr_prob = lr_search.predict_proba(X_test)[:, 1]
    lr_pred = lr_search.predict(X_test)

    # 2. Ensemble Pipeline (No StandardScaler required for ordinal tree splits)
    rf_pipe = ImbPipeline([
        ("smote", SMOTE(random_state=seed)),
        ("classifier", RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=-1)),
    ])
    rf_grid = {
        "smote__k_neighbors": [3, 5, 7],
        "classifier__max_depth": [10, 20, None],
    }
    rf_search = GridSearchCV(
        estimator=rf_pipe,
        param_grid=rf_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)
    rf_prob = rf_search.predict_proba(X_test)[:, 1]
    rf_pred = rf_search.predict(X_test)

    # Zero-leakage out-of-fold CV F1 threshold calibration on X_train only
    oof_lr = cross_val_predict(lr_search.best_estimator_, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    lr_p, lr_r, lr_t = precision_recall_curve(y_train, oof_lr)
    lr_f1 = 2 * lr_p[:-1] * lr_r[:-1] / np.maximum(lr_p[:-1] + lr_r[:-1], 1e-12)
    lr_best_thr = float(lr_t[np.argmax(lr_f1)])

    oof_rf = cross_val_predict(rf_search.best_estimator_, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    rf_p, rf_r, rf_t = precision_recall_curve(y_train, oof_rf)
    rf_f1 = 2 * rf_p[:-1] * rf_r[:-1] / np.maximum(rf_p[:-1] + rf_r[:-1], 1e-12)
    rf_best_thr = float(rf_t[np.argmax(rf_f1)])

    # Top feature importances from tuned Random Forest
    feat_names = X_train.columns.tolist()
    importances = rf_search.best_estimator_.named_steps["classifier"].feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    top_features = [
        {"feature": feat_names[i], "importance": round(float(importances[i]), 4)}
        for i in top_idx
    ]

    summary = {
        "logistic_regression_tuned": {
            "pipeline_steps": list(lr_pipe.named_steps.keys()),
            "best_params": lr_search.best_params_,
            "best_cv_roc_auc": round(float(lr_search.best_score_), 4),
            "oof_optimal_threshold": round(lr_best_thr, 4),
            "test_metrics": evaluate_binary_predictions(y_test.to_numpy(), lr_pred, lr_prob),
            "test_metrics_calibrated_thr": evaluate_binary_predictions(
                y_test.to_numpy(), (lr_prob >= lr_best_thr).astype(int), lr_prob
            ),
        },
        "random_forest_tuned": {
            "pipeline_steps": list(rf_pipe.named_steps.keys()),
            "best_params": {k: (v if v is not None else "None") for k, v in rf_search.best_params_.items()},
            "best_cv_roc_auc": round(float(rf_search.best_score_), 4),
            "oof_optimal_threshold": round(rf_best_thr, 4),
            "test_metrics": evaluate_binary_predictions(y_test.to_numpy(), rf_pred, rf_prob),
            "test_metrics_calibrated_thr": evaluate_binary_predictions(
                y_test.to_numpy(), (rf_prob >= rf_best_thr).astype(int), rf_prob
            ),
            "top_10_features": top_features,
        },
    }

    curves = {
        "logistic_regression": _extract_curves(y_test.to_numpy(), lr_prob),
        "random_forest": _extract_curves(y_test.to_numpy(), rf_prob),
    }
    return summary, curves


def _extract_curves(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, np.ndarray]:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    return {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec}


def run_project2_pipeline(
    input_path: Path | None = None,
    output_dir: Path | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Run the end-to-end Project 2 Fraud Detection pipeline and persist artifacts."""
    root = Path(__file__).resolve().parent
    out_dir = output_dir or (root / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = out_dir / "fraud_transactions.csv"
    df, source_desc = load_fraud_dataset(input_path, dataset_path)

    n_total = len(df)
    n_fraud = int((df["Class"] == 1).sum())
    n_legit = int((df["Class"] == 0).sum())
    fraud_pct = (n_fraud / n_total) * 100.0
    print(f"[PROJECT 2 - DATA] Loaded {n_total:,} transactions ({source_desc}): {n_legit:,} legit ({100-fraud_pct:.2f}%), {n_fraud} fraud ({fraud_pct:.2f}%)")

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # Strict stratified split BEFORE any scaling or SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    print(f"[PROJECT 2 - SPLIT] Train={len(X_train):,} (fraud={int(y_train.sum())}), Test={len(X_test):,} (fraud={int(y_test.sum())})")

    trap1 = run_trap1_accuracy_paradox(X_train, y_train, X_test, y_test)
    print(f"[PROJECT 2 - TRAP #1] Dummy Accuracy={trap1['misleading_accuracy']*100:.2f}%, Recall={trap1['recall']:.4f}, ROC-AUC={trap1['roc_auc']:.4f}")

    trap2 = run_trap2_leakage_demo(df, seed=seed)
    print(
        f"[PROJECT 2 - TRAP #2] Leaky Pre-Split SMOTE Test ROC-AUC={trap2['leaky_pre_split_smote_test']['roc_auc']} "
        f"vs. Honest Leak-Free Test ROC-AUC={trap2['leak_free_post_split_test']['roc_auc']}"
    )

    sampling_comp = run_sampling_strategy_comparison(X_train, y_train, X_test, y_test, seed=seed)
    print("[PROJECT 2 - SAMPLING] Completed 9 strategy & scaling comparisons.")

    tuned_summary, curves = build_tuned_pipelines_and_tune(X_train, y_train, X_test, y_test, cv_splits=5, seed=seed)
    print(
        f"[PROJECT 2 - GRIDSEARCHCV] Best LR ROC-AUC={tuned_summary['logistic_regression_tuned']['test_metrics']['roc_auc']} "
        f"(Recall={tuned_summary['logistic_regression_tuned']['test_metrics']['recall']}, Precision={tuned_summary['logistic_regression_tuned']['test_metrics']['precision']}) | "
        f"Best RF ROC-AUC={tuned_summary['random_forest_tuned']['test_metrics']['roc_auc']} "
        f"(Recall={tuned_summary['random_forest_tuned']['test_metrics']['recall']}, Precision={tuned_summary['random_forest_tuned']['test_metrics']['precision']})"
    )

    results = {
        "dataset": {
            "source": source_desc,
            "total_transactions": n_total,
            "legitimate_count": n_legit,
            "fraud_count": n_fraud,
            "fraud_rate_pct": round(fraud_pct, 4),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_fraud_count": int(y_train.sum()),
            "test_fraud_count": int(y_test.sum()),
        },
        "trap1_accuracy_paradox": trap1,
        "trap2_leakage_comparison": trap2,
        "sampling_and_scaling_comparison": sampling_comp,
        "tuned_gridsearch_models": tuned_summary,
    }

    json_path = out_dir / "project2_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[PROJECT 2 - OUTPUT] Saved metrics & audit to {json_path}")
    return results, curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DecodeLabs Project 2: Leak-Free Fraud Detection Pipeline")
    parser.add_argument("--input", type=Path, default=None, help="Optional path to external fraud CSV (with `Class` target)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory to write Project 2 outputs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_project2_pipeline(input_path=args.input, output_dir=args.output_dir)
