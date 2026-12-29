"""End-to-end imbalanced classification model evaluation pipeline.

Applies the evaluation toolkit in evaluator.py to:
  1. 'fraud' (default): A reproducible 10,000-row severe-imbalance benchmark
     (~4.8% positive class) demonstrating the 95%+ accuracy paradox, 5-fold
     stratified CV stability, confusion matrices, ROC vs PR curves, and OOF
     threshold calibration.
  2. 'telco': Real-world mixed categorical/numeric Telco Customer Churn
     dataset (26.5% positive class) verifying dataset-agnostic preprocessing
     and comparing metric behavior under moderate vs severe imbalance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Allow running directly as `python model-evaluation/pipeline.py` from repo root.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluator import (  # noqa: E402
    build_fold_details_table,
    build_summary_table,
    evaluate_cross_validation,
    evaluate_holdout,
    find_oof_best_threshold,
    plot_accuracy_paradox,
    plot_confusion_matrices,
    plot_cv_scores,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_threshold_tradeoff,
    sweep_thresholds,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

FRAUD_FEATURE_NAMES = [
    "tx_amount_log",
    "velocity_1h",
    "velocity_24h",
    "merchant_risk_score",
    "device_trust_score",
    "geo_distance_km",
    "ip_proxy_score",
    "card_age_days",
    "acct_tenure_days",
    "avg_ticket_ratio",
    "cross_border_signal",
    "night_activity_index",
    "failed_pin_count_7d",
    "billing_ship_mismatch",
    "category_chargeback_rate",
    "session_duration_z",
    "email_domain_risk",
    "bin_velocity_ratio",
    "country_entropy_30d",
    "auth_latency_z",
]


def load_fraud_dataset() -> tuple[pd.DataFrame, pd.Series, tuple[str, str], str]:
    """Generate the deterministic 95%+ majority-class fraud-screening benchmark."""
    X, y = make_classification(
        n_samples=10000,
        n_features=len(FRAUD_FEATURE_NAMES),
        n_informative=6,
        n_redundant=4,
        n_clusters_per_class=2,
        weights=[0.96, 0.04],
        flip_y=0.015,
        class_sep=0.85,
        random_state=RANDOM_STATE,
    )
    X_df = pd.DataFrame(X, columns=FRAUD_FEATURE_NAMES)
    y_ser = pd.Series(y, name="is_fraud")
    return (
        X_df,
        y_ser,
        ("Legitimate", "Fraud"),
        "Imbalanced Fraud-Screening Benchmark (n=10,000, 20 numeric features)",
    )


def load_telco_dataset(repo_root: Path) -> tuple[pd.DataFrame, pd.Series, tuple[str, str], str]:
    """Load the real-world Telco Customer Churn dataset from data/."""
    csv_path = repo_root / "data" / "Telco-Customer-Churn.csv"
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y_ser = (df["Churn"] == "Yes").astype(int)
    X_df = df.drop(columns=["Churn"])
    return (
        X_df,
        y_ser,
        ("No Churn", "Churn"),
        "Telco Customer Churn (n=7,043, 19 mixed features)",
    )


def build_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Build baseline and classifier pipelines with strict leakage-safe preprocessing."""
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    scaled_steps = [("num", StandardScaler(), numeric)]
    unscaled_steps = [("num", "passthrough", numeric)]
    if categorical:
        ohe = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
        scaled_steps.append(("cat", ohe, categorical))
        unscaled_steps.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                categorical,
            )
        )

    prep_scaled = ColumnTransformer(scaled_steps)
    prep_unscaled = ColumnTransformer(unscaled_steps)

    return {
        "Dummy (Most Frequent)": Pipeline(
            [("prep", prep_unscaled), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Logistic Regression": Pipeline(
            [
                ("prep", prep_scaled),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Logistic Regression (Balanced)": Pipeline(
            [
                ("prep", prep_scaled),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", prep_unscaled),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", prep_unscaled),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.08,
                        max_depth=5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def run_suite(dataset_name: str, output_dir: Path, n_splits: int) -> None:
    """Execute CV, held-out testing, threshold calibration, and chart export."""
    repo_root = BASE_DIR.parent
    if dataset_name == "fraud":
        X, y, labels, description = load_fraud_dataset()
    elif dataset_name == "telco":
        X, y, labels, description = load_telco_dataset(repo_root)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pos_rate = float(y.mean())
    print(f"Dataset: {description}")
    print(
        f"Class balance -> {labels[0]}: {1 - pos_rate:.2%} ({int((y == 0).sum())}) | "
        f"{labels[1]}: {pos_rate:.2%} ({int((y == 1).sum())})"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"Stratified split -> Train: {len(X_train)} ({int(y_train.sum())} pos) | "
        f"Test: {len(X_test)} ({int(y_test.sum())} pos)\n"
    )

    models = build_models(X)

    print(f"Running {n_splits}-fold Stratified Cross-Validation on training set...", flush=True)
    cv_results = evaluate_cross_validation(
        models, X_train, y_train, n_splits=n_splits, random_state=RANDOM_STATE
    )
    for name, res in cv_results.items():
        s = res.summary_dict()
        print(
            f"  {name:32s} | Acc={s['cv_accuracy_mean']:.4f}+/-{s['cv_accuracy_std']:.4f} | "
            f"F1={s['cv_f1_mean']:.4f}+/-{s['cv_f1_std']:.4f} | "
            f"ROC-AUC={s['cv_roc_auc_mean']:.4f}+/-{s['cv_roc_auc_std']:.4f} | "
            f"PR-AUC={s['cv_average_precision_mean']:.4f}+/-{s['cv_average_precision_std']:.4f}",
            flush=True,
        )

    print("\nEvaluating on held-out test set...", flush=True)
    _, holdout_results = evaluate_holdout(
        models, X_train, X_test, y_train, y_test, target_names=labels
    )

    summary_df = build_summary_table(cv_results, holdout_results)
    fold_df = build_fold_details_table(cv_results)

    print("\n" + "=" * 100)
    print("HELD-OUT TEST + CV SUMMARY (ranked by PR-AUC)")
    print("=" * 100)
    cols = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC (AP)",
        "cv_f1_mean",
        "cv_f1_std",
        "TP",
        "FP",
        "FN",
        "TN",
    ]
    print(summary_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Identify top non-dummy model by PR-AUC for OOF threshold calibration check.
    non_dummy = summary_df[~summary_df["Model"].str.contains("Dummy", case=False)]
    best_model_name = str(non_dummy.iloc[0]["Model"])
    oof_thr, _ = find_oof_best_threshold(
        y_train, cv_results[best_model_name].oof_proba, metric="f1"
    )
    best_test_proba = holdout_results[best_model_name].y_proba
    y_test_arr = np.asarray(y_test)
    y_pred_tuned = (best_test_proba >= oof_thr).astype(int)
    tn_t, fp_t, fn_t, tp_t = (
        int(v) for v in confusion_matrix(y_test_arr, y_pred_tuned, labels=[0, 1]).ravel()
    )
    tuned_metrics = {
        "model": best_model_name,
        "oof_optimal_threshold": oof_thr,
        "default_threshold_metrics": {
            "threshold": 0.50,
            "accuracy": holdout_results[best_model_name].accuracy,
            "precision": holdout_results[best_model_name].precision,
            "recall": holdout_results[best_model_name].recall,
            "f1": holdout_results[best_model_name].f1,
            "tn": holdout_results[best_model_name].tn,
            "fp": holdout_results[best_model_name].fp,
            "fn": holdout_results[best_model_name].fn,
            "tp": holdout_results[best_model_name].tp,
        },
        "oof_tuned_threshold_metrics": {
            "threshold": oof_thr,
            "accuracy": float(accuracy_score(y_test_arr, y_pred_tuned)),
            "precision": float(precision_score(y_test_arr, y_pred_tuned, zero_division=0)),
            "recall": float(recall_score(y_test_arr, y_pred_tuned)),
            "f1": float(f1_score(y_test_arr, y_pred_tuned)),
            "tn": tn_t,
            "fp": fp_t,
            "fn": fn_t,
            "tp": tp_t,
        },
    }

    print(f"\nOOF Threshold Calibration for {best_model_name} (selected on X_train CV only):")
    print(
        f"  Default t=0.50 -> Acc={tuned_metrics['default_threshold_metrics']['accuracy']:.4f}, "
        f"Prec={tuned_metrics['default_threshold_metrics']['precision']:.4f}, "
        f"Rec={tuned_metrics['default_threshold_metrics']['recall']:.4f}, "
        f"F1={tuned_metrics['default_threshold_metrics']['f1']:.4f} "
        f"(TP={tuned_metrics['default_threshold_metrics']['tp']}, FP={tuned_metrics['default_threshold_metrics']['fp']}, FN={tuned_metrics['default_threshold_metrics']['fn']})"
    )
    print(
        f"  OOF t={oof_thr:.2f}     -> Acc={tuned_metrics['oof_tuned_threshold_metrics']['accuracy']:.4f}, "
        f"Prec={tuned_metrics['oof_tuned_threshold_metrics']['precision']:.4f}, "
        f"Rec={tuned_metrics['oof_tuned_threshold_metrics']['recall']:.4f}, "
        f"F1={tuned_metrics['oof_tuned_threshold_metrics']['f1']:.4f} "
        f"(TP={tp_t}, FP={fp_t}, FN={fn_t})"
    )

    sweep_df = sweep_thresholds(y_test_arr, best_test_proba)

    # Export tabular and JSON reports.
    summary_df.to_csv(output_dir / "results_summary.csv", index=False)
    fold_df.to_csv(output_dir / "cv_fold_details.csv", index=False)
    sweep_df.to_csv(output_dir / "threshold_sweep.csv", index=False)

    with open(output_dir / "classification_reports.txt", "w", encoding="utf-8") as fh:
        for name, res in holdout_results.items():
            fh.write(f"{'=' * 60}\n{name}\n{'=' * 60}\n{res.classification_report_text}\n")

    with open(output_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": description,
                "positive_rate": pos_rate,
                "majority_baseline_accuracy": 1.0 - pos_rate,
                "split": {
                    "n_train": int(len(X_train)),
                    "n_test": int(len(X_test)),
                    "test_size": TEST_SIZE,
                    "stratified": True,
                    "cv_folds": n_splits,
                    "random_state": RANDOM_STATE,
                },
                "results": summary_df.to_dict(orient="records"),
                "threshold_calibration": tuned_metrics,
            },
            fh,
            indent=2,
        )

    # Generate visual figures.
    test_pos_rate = float(y_test_arr.mean())
    plot_accuracy_paradox(holdout_results, test_pos_rate, fig_dir / "accuracy_paradox.png")
    plot_cv_scores(cv_results, fig_dir / "cv_fold_scores.png")
    plot_confusion_matrices(holdout_results, labels, fig_dir / "confusion_matrices.png")
    plot_roc_curves(holdout_results, fig_dir / "roc_curves.png")
    plot_precision_recall_curves(
        holdout_results, test_pos_rate, fig_dir / "precision_recall_curves.png"
    )
    plot_threshold_tradeoff(
        sweep_df, best_model_name, oof_thr, fig_dir / "threshold_tradeoff.png"
    )
    print(f"\nSaved figures and reports to {output_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run imbalanced classification evaluation suite.")
    parser.add_argument(
        "--dataset",
        choices=["fraud", "telco"],
        default="fraud",
        help="Dataset benchmark to evaluate (default: fraud).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=N_SPLITS,
        help="Number of stratified CV folds (default: 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for figures and metrics (default: model-evaluation/ for fraud).",
    )
    args = parser.parse_args()

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = BASE_DIR if args.dataset == "fraud" else BASE_DIR / "telco_verification"

    run_suite(args.dataset, out_dir, args.folds)


if __name__ == "__main__":
    main()
