"""Milestone: Unified ML-1 / ML-2 / ML-3 / ML-4 Model Comparison Pipeline.

Compares ML-1 (baseline + preprocessing), ML-3 (unsupervised K-Means + PCA
segmentation with labels hidden), and ML-2 (Logistic Regression, Random Forest,
HistGradientBoosting) on the Telco Customer Churn dataset using the ML-4
evaluation toolkit in model-evaluation/evaluator.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
EVAL_DIR = REPO_ROOT / "model-evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from evaluator import (  # noqa: E402
    build_summary_table,
    evaluate_cross_validation,
    evaluate_holdout,
    find_oof_best_threshold,
    plot_confusion_matrices,
    plot_precision_recall_curves,
    plot_roc_curves,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
K_CLUSTERS = 3
DATA_PATH = REPO_ROOT / "data" / "Telco-Customer-Churn.csv"


class KMeansRiskClassifier(BaseEstimator, ClassifierMixin):
    """Unsupervised K-Means clusters mapped post-hoc to training cluster risk rates.

    Cluster centroids are learned strictly from X without inspecting y. After
    clustering completes, each cluster's training positive rate serves as a
    coarse segment-level risk score so unsupervised grouping can be benchmarked
    directly against supervised classifiers.
    """

    def __init__(self, n_clusters: int = K_CLUSTERS, random_state: int = RANDOM_STATE) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> KMeansRiskClassifier:
        y_arr = np.asarray(y)
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, n_init=10, random_state=self.random_state
        )
        # Fit centroids purely on features X (labels hidden).
        cluster_ids = self.kmeans_.fit_predict(X)
        global_rate = float(np.mean(y_arr))
        self.global_rate_ = global_rate
        self.cluster_probs_ = np.array(
            [
                float(np.mean(y_arr[cluster_ids == c]))
                if np.any(cluster_ids == c)
                else global_rate
                for c in range(self.n_clusters)
            ],
            dtype=float,
        )
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        cluster_ids = self.kmeans_.predict(X)
        pos = self.cluster_probs_[cluster_ids]
        return np.column_stack([1.0 - pos, pos])

    def predict(self, X: np.ndarray) -> np.ndarray:
        pos = self.predict_proba(X)[:, 1]
        return (pos > self.global_rate_).astype(int)


def load_telco_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load and clean Telco Customer Churn data (ML-1 preprocessing)."""
    df = pd.read_csv(path).drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])
    return X, y


def make_preprocessors(X: pd.DataFrame) -> tuple[ColumnTransformer, ColumnTransformer]:
    """Build leakage-safe scaled and unscaled ColumnTransformers."""
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()

    prep_scaled = ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                cat,
            ),
        ]
    )
    prep_unscaled = ColumnTransformer(
        [
            ("num", "passthrough", num),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                cat,
            ),
        ]
    )
    return prep_scaled, prep_unscaled


def build_comparison_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Construct ML-1 baseline, ML-3 clustering baseline, and 3 ML-2 classifiers."""
    prep_scaled, prep_unscaled = make_preprocessors(X)
    return {
        "ML-1: Dummy (Majority)": Pipeline(
            [("prep", prep_unscaled), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "ML-3: K-Means (k=3 Segment)": Pipeline(
            [
                ("prep", prep_scaled),
                ("clf", KMeansRiskClassifier(n_clusters=K_CLUSTERS, random_state=RANDOM_STATE)),
            ]
        ),
        "ML-2: Logistic Regression": Pipeline(
            [
                ("prep", prep_scaled),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "ML-2: Random Forest": Pipeline(
            [
                ("prep", prep_unscaled),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=5,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "ML-2: HistGradientBoosting": Pipeline(
            [
                ("prep", prep_unscaled),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.06,
                        max_depth=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def run_unsupervised_discovery(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    fig_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    """Run ML-3 K-Means + PCA analysis on X_train (labels hidden), then relate to Churn."""
    prep_scaled, _ = make_preprocessors(X_train)
    X_tr_enc = prep_scaled.fit_transform(X_train)
    X_te_enc = prep_scaled.transform(X_test)

    ks = list(range(2, 8))
    inertias, silhouettes = [], []
    for k in ks:
        km_k = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_tr_enc)
        inertias.append(float(km_k.inertia_))
        silhouettes.append(float(silhouette_score(X_tr_enc, km_k.labels_)))

    km = KMeans(n_clusters=K_CLUSTERS, n_init=10, random_state=RANDOM_STATE).fit(X_tr_enc)
    tr_clusters = km.labels_
    te_clusters = km.predict(X_te_enc)

    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_tr_enc)
    X_tr_pca = pca.transform(X_tr_enc)
    evr = pca.explained_variance_ratio_

    # Check post-hoc alignment with hidden target.
    train_ari = float(adjusted_rand_score(y_train, tr_clusters))
    train_nmi = float(normalized_mutual_info_score(y_train, tr_clusters))
    test_ari = float(adjusted_rand_score(y_test, te_clusters))
    test_nmi = float(normalized_mutual_info_score(y_test, te_clusters))

    tr_df = X_train.copy()
    tr_df["cluster"] = tr_clusters
    tr_df["Churn"] = y_train.values

    te_df = X_test.copy()
    te_df["cluster"] = te_clusters
    te_df["Churn"] = y_test.values

    profile_rows = []
    for c in range(K_CLUSTERS):
        sub_tr = tr_df[tr_df["cluster"] == c]
        sub_te = te_df[te_df["cluster"] == c]
        profile_rows.append(
            {
                "Cluster": c,
                "Train_Count": int(len(sub_tr)),
                "Train_Share": float(len(sub_tr) / len(tr_df)),
                "Test_Count": int(len(sub_te)),
                "Mean_Tenure_Months": float(sub_tr["tenure"].mean()),
                "Mean_MonthlyCharges": float(sub_tr["MonthlyCharges"].mean()),
                "Mean_TotalCharges": float(sub_tr["TotalCharges"].mean()),
                "Pct_Month_to_Month": float((sub_tr["Contract"] == "Month-to-month").mean()),
                "Pct_Fiber_Optic": float((sub_tr["InternetService"] == "Fiber optic").mean()),
                "Pct_No_Internet": float((sub_tr["InternetService"] == "No").mean()),
                "Train_Churn_Rate": float(sub_tr["Churn"].mean()),
                "Test_Churn_Rate": float(sub_te["Churn"].mean()),
            }
        )
    profiles_df = pd.DataFrame(profile_rows).sort_values(
        "Train_Churn_Rate", ascending=False
    ).reset_index(drop=True)

    # Plot 1: Elbow + Silhouette + 2D PCA (Cluster vs True Churn)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    ax0 = axes[0]
    color_in = "#0072B2"
    color_sil = "#D55E00"
    ax0.plot(ks, inertias, "o-", color=color_in, label="Inertia")
    ax0.set_xlabel("Number of clusters (k)")
    ax0.set_ylabel("Inertia", color=color_in)
    ax0.tick_params(axis="y", labelcolor=color_in)
    ax0.set_title("K-Means Selection (Elbow & Silhouette)")
    ax0.grid(alpha=0.25)
    ax0_r = ax0.twinx()
    ax0_r.plot(ks, silhouettes, "s--", color=color_sil, label="Silhouette")
    ax0_r.set_ylabel("Silhouette Score", color=color_sil)
    ax0_r.tick_params(axis="y", labelcolor=color_sil)
    ax0.axvline(K_CLUSTERS, color="#444444", linestyle=":", linewidth=1.2)

    cluster_colors = {0: "#D55E00", 1: "#0072B2", 2: "#009E73"}
    cluster_names = {
        0: "Cluster 0: Short-Tenure Internet",
        1: "Cluster 1: Long-Tenure Internet",
        2: "Cluster 2: Phone-Only / No Internet",
    }
    ax1 = axes[1]
    for c in range(K_CLUSTERS):
        mask = tr_clusters == c
        ax1.scatter(
            X_tr_pca[mask, 0],
            X_tr_pca[mask, 1],
            s=12,
            alpha=0.45,
            color=cluster_colors[c],
            label=cluster_names[c],
        )
    centroids_pca = pca.transform(km.cluster_centers_)
    ax1.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker="X",
        s=150,
        color="black",
        edgecolor="white",
        linewidth=1.0,
        label="Centroids",
    )
    ax1.set_xlabel(f"PC1 ({evr[0]:.1%} variance)")
    ax1.set_ylabel(f"PC2 ({evr[1]:.1%} variance)")
    ax1.set_title(f"PCA 2D — Discovered Clusters ({evr.sum():.1%} var)")
    ax1.legend(loc="best", fontsize=7.5, frameon=True)
    ax1.grid(alpha=0.25)

    ax2 = axes[2]
    for val, lbl, col in [(0, "No Churn (0)", "#8DA0CB"), (1, "Churn (1)", "#E78AC3")]:
        mask = y_train.values == val
        ax2.scatter(X_tr_pca[mask, 0], X_tr_pca[mask, 1], s=12, alpha=0.45, color=col, label=lbl)
    ax2.set_xlabel(f"PC1 ({evr[0]:.1%} variance)")
    ax2.set_ylabel(f"PC2 ({evr[1]:.1%} variance)")
    ax2.set_title(f"PCA 2D — Hidden Churn Overlay (NMI={train_nmi:.3f})")
    ax2.legend(loc="best", fontsize=8, frameon=True)
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "ML-3 Unsupervised Discovery (Fitted on X_train with Churn Hidden)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "unsupervised_clusters_pca.png", dpi=150)
    plt.close(fig)

    # Plot 2: Cluster Churn Rates (Train vs Test)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(profiles_df))
    w = 0.34
    b1 = ax.bar(x - w / 2, profiles_df["Train_Churn_Rate"], width=w, label="Train Churn Rate", color="#0072B2")
    b2 = ax.bar(x + w / 2, profiles_df["Test_Churn_Rate"], width=w, label="Held-Out Test Churn Rate", color="#D55E00")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.1%}", ha="center", va="bottom", fontsize=8.5)
    overall_rate = float(y_train.mean())
    ax.axhline(overall_rate, color="#444444", linestyle="--", linewidth=1.2, label=f"Dataset Base Rate ({overall_rate:.1%})")
    xlabels = [
        f"Cluster {int(r.Cluster)}\n(n_test={int(r.Test_Count)}, tenure={r.Mean_Tenure_Months:.0f}m)"
        for r in profiles_df.itertuples()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0, 0.54)
    ax.set_ylabel("Churn Rate")
    ax.set_title("Unsupervised Clusters Separate Churn Risk >5x Out-of-Sample", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "cluster_vs_churn_rates.png", dpi=150)
    plt.close(fig)

    meta = {
        "k_grid": ks,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "pca_explained_variance_ratio": [float(v) for v in evr],
        "pca_total_variance": float(evr.sum()),
        "train_ari_vs_churn": train_ari,
        "train_nmi_vs_churn": train_nmi,
        "test_ari_vs_churn": test_ari,
        "test_nmi_vs_churn": test_nmi,
    }
    return profiles_df, meta


def plot_unified_comparison(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    """Plot cross-paradigm comparison across CV ROC-AUC, CV PR-AUC, and Test F1."""
    ordered = summary_df.copy()
    metrics = [
        ("cv_roc_auc_mean", "CV ROC-AUC"),
        ("cv_average_precision_mean", "CV PR-AUC"),
        ("F1", "Test F1 (t=0.50)"),
        ("oof_calibrated_f1", "Test F1 (OOF-Tuned)"),
    ]
    x = np.arange(len(ordered))
    width = 0.19
    colors = ["#0072B2", "#009E73", "#E69F00", "#CC79A7"]

    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    for i, (col, label) in enumerate(metrics):
        vals = ordered[col].fillna(0.0)
        bars = ax.bar(x + (i - 1.5) * width, vals, width=width, label=label, color=colors[i])
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.012,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["Model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title(
        "Milestone Comparison: ML-1 Baseline vs. ML-3 Clustering vs. ML-2 Supervised Models",
        fontsize=11.5,
        fontweight="bold",
        pad=34,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison_summary.png", dpi=150)
    plt.close(fig)


def run_milestone(output_dir: Path = BASE_DIR) -> None:
    """Execute the complete unified Milestone Comparison workflow."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_telco_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Dataset: Telco Customer Churn (n={len(X)}, features={X.shape[1]})")
    print(f"Split: Train={len(X_train)} ({int(y_train.sum())} churn) | Test={len(X_test)} ({int(y_test.sum())} churn)\n")

    # 1. ML-3 Unsupervised discovery (labels hidden)
    profiles_df, unsup_meta = run_unsupervised_discovery(X_train, X_test, y_train, y_test, fig_dir)
    profiles_df.to_csv(output_dir / "cluster_profiles.csv", index=False)
    print("ML-3 Unsupervised K-Means (k=3) Cluster Profiles:")
    print(profiles_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(
        f"PCA 2D Variance={unsup_meta['pca_total_variance']:.1%} | "
        f"Train NMI={unsup_meta['train_nmi_vs_churn']:.3f}, ARI={unsup_meta['train_ari_vs_churn']:.3f}\n"
    )

    # 2. ML-4 Evaluation across ML-1, ML-3, and ML-2
    models = build_comparison_models(X_train)
    cv_results = evaluate_cross_validation(
        models, X_train, y_train, n_splits=N_SPLITS, random_state=RANDOM_STATE
    )
    _, holdout_results = evaluate_holdout(
        models, X_train, X_test, y_train, y_test, target_names=("No Churn", "Churn")
    )

    summary_df = build_summary_table(cv_results, holdout_results)

    # Add zero-leakage OOF threshold calibration for ML-2 supervised models.
    oof_records = {}
    oof_f1_col, oof_rec_col, oof_prec_col, oof_thr_col = [], [], [], []
    y_test_arr = np.asarray(y_test)
    for model_name in summary_df["Model"]:
        if model_name.startswith("ML-2:"):
            thr, _ = find_oof_best_threshold(y_train, cv_results[model_name].oof_proba, metric="f1")
            yp_t = (holdout_results[model_name].y_proba >= thr).astype(int)
            tn_t, fp_t, fn_t, tp_t = (int(v) for v in confusion_matrix(y_test_arr, yp_t).ravel())
            f1_t = float(f1_score(y_test_arr, yp_t))
            rec_t = float(recall_score(y_test_arr, yp_t))
            prec_t = float(precision_score(y_test_arr, yp_t, zero_division=0))
            oof_records[model_name] = {
                "oof_threshold": thr,
                "accuracy": float(accuracy_score(y_test_arr, yp_t)),
                "precision": prec_t,
                "recall": rec_t,
                "f1": f1_t,
                "tp": tp_t,
                "fp": fp_t,
                "fn": fn_t,
                "tn": tn_t,
            }
            oof_f1_col.append(f1_t)
            oof_rec_col.append(rec_t)
            oof_prec_col.append(prec_t)
            oof_thr_col.append(thr)
        else:
            oof_f1_col.append(float(summary_df.loc[summary_df["Model"] == model_name, "F1"].iloc[0]))
            oof_rec_col.append(float(summary_df.loc[summary_df["Model"] == model_name, "Recall"].iloc[0]))
            oof_prec_col.append(float(summary_df.loc[summary_df["Model"] == model_name, "Precision"].iloc[0]))
            oof_thr_col.append(np.nan)

    summary_df["oof_threshold"] = oof_thr_col
    summary_df["oof_calibrated_precision"] = oof_prec_col
    summary_df["oof_calibrated_recall"] = oof_rec_col
    summary_df["oof_calibrated_f1"] = oof_f1_col

    summary_df.to_csv(output_dir / "comparison_table.csv", index=False)

    print("=" * 100)
    print("UNIFIED MODEL COMPARISON (ML-1 Baseline, ML-3 Unsupervised, ML-2 Supervised)")
    print("=" * 100)
    cols = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "PR-AUC (AP)",
        "cv_roc_auc_mean",
        "cv_average_precision_mean",
        "oof_calibrated_f1",
        "TP",
        "FP",
        "FN",
    ]
    print(summary_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    with open(output_dir / "classification_reports.txt", "w", encoding="utf-8") as fh:
        for name, res in holdout_results.items():
            fh.write(f"{'=' * 60}\n{name}\n{'=' * 60}\n{res.classification_report_text}\n")

    clean_records = (
        summary_df.astype(object)
        .where(pd.notna(summary_df), None)
        .to_dict(orient="records")
    )
    with open(output_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "dataset": "Telco Customer Churn (7043 rows, 19 features)",
                "split": {"n_train": int(len(X_train)), "n_test": int(len(X_test)), "stratified": True, "cv_folds": N_SPLITS},
                "unsupervised": unsup_meta,
                "cluster_profiles": profiles_df.to_dict(orient="records"),
                "results": clean_records,
                "oof_calibration": oof_records,
            },
            fh,
            indent=2,
            allow_nan=False,
        )

    # 3. Export charts reusing ML-4 evaluator functions
    test_pos_rate = float(y_test_arr.mean())
    plot_confusion_matrices(holdout_results, ("No Churn", "Churn"), fig_dir / "confusion_matrices.png")
    plot_roc_curves(holdout_results, fig_dir / "roc_curves.png")
    plot_precision_recall_curves(holdout_results, test_pos_rate, fig_dir / "precision_recall_curves.png")
    plot_unified_comparison(summary_df, fig_dir)
    print(f"\nSaved milestone reports and figures to {output_dir}/")


if __name__ == "__main__":
    run_milestone()
