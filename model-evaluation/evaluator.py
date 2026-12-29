"""Reusable binary classification model evaluation toolkit.

Provides stratified k-fold cross-validation with per-fold tracking and zero-leakage
out-of-fold probability collection, held-out test-set evaluation, confusion-matrix
reporting, ROC and Precision-Recall curve generation, accuracy-paradox diagnostics,
and out-of-fold decision-threshold analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

CV_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
)


@dataclass
class CVResult:
    """Cross-validation metrics and out-of-fold probabilities for one model."""

    model_name: str
    n_splits: int
    fold_scores: dict[str, np.ndarray]
    oof_proba: np.ndarray
    fold_pos_rates: list[float] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        """Return mean and standard deviation across folds for all tracked metrics."""
        row: dict[str, Any] = {"Model": self.model_name, "Folds": self.n_splits}
        for metric in CV_METRICS:
            vals = self.fold_scores[metric]
            row[f"cv_{metric}_mean"] = float(np.mean(vals))
            row[f"cv_{metric}_std"] = float(np.std(vals))
        return row


@dataclass
class HoldoutResult:
    """Held-out test-set evaluation outputs for one fitted model."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    average_precision: float
    cm: np.ndarray
    tn: int
    fp: int
    fn: int
    tp: int
    fpr: np.ndarray
    tpr: np.ndarray
    roc_thresholds: np.ndarray
    pr_precision: np.ndarray
    pr_recall: np.ndarray
    pr_thresholds: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray
    classification_report_text: str

    def summary_dict(self) -> dict[str, Any]:
        """Return flat scalar metrics for summary tables and JSON exports."""
        return {
            "Model": self.model_name,
            "Accuracy": self.accuracy,
            "Precision": self.precision,
            "Recall": self.recall,
            "F1": self.f1,
            "ROC-AUC": self.roc_auc,
            "PR-AUC (AP)": self.average_precision,
            "TN": self.tn,
            "FP": self.fp,
            "FN": self.fn,
            "TP": self.tp,
        }


def _slice_rows(data: Any, indices: np.ndarray) -> Any:
    """Index DataFrame, Series, or NumPy array consistently by integer position."""
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    return data[indices]


def _predict_positive_proba(estimator: BaseEstimator, X: Any) -> np.ndarray:
    """Extract positive-class scores via predict_proba or sigmoid(decision_function)."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        raw = np.asarray(estimator.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
    raise AttributeError(
        f"{type(estimator).__name__} implements neither predict_proba nor decision_function."
    )


def _compute_binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> dict[str, float]:
    """Compute core classification and ranking metrics for binary targets."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
    }


def evaluate_cross_validation(
    models: Mapping[str, BaseEstimator],
    X_train: Any,
    y_train: Any,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, CVResult]:
    """Run Stratified k-fold cross-validation on training data only.

    Fits a fresh clone of each estimator/pipeline inside each training fold so all
    preprocessing (scaling, encoding, imputation) stays strictly isolated from the
    validation fold, and collects out-of-fold probabilities in the same pass.
    """
    y_arr = np.asarray(y_train)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(cv.split(X_train, y_arr))

    results: dict[str, CVResult] = {}
    for name, model in models.items():
        fold_scores: dict[str, list[float]] = {m: [] for m in CV_METRICS}
        oof_proba = np.zeros(len(y_arr), dtype=float)
        fold_pos_rates: list[float] = []

        for train_idx, val_idx in splits:
            X_tr = _slice_rows(X_train, train_idx)
            y_tr = y_arr[train_idx]
            X_va = _slice_rows(X_train, val_idx)
            y_va = y_arr[val_idx]

            fold_model = clone(model)
            fold_model.fit(X_tr, y_tr)

            y_pred = fold_model.predict(X_va)
            y_proba = _predict_positive_proba(fold_model, X_va)
            oof_proba[val_idx] = y_proba
            fold_pos_rates.append(float(np.mean(y_va)))

            scores = _compute_binary_metrics(y_va, y_pred, y_proba)
            for metric, value in scores.items():
                fold_scores[metric].append(value)

        results[name] = CVResult(
            model_name=name,
            n_splits=n_splits,
            fold_scores={m: np.asarray(v, dtype=float) for m, v in fold_scores.items()},
            oof_proba=oof_proba,
            fold_pos_rates=fold_pos_rates,
        )

    return results


def evaluate_holdout(
    models: Mapping[str, BaseEstimator],
    X_train: Any,
    X_test: Any,
    y_train: Any,
    y_test: Any,
    target_names: tuple[str, str] = ("Negative (0)", "Positive (1)"),
) -> tuple[dict[str, BaseEstimator], dict[str, HoldoutResult]]:
    """Fit each model on full training data and evaluate on the held-out test set."""
    y_tr_arr = np.asarray(y_train)
    y_te_arr = np.asarray(y_test)

    fitted: dict[str, BaseEstimator] = {}
    results: dict[str, HoldoutResult] = {}

    for name, model in models.items():
        est = clone(model)
        est.fit(X_train, y_tr_arr)
        fitted[name] = est

        y_pred = np.asarray(est.predict(X_test))
        y_proba = _predict_positive_proba(est, X_test)

        cm = confusion_matrix(y_te_arr, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        metrics = _compute_binary_metrics(y_te_arr, y_pred, y_proba)

        fpr, tpr, roc_thr = roc_curve(y_te_arr, y_proba)
        pr_prec, pr_rec, pr_thr = precision_recall_curve(y_te_arr, y_proba)
        report = classification_report(
            y_te_arr, y_pred, target_names=list(target_names), zero_division=0
        )

        results[name] = HoldoutResult(
            model_name=name,
            accuracy=metrics["accuracy"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1=metrics["f1"],
            roc_auc=metrics["roc_auc"],
            average_precision=metrics["average_precision"],
            cm=cm,
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            fpr=fpr,
            tpr=tpr,
            roc_thresholds=roc_thr,
            pr_precision=pr_prec,
            pr_recall=pr_rec,
            pr_thresholds=pr_thr,
            y_pred=y_pred,
            y_proba=y_proba,
            classification_report_text=report,
        )

    return fitted, results


def sweep_thresholds(
    y_true: Any,
    y_proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate classification metrics across candidate probability thresholds."""
    y_arr = np.asarray(y_true)
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 19), 4)

    rows = []
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        tn, fp, fn, tp = (
            int(v) for v in confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        )
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        rows.append(
            {
                "threshold": float(thr),
                "accuracy": float(accuracy_score(y_arr, y_pred)),
                "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
                "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
                "specificity": float(specificity),
                "predicted_positives": int(tp + fp),
                "alert_rate": float((tp + fp) / len(y_arr)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return pd.DataFrame(rows)


def find_oof_best_threshold(
    y_train: Any,
    oof_proba: np.ndarray,
    metric: str = "f1",
    thresholds: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Select the decision threshold maximizing a target metric on OOF training predictions."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 91), 4)
    table = sweep_thresholds(y_train, oof_proba, thresholds=thresholds)
    best_idx = int(table[metric].idxmax())
    return float(table.loc[best_idx, "threshold"]), table


def build_summary_table(
    cv_results: Mapping[str, CVResult],
    holdout_results: Mapping[str, HoldoutResult],
) -> pd.DataFrame:
    """Combine CV mean/std and holdout test metrics into a single comparison table."""
    cv_df = pd.DataFrame([res.summary_dict() for res in cv_results.values()])
    ho_df = pd.DataFrame([res.summary_dict() for res in holdout_results.values()])
    merged = ho_df.merge(cv_df, on="Model", how="left")
    return merged.sort_values("PR-AUC (AP)", ascending=False).reset_index(drop=True)


def build_fold_details_table(cv_results: Mapping[str, CVResult]) -> pd.DataFrame:
    """Return one row per (model, fold) with all metric values for reproducibility."""
    rows = []
    for name, res in cv_results.items():
        for fold_idx in range(res.n_splits):
            row: dict[str, Any] = {
                "Model": name,
                "Fold": fold_idx + 1,
                "Val_Positive_Rate": res.fold_pos_rates[fold_idx],
            }
            for metric in CV_METRICS:
                row[metric] = float(res.fold_scores[metric][fold_idx])
            rows.append(row)
    return pd.DataFrame(rows)


def _model_palette(model_names: list[str]) -> dict[str, str]:
    """Assign consistent, colorblind-friendly colors per model across all charts."""
    colors = ["#7F7F7F", "#D55E00", "#E69F00", "#0072B2", "#009E73", "#CC79A7"]
    mapping: dict[str, str] = {}
    non_dummy_idx = 1
    for name in model_names:
        if "Dummy" in name:
            mapping[name] = colors[0]
        else:
            mapping[name] = colors[min(non_dummy_idx, len(colors) - 1)]
            non_dummy_idx += 1
    return mapping


def plot_accuracy_paradox(
    holdout_results: Mapping[str, HoldoutResult],
    positive_rate: float,
    output_path: Path,
) -> None:
    """Plot why headline accuracy misleads vs Recall, F1, and PR-AUC under imbalance."""
    df = pd.DataFrame([res.summary_dict() for res in holdout_results.values()])
    metrics = ["Accuracy", "Recall", "F1", "PR-AUC (AP)"]
    x = np.arange(len(df))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 5.5))
    palette = ["#B0B7C3", "#E69F00", "#0072B2", "#009E73"]
    for idx, metric in enumerate(metrics):
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, df[metric], width=width, label=metric, color=palette[idx])
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.axhline(
        1.0 - positive_rate,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        label=f"Majority baseline accuracy ({1.0 - positive_rate:.1%})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Score")
    ax.set_title(
        "The Accuracy Paradox: High Accuracy Masks Zero Minority Detection",
        fontsize=12,
        fontweight="bold",
        pad=38,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        fontsize=8.5,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cv_scores(
    cv_results: Mapping[str, CVResult],
    output_path: Path,
) -> None:
    """Plot stratified k-fold mean +/- std and per-fold scatter for core metrics."""
    metrics_to_plot = [
        ("accuracy", "Accuracy"),
        ("f1", "F1 Score (Minority)"),
        ("roc_auc", "ROC-AUC"),
        ("average_precision", "PR-AUC (Average Precision)"),
    ]
    model_names = list(cv_results.keys())
    palette = _model_palette(model_names)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharey=True)
    y_pos = np.arange(len(model_names))
    rng = np.random.default_rng(42)

    for ax, (key, title) in zip(axes.ravel(), metrics_to_plot):
        for idx, name in enumerate(model_names):
            vals = cv_results[name].fold_scores[key]
            mean_v, std_v = float(np.mean(vals)), float(np.std(vals))
            color = palette[name]
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(vals, np.full_like(vals, idx) + jitter, color=color, alpha=0.45, s=28)
            ax.errorbar(
                mean_v,
                idx,
                xerr=std_v,
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=2,
                capsize=4,
                markersize=7,
            )
            ax.text(
                min(mean_v + std_v + 0.015, 0.99),
                idx + 0.18,
                f"{mean_v:.3f} +/- {std_v:.3f}",
                fontsize=8,
                va="bottom",
                ha="left" if mean_v < 0.72 else "right",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(model_names)
        ax.set_xlim(-0.04, 1.06)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Fold score")
        ax.grid(axis="x", alpha=0.3)

    n_splits = next(iter(cv_results.values())).n_splits
    fig.suptitle(
        f"{n_splits}-Fold Stratified Cross-Validation (Mean +/- 1 SD & Individual Folds)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    holdout_results: Mapping[str, HoldoutResult],
    display_labels: tuple[str, str],
    output_path: Path,
) -> None:
    """Plot held-out test-set confusion matrices for all models."""
    items = list(holdout_results.items())
    n_models = len(items)
    ncols = 3 if n_models > 4 else 2
    nrows = int(np.ceil(n_models / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.1 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (name, res) in zip(axes_flat, items):
        disp = ConfusionMatrixDisplay(confusion_matrix=res.cm, display_labels=list(display_labels))
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(
            f"{name}\nAcc={res.accuracy:.3f} | Prec={res.precision:.3f} | Rec={res.recall:.3f} | F1={res.f1:.3f}",
            fontsize=9.5,
        )
        ax.grid(False)

    for ax in axes_flat[len(items) :]:
        ax.axis("off")

    fig.suptitle("Held-Out Test Set Confusion Matrices", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(
    holdout_results: Mapping[str, HoldoutResult],
    output_path: Path,
) -> None:
    """Plot ROC curves for all models on shared axes."""
    model_names = list(holdout_results.keys())
    palette = _model_palette(model_names)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, res in holdout_results.items():
        linestyle = "--" if "Dummy" in name else "-"
        lw = 1.6 if "Dummy" in name else 2.2
        ax.plot(
            res.fpr,
            res.tpr,
            linestyle=linestyle,
            linewidth=lw,
            color=palette[name],
            label=f"{name} (AUC = {res.roc_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k:", linewidth=1.1, label="Random chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate (FP / [FP + TN])")
    ax.set_ylabel("True Positive Rate / Recall (TP / [TP + FN])")
    ax.set_title("ROC Curves on Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_precision_recall_curves(
    holdout_results: Mapping[str, HoldoutResult],
    positive_rate: float,
    output_path: Path,
) -> None:
    """Plot Precision-Recall curves with iso-F1 contours and prevalence baseline."""
    model_names = list(holdout_results.keys())
    palette = _model_palette(model_names)

    fig, ax = plt.subplots(figsize=(7.5, 6))

    # Subtle iso-F1 reference lines help visualize operating-point trade-offs.
    r_grid = np.linspace(0.05, 0.98, 200)
    for f1_val in (0.2, 0.4, 0.6, 0.8):
        p_curve = (f1_val * r_grid) / (2 * r_grid - f1_val)
        valid = (p_curve >= 0) & (p_curve <= 1) & ((2 * r_grid - f1_val) > 0)
        if np.any(valid):
            ax.plot(r_grid[valid], p_curve[valid], color="#CCCCCC", linestyle=":", linewidth=0.9)
            last_idx = np.where(valid)[0][-1]
            ax.annotate(
                f"F1={f1_val:.1f}",
                xy=(r_grid[last_idx], p_curve[last_idx]),
                ha="right",
                va="bottom",
                fontsize=7.5,
                color="#888888",
            )

    for name, res in holdout_results.items():
        # Constant predictors only emit endpoint sentinels (0, 1) and (1, prevalence);
        # in PR space the true no-skill baseline is the horizontal prevalence line.
        if "Dummy" in name or len(res.pr_recall) <= 2:
            continue
        ax.plot(
            res.pr_recall,
            res.pr_precision,
            linestyle="-",
            linewidth=2.2,
            color=palette[name],
            label=f"{name} (AP = {res.average_precision:.3f})",
        )

    ax.axhline(
        positive_rate,
        color="#444444",
        linestyle="--",
        linewidth=1.3,
        label=f"Dummy / No-skill prevalence baseline (AP = {positive_rate:.3f})",
    )
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall (TP / [TP + FN])")
    ax.set_ylabel("Precision (TP / [TP + FP])")
    ax.set_title("Precision-Recall Curves on Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_threshold_tradeoff(
    sweep_df: pd.DataFrame,
    model_name: str,
    oof_best_threshold: float,
    output_path: Path,
) -> None:
    """Plot Precision, Recall, and F1 as a function of the decision threshold."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(sweep_df["threshold"], sweep_df["precision"], "o-", label="Precision", color="#0072B2")
    ax.plot(sweep_df["threshold"], sweep_df["recall"], "s-", label="Recall", color="#D55E00")
    ax.plot(sweep_df["threshold"], sweep_df["f1"], "^-", label="F1 Score", color="#009E73")
    ax.axvline(0.50, color="#666666", linestyle="--", linewidth=1.2, label="Default threshold (0.50)")
    ax.axvline(
        oof_best_threshold,
        color="#CC79A7",
        linestyle="-.",
        linewidth=1.4,
        label=f"OOF-tuned F1 threshold ({oof_best_threshold:.2f})",
    )

    ax.set_xlabel("Decision Threshold (P[y=1] >= threshold)")
    ax.set_ylabel("Test Score")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Threshold Sensitivity Analysis — {model_name}",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
