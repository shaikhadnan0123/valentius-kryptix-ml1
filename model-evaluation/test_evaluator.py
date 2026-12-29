"""Unit and integration tests for the model evaluation toolkit."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


class EvaluatorTestCase(unittest.TestCase):
    """Verify fold stratification, metric correctness, threshold logic, and chart generation."""

    @classmethod
    def setUpClass(cls) -> None:
        X, y = make_classification(
            n_samples=300,
            n_features=10,
            n_informative=4,
            n_redundant=2,
            weights=[0.90, 0.10],
            class_sep=1.0,
            random_state=42,
        )
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        cls.models = {
            "Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=42))]
            ),
        }

    def test_stratified_cv_matches_sklearn_cross_val_score(self) -> None:
        cv_results = evaluate_cross_validation(
            self.models, self.X_train, self.y_train, n_splits=5, random_state=42
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        lr_model = self.models["Logistic Regression"]
        expected_auc = cross_val_score(
            lr_model, self.X_train, self.y_train, cv=cv, scoring="roc_auc"
        )
        expected_f1 = cross_val_score(
            lr_model, self.X_train, self.y_train, cv=cv, scoring="f1"
        )

        lr_cv = cv_results["Logistic Regression"]
        np.testing.assert_allclose(lr_cv.fold_scores["roc_auc"], expected_auc, atol=1e-10)
        np.testing.assert_allclose(lr_cv.fold_scores["f1"], expected_f1, atol=1e-10)

        # Positive rate should stay balanced across every stratified validation fold.
        overall_pos_rate = float(np.mean(self.y_train))
        for fold_rate in lr_cv.fold_pos_rates:
            self.assertAlmostEqual(fold_rate, overall_pos_rate, delta=0.03)

    def test_oof_probabilities_shape_and_bounds(self) -> None:
        cv_results = evaluate_cross_validation(
            self.models, self.X_train, self.y_train, n_splits=4, random_state=7
        )
        oof = cv_results["Logistic Regression"].oof_proba
        self.assertEqual(oof.shape, (len(self.y_train),))
        self.assertTrue(np.all((oof >= 0.0) & (oof <= 1.0)))

    def test_holdout_confusion_matrix_and_dummy_paradox(self) -> None:
        _, holdout = evaluate_holdout(
            self.models,
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
            target_names=("Neg", "Pos"),
        )
        dummy = holdout["Dummy (Most Frequent)"]
        self.assertEqual(dummy.tp, 0)
        self.assertEqual(dummy.fp, 0)
        self.assertEqual(dummy.recall, 0.0)
        self.assertEqual(dummy.f1, 0.0)
        self.assertAlmostEqual(dummy.accuracy, 1.0 - float(np.mean(self.y_test)), places=6)
        self.assertEqual(dummy.tn + dummy.fp + dummy.fn + dummy.tp, len(self.y_test))

        lr = holdout["Logistic Regression"]
        self.assertEqual(lr.tn + lr.fp + lr.fn + lr.tp, len(self.y_test))
        self.assertGreater(lr.roc_auc, 0.70)
        self.assertGreater(lr.average_precision, float(np.mean(self.y_test)))

    def test_threshold_sweep_monotonicity_and_oof_selection(self) -> None:
        cv_results = evaluate_cross_validation(
            self.models, self.X_train, self.y_train, n_splits=4, random_state=42
        )
        oof = cv_results["Logistic Regression"].oof_proba
        best_thr, table = find_oof_best_threshold(self.y_train, oof, metric="f1")
        self.assertGreaterEqual(best_thr, 0.05)
        self.assertLessEqual(best_thr, 0.95)
        self.assertAlmostEqual(float(table["f1"].max()), float(table.loc[table["threshold"] == best_thr, "f1"].iloc[0]))

        sweep = sweep_thresholds(self.y_train, oof)
        # Higher thresholds cannot increase recall or predicted alert volume.
        self.assertTrue(np.all(np.diff(sweep["recall"].to_numpy()) <= 1e-12))
        self.assertTrue(np.all(np.diff(sweep["predicted_positives"].to_numpy()) <= 0))

    def test_mixed_dataframe_pipeline_and_exports(self) -> None:
        df = pd.DataFrame(
            {
                "num_a": np.linspace(0, 10, 120),
                "num_b": np.sin(np.linspace(0, 12, 120)),
                "cat_a": ["red", "blue", "green"] * 40,
            }
        )
        y = pd.Series(([0] * 9 + [1]) * 12)
        X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=42)

        prep = ColumnTransformer(
            [
                ("num", StandardScaler(), ["num_a", "num_b"]),
                ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), ["cat_a"]),
            ]
        )
        models = {
            "Dummy": DummyClassifier(strategy="most_frequent"),
            "LogReg": Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=300, random_state=42))]),
        }

        cv_res = evaluate_cross_validation(models, X_tr, y_tr, n_splits=3, random_state=42)
        _, ho_res = evaluate_holdout(models, X_tr, X_te, y_tr, y_te)
        summary = build_summary_table(cv_res, ho_res)
        folds = build_fold_details_table(cv_res)

        self.assertEqual(len(summary), 2)
        self.assertEqual(len(folds), 6)

    def test_plotting_functions_create_nonempty_pngs(self) -> None:
        cv_res = evaluate_cross_validation(
            self.models, self.X_train, self.y_train, n_splits=4, random_state=42
        )
        _, ho_res = evaluate_holdout(
            self.models, self.X_train, self.X_test, self.y_train, self.y_test
        )
        sweep = sweep_thresholds(self.y_test, ho_res["Logistic Regression"].y_proba)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            paths = [
                tmp_dir / "accuracy_paradox.png",
                tmp_dir / "cv_fold_scores.png",
                tmp_dir / "confusion_matrices.png",
                tmp_dir / "roc_curves.png",
                tmp_dir / "pr_curves.png",
                tmp_dir / "threshold_tradeoff.png",
            ]
            pos_rate = float(np.mean(self.y_test))
            plot_accuracy_paradox(ho_res, pos_rate, paths[0])
            plot_cv_scores(cv_res, paths[1])
            plot_confusion_matrices(ho_res, ("Neg", "Pos"), paths[2])
            plot_roc_curves(ho_res, paths[3])
            plot_precision_recall_curves(ho_res, pos_rate, paths[4])
            plot_threshold_tradeoff(sweep, "Logistic Regression", 0.35, paths[5])

            for p in paths:
                self.assertTrue(p.exists(), f"Missing plot: {p}")
                self.assertGreater(p.stat().st_size, 1000, f"Empty plot: {p}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
