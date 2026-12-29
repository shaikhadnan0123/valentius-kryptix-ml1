"""Unit and integration tests for the Milestone Model Comparison pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import (  # noqa: E402
    KMeansRiskClassifier,
    build_comparison_models,
    load_telco_data,
    run_unsupervised_discovery,
)


class MilestonePipelineTestCase(unittest.TestCase):
    """Validate unsupervised cluster isolation, dataset loading, and chart exports."""

    def test_kmeans_risk_classifier_learns_clusters_and_predicts_valid_probs(self) -> None:
        rng = np.random.default_rng(42)
        c0 = rng.normal(loc=-3.0, scale=0.4, size=(60, 4))
        c1 = rng.normal(loc=0.0, scale=0.4, size=(60, 4))
        c2 = rng.normal(loc=3.0, scale=0.4, size=(60, 4))
        X = np.vstack([c0, c1, c2])
        y = np.array([1] * 50 + [0] * 10 + [0] * 55 + [1] * 5 + [0] * 58 + [1] * 2)

        clf = KMeansRiskClassifier(n_clusters=3, random_state=42).fit(X, y)
        probs = clf.predict_proba(X)
        preds = clf.predict(X)

        self.assertEqual(probs.shape, (180, 2))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all((preds == 0) | (preds == 1)))
        # High-risk cluster (c0) should be flagged as 1; low-risk clusters as 0.
        self.assertGreater(float(np.mean(preds[:60])), 0.9)
        self.assertLess(float(np.mean(preds[60:])), 0.1)

    def test_load_telco_data_and_model_registry(self) -> None:
        X, y = load_telco_data()
        self.assertEqual(len(X), 7043)
        self.assertEqual(len(y), 7043)
        self.assertNotIn("customerID", X.columns)
        self.assertFalse(X["TotalCharges"].isna().any())
        self.assertAlmostEqual(float(y.mean()), 0.2654, places=3)

        models = build_comparison_models(X)
        self.assertEqual(len(models), 5)
        self.assertTrue(any(k.startswith("ML-1:") for k in models))
        self.assertTrue(any(k.startswith("ML-3:") for k in models))
        self.assertEqual(sum(1 for k in models if k.startswith("ML-2:")), 3)

    def test_unsupervised_discovery_on_subset_creates_charts(self) -> None:
        X, y = load_telco_data()
        X_sub = X.iloc[:600].copy()
        y_sub = y.iloc[:600].copy()
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sub, y_sub, test_size=0.25, stratify=y_sub, random_state=42
        )

        with tempfile.TemporaryDirectory() as tmp:
            fig_dir = Path(tmp)
            profiles, meta = run_unsupervised_discovery(X_tr, X_te, y_tr, y_te, fig_dir)

            self.assertEqual(len(profiles), 3)
            self.assertEqual(int(profiles["Train_Count"].sum()), len(X_tr))
            self.assertEqual(int(profiles["Test_Count"].sum()), len(X_te))
            self.assertGreater(meta["pca_total_variance"], 0.30)
            self.assertTrue((fig_dir / "unsupervised_clusters_pca.png").exists())
            self.assertTrue((fig_dir / "cluster_vs_churn_rates.png").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
