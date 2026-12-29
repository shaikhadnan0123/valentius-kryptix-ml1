# Milestone: Unified Model Comparison Report (ML-1 to ML-4)

A structured empirical comparison spanning **ML-1** (data cleaning, preprocessing pipelines, majority baseline), **ML-2** (three distinct supervised classification families), **ML-3** (unsupervised K-Means clustering + PCA segment discovery), and **ML-4** (5-fold stratified CV `mean ± std`, confusion matrices, ROC-AUC, PR-AUC, and out-of-fold threshold calibration) on **one unified dataset**: [`Telco-Customer-Churn.csv`](../data/Telco-Customer-Churn.csv).

---

## 1. Dataset & ML-1 Preprocessing Pipeline

**Dataset:** Telco Customer Churn (`n = 7,043`, 19 features, binary target `Churn`: **26.54% positive** / 73.46% negative).

1. **Data Cleaning:** Dropped `customerID`; converted `TotalCharges` to numeric and imputed 11 blank entries (`tenure = 0` new accounts) with `0.0`.
2. **Stratified Split:** `train_test_split(test_size=0.20, stratify=y, random_state=42)` creates `5,634` training rows (`1,495` churn) and `1,409` held-out test rows (`374` churn).
3. **Zero-Leakage Pipelines:** All encoding (`OneHotEncoder(drop="first")`) and scaling (`StandardScaler` for distance/linear models, `"passthrough"` for tree models) live inside `scikit-learn` `Pipeline` objects fitted strictly on training folds.
4. **ML-1 Sanity Baseline:** `DummyClassifier(strategy="most_frequent")` predicts `No Churn` everywhere, achieving **73.46% accuracy** with **0.000 Recall**, **0.000 F1**, **0.500 ROC-AUC**, and **0.2654 PR-AUC**.

---

## 2. ML-3 Unsupervised Discovery: K-Means + PCA (`Churn` Hidden)

Before looking at labels, K-Means (`n_init=10`) and 2D PCA were fitted purely on `X_train` (`5,634 × 30` preprocessed feature matrix).

- **Choosing $k$:** Evaluating $k \in [2, 7]$ shows the sharpest inertia elbow drop between $k=2$ (`38,187.5`) and $k=3$ (`29,340.9`, a `-8,846.7` reduction), while silhouette stays competitive (`0.261` at $k=3$ vs `0.273` at $k=4$ before dropping to `0.201` at $k=6$).
- **PCA Projection:** PC1 (`36.1%`) and PC2 (`17.3%`) capture **53.4%** of total variance.

### Discovered Customer Segments & Hidden Target Alignment

| Cluster | Segment Profile | Train $n$ | Test $n$ | Mean Tenure | Month-to-Month % | Fiber Optic % | No Internet % | Train Churn | **Test Churn** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | Short-Tenure Internet Users | 2,548 (45.2%) | 678 | 15.1 mo | **85.0%** | 50.6% | 0.0% | **43.4%** | **42.8%** |
| **1** | Long-Tenure Multi-Year Internet | 1,872 (33.2%) | 419 | **57.6 mo** | 27.5% | **63.7%** | 0.0% | 16.1% | 14.1% |
| **2** | Phone-Only / No Internet | 1,214 (21.5%) | 312 | 30.2 mo | 34.8% | 0.0% | **100.0%** | 7.2% | **8.0%** |

**What ML-3 reveals:** Without ever seeing `Churn`, K-Means isolates a **>5× out-of-sample churn gradient** (`42.8%` in Cluster 0 vs `14.1%` in Cluster 1 and `8.0%` in Cluster 2, compared to the `26.5%` global base rate). On the PCA plot below, actual churners concentrate visibly inside Cluster 0 (`NMI = 0.081`, `ARI = 0.016`). However, because unsupervised clustering treats churn-irrelevant features equally with churn drivers, using Cluster 0 directly as a churn predictor (`ML-3: K-Means Segment`) yields high Recall (**77.5%**) at the cost of **388 false positives** (`42.8%` Precision).

| K-Means + PCA Discovery | Cluster Churn Risk Gradient |
|:---:|:---:|
| ![Unsupervised Clusters and PCA](figures/unsupervised_clusters_pca.png) | ![Cluster Churn Rates](figures/cluster_vs_churn_rates.png) |

---

## 3. Unified Comparison Table (ML-1, ML-3, and ML-2 Evaluated via ML-4)

All models were evaluated using [`model-evaluation/evaluator.py`](../model-evaluation/evaluator.py) with 5-fold `StratifiedKFold` CV on `X_train` and single-pass testing on the held-out 1,409-row test set. For ML-2 models, out-of-fold (`OOF`) probability thresholds were also calibrated strictly on `X_train` to maximize F1.

| Approach | Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Test Acc | Test Prec | Test Rec | Test F1 (`t=0.50`) | Test ROC-AUC | Test PR-AUC | **OOF-Tuned F1** (`t_oof`) | Test CM (`TP / FP / FN / TN` at `t=0.50`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **ML-2** | **HistGradientBoosting** | **0.8473 ± 0.0104** | **0.6665 ± 0.0199** | 0.8020 | 0.6578 | 0.5294 | 0.5867 | 0.8415 | 0.6527 | **0.6289** (`0.30`) | `198 / 103 / 176 / 932` |
| **ML-2** | **Random Forest** | 0.8452 ± 0.0108 | 0.6612 ± 0.0222 | 0.8020 | **0.6644** | 0.5134 | 0.5792 | **0.8434** | **0.6589** | 0.6200 (`0.35`) | `192 / 97 / 182 / 938` |
| **ML-2** | **Logistic Regression** | 0.8462 ± 0.0126 | 0.6615 ± 0.0192 | **0.8070** | 0.6604 | 0.5615 | **0.6069** | 0.8422 | 0.6350 | 0.6156 (`0.33`) | `210 / 108 / 164 / 927` |
| **ML-3** | **K-Means (`k=3` Segment)** | 0.7107 ± 0.0112 | 0.3998 ± 0.0092 | 0.6650 | 0.4277 | **0.7754** | 0.5513 | 0.7105 | 0.3996 | 0.5513 (N/A) | `290 / 388 / 84 / 647` |
| **ML-1** | **Dummy (Majority)** | 0.5000 ± 0.0000 | 0.2654 ± 0.0001 | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 | 0.0000 (N/A) | `0 / 0 / 374 / 1035` |

| Confusion Matrices | ROC Curves | Precision-Recall Curves |
|:---:|:---:|:---:|
| ![Confusion Matrices](figures/confusion_matrices.png) | ![ROC Curves](figures/roc_curves.png) | ![Precision-Recall Curves](figures/precision_recall_curves.png) |

![Model Comparison Summary](figures/model_comparison_summary.png)

---

## 4. Analytical Comparison & Final Recommendation

### Cross-Paradigm Takeaways
1. **Supervised Learning vs. Baseline (`ML-2` vs. `ML-1`):** `Dummy` captures 73.46% accuracy while losing 100% of churners (`FN = 374`). All three supervised models lift ROC-AUC by `+0.34` (`~0.842`) and more than double PR-AUC (`0.265 -> 0.635–0.659`).
2. **Supervised vs. Unsupervised (`ML-2` vs. `ML-3`):** `K-Means (k=3)` proves unsupervised feature geometry aligns naturally with churn risk (`42.8%` vs `8.0%` out-of-sample), beating random ranking substantially (`0.711` ROC-AUC). Yet it lags supervised models by `~0.13` ROC-AUC and `~0.25` PR-AUC (`388` false alarms vs `97–108`) because clustering has no objective function down-weighting non-predictive features.
3. **Comparing the Three Supervised Families:**
   - Across 5-fold CV, all three supervised algorithms sit within `0.002` ROC-AUC (`0.845–0.847 ± 0.011`) because Telco Churn's primary drivers (`Contract`, `tenure`, `InternetService`) are largely additive.
   - At the **default `0.50` threshold**, `Logistic Regression` leads F1 (**0.6069**) and accuracy (**0.8070**), while `Random Forest` achieves the highest precision (**66.44%**, `97` FP) and held-out PR-AUC (**0.6589**).
   - Once calibrated via **zero-leakage OOF thresholding**, `HistGradientBoosting` (`t = 0.30`) rises to the highest test **F1 (0.6289)** and catches **289 / 374 churners (77.3% Recall)**, compared to `266` for Random Forest (`t = 0.35`, `F1 = 0.6200`) and `269` for Logistic Regression (`t = 0.33`, `F1 = 0.6156`).

### Production Recommendation
- **Recommended Deployment Model:** **Ship `ML-2: HistGradientBoosting` calibrated at its OOF threshold (`t = 0.30`)** for automated retention scoring, **paired with `ML-3: K-Means (k=3)` segments for campaign targeting** (and `Logistic Regression` coefficients for stakeholder reporting).
- **Why:**
  1. `HistGradientBoosting` achieves the **highest 5-fold CV ROC-AUC (`0.8473`)**, **highest 5-fold CV PR-AUC (`0.6665`)**, **lowest CV AUC variance (`±0.0104`)**, and **highest OOF-calibrated Test F1 (`0.6289`)**.
  2. In telecom retention, a missed churner (`FN`, losing recurring monthly revenue) is far costlier than a retention outreach (`FP`, sending an email/offer). Moving `HistGradientBoosting` from `t = 0.50` to `t = 0.30` saves **91 additional churning customers** (`289` vs `198` TP) at a manageable outreach rate.
  3. **Alternative if strict precision or linear auditability is mandated:** Choose **`Logistic Regression` at `t = 0.50`** (`66.0%` precision, `108` FP, `0.6069` F1) — it trails HGB's CV ROC-AUC by only `0.0011` (`0.8462` vs `0.8473`) while offering instant linear coefficient interpretability.

---

## 5. Reproduction & Verification

```bash
# Run the complete ML-1 / ML-2 / ML-3 / ML-4 milestone pipeline
python model-comparison-report/pipeline.py

# Run automated unit and integration tests
python -m unittest discover -s model-comparison-report -p "test_*.py" -v
```

### Files in This Module
- [`pipeline.py`](pipeline.py) — Unified comparison runner reusing [`../model-evaluation/evaluator.py`](../model-evaluation/evaluator.py)
- [`test_milestone.py`](test_milestone.py) — Automated tests for `KMeansRiskClassifier`, preprocessing, clustering, and plotting
- [`comparison_table.csv`](comparison_table.csv), [`cluster_profiles.csv`](cluster_profiles.csv), [`classification_reports.txt`](classification_reports.txt), [`summary.json`](summary.json)
- [`figures/`](figures/) — 6 PNG figures
