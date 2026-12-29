# Model Evaluation Toolkit & Imbalanced Classification Analysis

A reusable, zero-leakage classification evaluation toolkit ([`evaluator.py`](evaluator.py)) applied to a severe class-imbalance benchmark (**4.79% positive / 95.21% negative**) and verified on the real-world **Telco Customer Churn** dataset (**26.54% positive**).

The core focus is demonstrating **why headline accuracy fails under class imbalance**, how **stratified k-fold cross-validation (`mean ± std`)** exposes variance hidden by single splits, how **confusion matrices**, **ROC-AUC**, and **Precision-Recall (PR) curves** capture complementary behaviors, and how to make a defensible **production deployment decision**.

---

## 1. Dataset & Experimental Setup

### Primary Benchmark: Imbalanced Fraud-Screening (`n = 10,000`, 4.79% Positive)
Generated deterministically via `sklearn.datasets.make_classification` (`random_state=42`, `weights=[0.96, 0.04]`, `flip_y=0.015`, `class_sep=0.85`, 20 continuous features with 6 informative and 4 redundant correlated features) to model realistic class overlap and severe skew without external network dependencies.

| Property | Value |
|---|---|
| **Total Samples** | 10,000 (Train: 8,000, Test: 2,000 — stratified 80/20 split) |
| **Class Balance** | Legitimate (`0`): **95.21%** (9,521) \| Fraud (`1`): **4.79%** (479) |
| **Test Set Support** | Legitimate: 1,904 \| Fraud: 96 |
| **Cross-Validation** | 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on training split |
| **Leakage Prevention** | Scaling/encoding inside `Pipeline`; OOF threshold tuning strictly on `X_train` |

### Models Evaluated
1. **Dummy (`Most Frequent`)** — always predicts `0` (Legitimate); demonstrates the 95%+ accuracy trap.
2. **Logistic Regression** — linear baseline with `StandardScaler` inside each CV fold.
3. **Logistic Regression (`Balanced`)** — identical linear model with `class_weight="balanced"` to examine inverse-frequency error weighting.
4. **Random Forest** — bagging ensemble (`n_estimators=150`, `max_depth=12`).
5. **HistGradientBoosting** — gradient-boosted decision trees (`max_iter=150`, `learning_rate=0.08`, `max_depth=5`).

---

## 2. Why Accuracy Alone Is Misleading (The 95.2% Accuracy Paradox)

Predicting **"no fraud ever"** (`Dummy (Most Frequent)`) scores **95.20% accuracy** on the held-out test set (`0.9521 ± 0.0003` in 5-fold CV) while catching **0 out of 96 fraud cases** (`Recall = 0.000`, `F1 = 0.000`, `PR-AUC = 0.048`).

Even **unadjusted Logistic Regression** looks impressive by accuracy alone (**95.95%**, beating the Dummy baseline by only `+0.75%`), yet its Recall is just **17.71%** — it lets **79 of 96 fraudulent transactions** slip through undetected. Conversely, adding `class_weight="balanced"` drops accuracy sharply to **74.70%** while more than tripling Recall to **58.33%**, proving that accuracy tracks majority-class volume rather than minority-class utility.

![The Accuracy Paradox](figures/accuracy_paradox.png)

---

## 3. Stratified k-Fold Cross-Validation (`mean ± std`)

Running a single 80/20 split can mislead model selection when the minority class has fewer than 100 validation positives. All models were evaluated with 5-fold `StratifiedKFold` on the 8,000-row training split (~76–77 fraud positives per validation fold):

| Model | CV Accuracy | CV Precision | CV Recall | **CV F1** | CV ROC-AUC | **CV PR-AUC (AP)** |
|---|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | 0.9736 ± 0.0028 | 0.9571 ± 0.0271 | 0.4700 ± 0.0519 | **0.6289 ± 0.0502** | 0.8753 ± 0.0402 | **0.6993 ± 0.0609** |
| Random Forest | 0.9688 ± 0.0019 | **0.9665 ± 0.0306** | 0.3603 ± 0.0435 | 0.5231 ± 0.0450 | **0.8775 ± 0.0266** | 0.6557 ± 0.0397 |
| Logistic Regression | 0.9602 ± 0.0022 | 0.8965 ± 0.0611 | 0.1908 ± 0.0315 | 0.3140 ± 0.0460 | 0.7947 ± 0.0394 | 0.4081 ± 0.0372 |
| Logistic Regression (Balanced) | 0.7650 ± 0.0125 | 0.1311 ± 0.0059 | **0.6944 ± 0.0498** | 0.2205 ± 0.0098 | 0.7972 ± 0.0368 | 0.3925 ± 0.0232 |
| Dummy (Most Frequent) | 0.9521 ± 0.0003 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0479 ± 0.0003 |

**Why single splits mislead:** Inspecting individual folds in [`cv_fold_details.csv`](cv_fold_details.csv) shows `HistGradientBoosting` varies from **0.5556 F1** (Fold 3) to **0.6897 F1** (Fold 2) — a 13.4-point swing — and from **0.8285 ROC-AUC** (Fold 1) to **0.9312 ROC-AUC** (Fold 5). Reporting `mean ± std` exposes both the expected performance and its fold-to-fold stability.

![5-Fold Stratified CV Scores](figures/cv_fold_scores.png)

---

## 4. Held-Out Test Set Confusion Matrices

Evaluated on the unseen 2,000-sample test set (`1,904` Legitimate, `96` Fraud):

| Model | TN | FP (False Alarms) | FN (Missed Fraud) | TP (Caught Fraud) | Accuracy | Precision | Recall | **F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | 1,900 | 4 | **52** | **44** | **0.9720** | 0.9167 | 0.4583 | **0.6111** |
| Random Forest | 1,902 | **2** | 63 | 33 | 0.9675 | **0.9429** | 0.3438 | 0.5038 |
| Logistic Regression | 1,902 | 2 | 79 | 17 | 0.9595 | 0.8947 | 0.1771 | 0.2957 |
| Logistic Regression (Balanced) | 1,438 | 466 | 40 | 56 | 0.7470 | 0.1073 | **0.5833** | 0.1812 |
| Dummy (Most Frequent) | 1,904 | 0 | 96 | 0 | 0.9520 | 0.0000 | 0.0000 | 0.0000 |

Look closely at the error trade-offs invisible to accuracy:
- `Logistic Regression (Balanced)` catches 56 frauds (`FN = 40`) but generates **466 false alarms** — nearly **9 false alerts for every true fraud** (`Precision = 10.73%`), creating massive customer/analyst friction.
- `HistGradientBoosting` catches **33% more fraud than Random Forest** (`44` vs `33` true positives) while adding only **2 extra false positives** (`4` vs `2` out of 1,904 legitimate transactions).

![Confusion Matrices](figures/confusion_matrices.png)

---

## 5. ROC Curves vs. Precision-Recall Curves (And When Each Is Informative)

| Model | Test ROC-AUC | Test PR-AUC (AP) |
|---|---:|---:|
| **HistGradientBoosting** | 0.8450 | **0.6663** |
| Random Forest | **0.8561** | 0.6442 |
| Logistic Regression | 0.7273 | 0.3975 |
| Logistic Regression (Balanced) | 0.7371 | 0.3741 |
| Dummy (Most Frequent) | 0.5000 | 0.0480 |

| ROC Curves | Precision-Recall Curves |
|:---:|:---:|
| ![ROC Curves](figures/roc_curves.png) | ![Precision-Recall Curves](figures/precision_recall_curves.png) |

### When Precision-Recall Is More Informative Than ROC-AUC
1. **Denominator insensitivity to massive True Negatives:**
   $$\text{FPR} = \frac{FP}{FP + TN} \qquad \text{vs.} \qquad \text{Precision} = \frac{TP}{TP + FP}$$
   When negatives vastly outnumber positives (`1,904` vs `96`), adding 100 false positives increases $\text{FPR}$ by only $\approx 0.05$, so ROC curves stay crowded near the top-left corner and can appear optimistic (`0.73–0.86` even for weak minority precision). Precision ignores $TN$ entirely, so those same 100 false positives immediately crush Precision if $TP$ is small.
2. **Baseline shift reflects actual class rarity:**
   A random classifier always scores **0.500 ROC-AUC** regardless of imbalance. On a Precision-Recall curve, the no-skill baseline is the **positive class prevalence (`0.048`)** — directly showing how many times above random base rate a model operates.
3. **Empirical disagreement in our benchmark:**
   On the held-out test set, **Random Forest** achieves a slightly higher **ROC-AUC (`0.8561` vs `0.8450`)** because its curve edges higher at high false-positive rates (`FPR > 0.60`, corresponding to >1,100 false alarms — completely unusable in fraud screening). Meanwhile, **HistGradientBoosting** dominates the **high-precision PR region (`Recall 0.20–0.65`)** and wins **PR-AUC (`0.6663` vs `0.6442`)** as well as 5-fold CV PR-AUC (**`0.6993 ± 0.0609` vs `0.6557 ± 0.0397`**).

---

## 6. Out-of-Fold Threshold Calibration

Default `predict()` uses a `0.50` probability cutoff derived for balanced priors. Sweeping thresholds strictly on **out-of-fold (OOF) training predictions** (zero test leakage) selects `t = 0.23` for `HistGradientBoosting`:

| Operating Point | Threshold | Accuracy | Precision | Recall | **F1** | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default cutoff | `0.50` | 0.9720 | **0.9167** | 0.4583 | 0.6111 | 44 | **4** | 52 | 1,900 |
| **OOF-tuned cutoff** | `0.23` | **0.9730** | 0.8387 | **0.5417** | **0.6582** | **52** | 10 | **44** | 1,894 |

Lowering the cutoff from `0.50` to `0.23` catches **8 additional fraud cases (+18.2% more fraud detected)** at a cost of just **6 extra false positives** across 1,904 legitimate transactions (FPR rising from `0.21%` to `0.53%`), improving test F1 from `0.6111` to `0.6582`.

![Threshold Sensitivity Analysis](figures/threshold_tradeoff.png)

---

## 7. Production Deployment Recommendation

**Model to Ship: `HistGradientBoosting` (with OOF-tuned threshold `t = 0.23`, or two-tier routing `0.23` review / `0.50` auto-block)**

1. **Strongest Minority Detection & Ranking in the Actionable Region:** Leads in test F1 (**0.6111** at `0.50`, **0.6582** at `0.23`), test PR-AUC (**0.6663**), and 5-fold CV F1 (**0.6289 ± 0.0502**) and PR-AUC (**0.6993 ± 0.0609**).
2. **Why NOT `Random Forest` despite higher test ROC-AUC (`0.8561`):** Its ROC advantage comes from high-FPR tail rankings (`FPR > 0.60`), while at practical thresholds it misses **63/96** frauds (`Recall = 34.4%`, `F1 = 0.5038`), losing 11–19 fraud catches compared to HistGradientBoosting.
3. **Why NOT `Logistic Regression` (Default or Balanced):** The non-linear multi-cluster structure (`n_clusters_per_class=2`) breaks linear separability (`PR-AUC ≈ 0.37–0.40`). Default LR misses **82.3%** of frauds (`Recall = 17.7%`), while `class_weight="balanced"` triggers **466 false positives** (`Precision = 10.7%`), overwhelming review queues.
4. **Why NOT `Dummy`:** Useful strictly as a sanity floor proving 95.2% accuracy carries zero business value.

---

## 8. Real-World Verification: Telco Customer Churn (26.54% Positive)

Running the exact same toolkit via `--dataset telco` validates mixed-type preprocessing (`ColumnTransformer` + `OneHotEncoder` + `StandardScaler`) and contrasts moderate imbalance against severe skew:

| Model | Test Acc | Precision | Recall | Test F1 | Test ROC-AUC | Test PR-AUC | CV F1 (5-fold) |
|---|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.7963 | 0.6399 | 0.5321 | 0.5810 | 0.8374 | **0.6416** | 0.5824 ± 0.0237 |
| Random Forest | 0.8006 | 0.6576 | 0.5187 | 0.5800 | 0.8341 | 0.6412 | 0.5715 ± 0.0291 |
| Logistic Regression | **0.8070** | **0.6604** | 0.5615 | 0.6069 | **0.8422** | 0.6350 | 0.5926 ± 0.0303 |
| Logistic Regression (Balanced) | 0.7388 | 0.5052 | **0.7834** | **0.6143** | 0.8417 | 0.6331 | **0.6296 ± 0.0218** |
| Dummy (Most Frequent) | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.2654 | 0.0000 ± 0.0000 |

Notice the key domain takeaway: on moderately imbalanced **Telco Churn (26.5% positive)**, linear additive signals make `Logistic Regression (Balanced)` the F1 winner (`0.6143` test / `0.6296` CV), whereas under **severe 4.79% imbalance** with non-linear feature interactions, `class_weight="balanced"` floods false positives and `HistGradientBoosting` with OOF threshold tuning dominates.

---

## 9. How to Run & Test

```bash
# Run primary imbalanced fraud-screening evaluation suite
python model-evaluation/pipeline.py --dataset fraud --folds 5

# Verify toolkit on real-world Telco Customer Churn data
python model-evaluation/pipeline.py --dataset telco --folds 5

# Run automated unit tests (6 tests verifying CV parity, zero leakage, CM, thresholds, plots)
python -m unittest discover -s model-evaluation -p "test_*.py" -v
```

### Generated Artifacts
- [`evaluator.py`](evaluator.py) — Reusable evaluation toolkit (`evaluate_cross_validation`, `evaluate_holdout`, `sweep_thresholds`, `find_oof_best_threshold`, plotting functions)
- [`pipeline.py`](pipeline.py) — CLI runner supporting `fraud` and `telco` benchmarks
- [`test_evaluator.py`](test_evaluator.py) — Unit & integration test suite
- [`results_summary.csv`](results_summary.csv), [`cv_fold_details.csv`](cv_fold_details.csv), [`threshold_sweep.csv`](threshold_sweep.csv), [`classification_reports.txt`](classification_reports.txt), [`summary.json`](summary.json)
- [`figures/`](figures/) — 6 PNG visualizations
