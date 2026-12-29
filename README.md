# Machine Learning Benchmark, Model Evaluation, Milestone Report, Algorithms from Scratch & Unsupervised Learning

A comprehensive machine learning repository containing five empirical studies:
1. **Milestone: Unified Model Comparison Report (ML-1 to ML-4)** — end-to-end comparison of ML-1 baselines, ML-3 unsupervised K-Means + PCA segmentation (`Churn` hidden), and ML-2 supervised algorithms (`Logistic Regression`, `Random Forest`, `HistGradientBoosting`) on **Telco Customer Churn**, evaluated with ML-4's stratified CV, confusion matrices, ROC/PR curves, and OOF threshold calibration.
2. **Model Evaluation Toolkit & Imbalanced Classification Analysis** — reusable `StratifiedKFold` CV (`mean ± std`), confusion matrices, ROC-AUC vs. Precision-Recall curves, accuracy-paradox diagnostics, and out-of-fold threshold calibration on a **4.79% positive** fraud-screening benchmark (plus **Telco Churn** verification).
3. **Supervised Learning Benchmark: Comparative Study of 6 Classification Algorithms** — evaluated on the **Telco Customer Churn** dataset under identical split, preprocessing, and evaluation pipeline conditions.
4. **Linear Regression from Scratch with NumPy** — vectorized implementation of hypothesis, Mean Squared Error (MSE) cost function, and gradient descent on the **California Housing** dataset, mathematically verified against `scikit-learn`.
5. **Unsupervised Learning: K-Means + PCA** — cluster discovery and 2D visualization on the **Wine** dataset (13 chemical features, labels hidden), with k chosen via elbow and silhouette analysis.

---

## Table of Contents
- [Milestone: Unified Model Comparison Report (ML-1 to ML-4)](#milestone-unified-model-comparison-report-ml-1-to-ml-4)
  - [1. Unsupervised Segmentation vs. Target](#1-unsupervised-segmentation-vs-target)
  - [2. Cross-Paradigm Evaluation & Recommendation](#2-cross-paradigm-evaluation--recommendation)
- [Model Evaluation Toolkit & Imbalanced Classification](#model-evaluation-toolkit--imbalanced-classification)
  - [1. Accuracy Paradox & Stratified CV](#1-accuracy-paradox--stratified-cv)
  - [2. Confusion Matrices, ROC-AUC vs. Precision-Recall](#2-confusion-matrices-roc-auc-vs-precision-recall)
  - [3. OOF Threshold Calibration & Deployment Choice](#3-oof-threshold-calibration--deployment-choice)
- [Supervised Learning Benchmark: 6 Classification Algorithms](#supervised-learning-benchmark-6-classification-algorithms)
  - [1. Dataset Overview](#1-dataset-overview)
  - [2. Experimental Setup & Preprocessing](#2-experimental-setup--preprocessing)
  - [3. Benchmark Results & Model Rankings](#3-benchmark-results--model-rankings)
  - [4. Visualizations](#4-visualizations)
  - [5. Analysis & Insights](#5-analysis--insights)
- [Linear Regression from Scratch (NumPy)](#linear-regression-from-scratch-numpy)
  - [1. Mathematical Formulation](#1-mathematical-formulation)
  - [2. Vectorized Gradient Derivation](#2-vectorized-gradient-derivation)
  - [3. Validation against Scikit-Learn](#3-validation-against-scikit-learn)
- [Unsupervised Learning: K-Means + PCA](#unsupervised-learning-k-means--pca)
  - [1. Dataset & Preprocessing](#1-dataset--preprocessing)
  - [2. Choosing k](#2-choosing-k)
  - [3. PCA & Explained Variance](#3-pca--explained-variance)
  - [4. Cluster Interpretation](#4-cluster-interpretation)
- [Repository Structure](#repository-structure)
- [Installation & Reproduction](#installation--reproduction)
- [Future Enhancements](#future-enhancements)

---

## Milestone: Unified Model Comparison Report (ML-1 to ML-4)

A cross-paradigm study on [`data/Telco-Customer-Churn.csv`](data/Telco-Customer-Churn.csv) ($n = 7{,}043$; Train = 5,634, Test = 1,409; 26.54% churn) comparing **ML-1** (preprocessing + Dummy floor), **ML-3** (`K-Means (k=3) + PCA` with `Churn` hidden), and **ML-2** (`Logistic Regression`, `Random Forest`, `HistGradientBoosting`) via the **ML-4** toolkit in [`model-evaluation/evaluator.py`](model-evaluation/evaluator.py). Full report: [`model-comparison-report/README.md`](model-comparison-report/README.md).

### 1. Unsupervised Segmentation vs. Target

Fitting `K-Means (k=3)` and 2D PCA (`53.4%` variance) purely on `X_train` separates three natural segments with a **>5× out-of-sample churn gradient**:
- **Cluster 0** (Short-tenure Internet, `85.0%` month-to-month): **43.4%** train / **42.8%** test churn (`n_test = 678`)
- **Cluster 1** (Long-tenure Internet, `57.6` mo avg tenure): **16.1%** train / **14.1%** test churn (`n_test = 419`)
- **Cluster 2** (Phone-only / No Internet, `100%` no internet): **7.2%** train / **8.0%** test churn (`n_test = 312`)

| K-Means + PCA Discovery | Cluster Churn Gradient |
|:---:|:---:|
| ![Unsupervised Clusters and PCA](model-comparison-report/figures/unsupervised_clusters_pca.png) | ![Cluster Churn Rates](model-comparison-report/figures/cluster_vs_churn_rates.png) |

### 2. Cross-Paradigm Evaluation & Recommendation

| Approach | Model | 5-Fold CV ROC-AUC | 5-Fold CV PR-AUC | Test Acc | Test F1 (`t=0.50`) | Test ROC-AUC | Test PR-AUC | OOF-Tuned F1 (`t_oof`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ML-2** | **HistGradientBoosting** | **0.8473 ± 0.0104** | **0.6665 ± 0.0199** | 0.8020 | 0.5867 | 0.8415 | 0.6527 | **0.6289** (`0.30`) |
| **ML-2** | **Random Forest** | 0.8452 ± 0.0108 | 0.6612 ± 0.0222 | 0.8020 | 0.5792 | **0.8434** | **0.6589** | 0.6200 (`0.35`) |
| **ML-2** | **Logistic Regression** | 0.8462 ± 0.0126 | 0.6615 ± 0.0192 | **0.8070** | **0.6069** | 0.8422 | 0.6350 | 0.6156 (`0.33`) |
| **ML-3** | **K-Means (`k=3` Segment)** | 0.7107 ± 0.0112 | 0.3998 ± 0.0092 | 0.6650 | 0.5513 | 0.7105 | 0.3996 | 0.5513 |
| **ML-1** | **Dummy (Majority)** | 0.5000 ± 0.0000 | 0.2654 ± 0.0001 | 0.7346 | 0.0000 | 0.5000 | 0.2654 | 0.0000 |

| Confusion Matrices | Model Comparison Summary |
|:---:|:---:|
| ![Milestone Confusion Matrices](model-comparison-report/figures/confusion_matrices.png) | ![Model Comparison Summary](model-comparison-report/figures/model_comparison_summary.png) |

**Recommendation:** Ship **`ML-2: HistGradientBoosting` at OOF threshold `t = 0.30`** for retention scoring (highest CV ROC-AUC `0.8473`, CV PR-AUC `0.6665`, and OOF-calibrated Test F1 `0.6289`, catching **289 / 374 = 77.3%** of churners), paired with `K-Means (k=3)` segment profiles for tailored retention playbooks — or `Logistic Regression` (`0.8462` CV AUC, `0.6069` F1 at `t = 0.50`) if linear auditability and lower outreach volume (`108` FP) are prioritized.

---

## Model Evaluation Toolkit & Imbalanced Classification

A dedicated evaluation suite ([`model-evaluation/evaluator.py`](model-evaluation/evaluator.py) and [`model-evaluation/pipeline.py`](model-evaluation/pipeline.py)) demonstrating stratified k-fold cross-validation (`mean ± std`), confusion-matrix error analysis, ROC-AUC vs. Precision-Recall curves, and zero-leakage threshold calibration under severe class imbalance (**4.79% positive / 95.21% negative**, $n = 10{,}000$; Train = 8,000, Test = 2,000). Full report: [`model-evaluation/README.md`](model-evaluation/README.md).

### 1. Accuracy Paradox & Stratified CV

On this 95.21% negative dataset, predicting *"never fraud"* (`Dummy (Most Frequent)`) achieves **95.20% test accuracy** (`0.9521 ± 0.0003` in 5-fold CV) while catching **0 / 96 frauds** (`Recall = 0.000`, `F1 = 0.000`, `PR-AUC = 0.048`). Unadjusted `Logistic Regression` reaches **95.95% accuracy** yet catches only **17 / 96** frauds (`Recall = 17.7%`).

5-fold `StratifiedKFold` cross-validation on the training split reveals both performance and fold-to-fold variance:

| Model | CV Accuracy | CV F1 (Minority) | CV ROC-AUC | CV PR-AUC (AP) | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | 0.9736 ± 0.0028 | **0.6289 ± 0.0502** | 0.8753 ± 0.0402 | **0.6993 ± 0.0609** | **0.6111** | 0.8450 | **0.6663** |
| Random Forest | 0.9688 ± 0.0019 | 0.5231 ± 0.0450 | **0.8775 ± 0.0266** | 0.6557 ± 0.0397 | 0.5038 | **0.8561** | 0.6442 |
| Logistic Regression | 0.9602 ± 0.0022 | 0.3140 ± 0.0460 | 0.7947 ± 0.0394 | 0.4081 ± 0.0372 | 0.2957 | 0.7273 | 0.3975 |
| Logistic Regression (Balanced) | 0.7650 ± 0.0125 | 0.2205 ± 0.0098 | 0.7972 ± 0.0368 | 0.3925 ± 0.0232 | 0.1812 | 0.7371 | 0.3741 |
| Dummy (Most Frequent) | 0.9521 ± 0.0003 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0479 ± 0.0003 | 0.0000 | 0.5000 | 0.0480 |

| The Accuracy Paradox | 5-Fold Stratified CV Stability |
|:---:|:---:|
| ![Accuracy Paradox](model-evaluation/figures/accuracy_paradox.png) | ![5-Fold CV Scores](model-evaluation/figures/cv_fold_scores.png) |

### 2. Confusion Matrices, ROC-AUC vs. Precision-Recall

- **When Precision-Recall is more informative than ROC-AUC:** Because $\text{FPR} = \frac{FP}{FP + TN}$, abundant True Negatives (`1,904`) dilute False Positives in ROC space, whereas $\text{Precision} = \frac{TP}{TP + FP}$ ignores $TN$ entirely and drops its no-skill baseline to the positive prevalence (`0.048`).
- **Empirical disagreement:** On the test set, `Random Forest` edges ahead on **ROC-AUC (`0.8561` vs `0.8450`)** due to ranking gains at unusable high-FPR thresholds (`FPR > 0.60`), while `HistGradientBoosting` wins **PR-AUC (`0.6663` vs `0.6442`)**, **F1 (`0.6111` vs `0.5038`)**, and catches **33% more fraud** (`44` vs `33` TP, with only `4` vs `2` FP). Meanwhile, `Logistic Regression (Balanced)` lifts Recall to `58.3%` (`56` TP) at the cost of **466 false alarms** (`10.7%` precision).

| Confusion Matrices | ROC Curves | Precision-Recall Curves |
|:---:|:---:|:---:|
| ![Confusion Matrices](model-evaluation/figures/confusion_matrices.png) | ![ROC Curves](model-evaluation/figures/roc_curves.png) | ![PR Curves](model-evaluation/figures/precision_recall_curves.png) |

### 3. OOF Threshold Calibration & Deployment Choice

Selecting the probability cutoff strictly from `X_train` out-of-fold predictions (`t = 0.23` vs default `0.50`) boosts `HistGradientBoosting` test **F1 from `0.6111` to `0.6582`** and **Recall from `45.8%` to `54.2%`** (`52` TP, `10` FP, `44` FN, `83.9%` precision).

**Deployment Decision:** Ship **`HistGradientBoosting` with OOF-tuned threshold `t = 0.23`** (optionally tiered at `0.23` review / `0.50` auto-block) — it dominates both PR-AUC and CV F1 while keeping false-alarm friction under `0.53%` FPR. All 6 unit tests in [`model-evaluation/test_evaluator.py`](model-evaluation/test_evaluator.py) pass, and `--dataset telco` verifies the same toolkit on real mixed-type churn data.

![Threshold Trade-off](model-evaluation/figures/threshold_tradeoff.png)

---

## Supervised Learning Benchmark: 6 Classification Algorithms

A comparative study of supervised classification algorithms trained and evaluated on the **Telco Customer Churn** dataset under strictly controlled conditions — identical rows, identical train/test split, shared preprocessing pipelines, and consistent metrics. The goal is not merely optimizing accuracy, but analyzing *which algorithm families suit this domain, and why*.

### 1. Dataset Overview

**Telco Customer Churn** — 7,043 customers of a fictional telecom provider, 19 features, binary target (`Churn`: Yes/No).
Source: IBM sample dataset, widely mirrored on Kaggle. Located at [`data/Telco-Customer-Churn.csv`](data/Telco-Customer-Churn.csv).

| Property | Value |
|---|---|
| **Rows** | 7,043 |
| **Features** | 19 (4 numeric, 15 categorical) |
| **Target** | `Churn` — 26.5% positive, 73.5% negative (imbalanced) |
| **Missing Values** | 11 blank `TotalCharges` (all `tenure = 0`) |
| **Post-Encoding Features** | 30 features |

> **Note on Evaluation:** Predicting "nobody churns" yields 73.5% accuracy while being business-useless. Therefore, models are ranked primarily by **F1 Score on the Churn class**, with ROC-AUC as a threshold-independent secondary measure.

---

### 2. Experimental Setup & Preprocessing

To ensure a fair comparison:
1. **Identical Split:** `train_test_split(test_size=0.20, random_state=42, stratify=y)` produces 5,634 training and 1,409 testing samples.
2. **Data Cleaning:** `customerID` dropped; 11 missing `TotalCharges` values imputed with `0.0` (as `tenure = 0`); target binary encoded (0/1).
3. **Categorical Encoding:** `OneHotEncoder(drop="first", handle_unknown="ignore")` applied uniformly across 15 categorical columns.
4. **Selective Feature Scaling:** `StandardScaler` applied for distance/magnitude-sensitive models (Logistic Regression, KNN, SVM, Naive Bayes). Tree-based models (Decision Tree, Random Forest) receive unscaled numeric features since decision trees are scale-invariant.
5. **Leakage Prevention:** All preprocessing steps operate within `scikit-learn` `Pipeline` instances to prevent data leakage from test set / cross-validation folds.

---

### 3. Benchmark Results & Model Rankings

Models ranked by **F1-Score on the Churn class** (Test set, $n = 1,409$):

| Rank | Model | Accuracy | Precision | Recall | **F1 Score** | ROC-AUC | 5-Fold CV F1 (Train) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **Logistic Regression** | **0.8070** | 0.6604 | 0.5615 | **0.6069** | **0.8422** | 0.593 ± 0.030 |
| 2 | K-Nearest Neighbors ($k=25$) | 0.7871 | 0.6039 | 0.5749 | 0.5890 | 0.8281 | 0.595 ± 0.015 |
| 3 | Random Forest (300 trees) | 0.7942 | 0.6382 | 0.5187 | 0.5723 | 0.8272 | 0.546 ± 0.027 |
| 4 | Naive Bayes (Gaussian) | 0.6558 | 0.4269 | **0.8663** | 0.5719 | 0.8092 | 0.582 ± 0.010 |
| 5 | Support Vector Machine (RBF) | 0.7928 | **0.6496** | 0.4759 | 0.5494 | 0.7928 | 0.570 ± 0.016 |
| 6 | Decision Tree (unpruned) | 0.7260 | 0.4838 | 0.4786 | 0.4812 | 0.6465 | 0.503 ± 0.023 |

- **Full per-class reports:** [`results/classification_reports.txt`](results/classification_reports.txt)
- **Raw CSV data:** [`results/comparison_table.csv`](results/comparison_table.csv)
- **Summary JSON:** [`results/summary.json`](results/summary.json)

---

### 4. Visualizations

| Model Comparison Metrics | F1 Ranking |
|:---:|:---:|
| ![Model Comparison](results/model_comparison.png) | ![F1 Ranking](results/f1_ranking.png) |

| ROC Curves | Confusion Matrices |
|:---:|:---:|
| ![ROC Curves](results/roc_curves.png) | ![Confusion Matrices](results/confusion_matrices.png) |

---

### 5. Analysis & Insights

#### Why Logistic Regression Won
Logistic Regression outperformed more complex non-linear models on this dataset due to three structural features:
- **Additive Linear Signal:** Coefficient analysis indicates independent linear risk factors: `Contract_Two year` (-1.33) and `tenure` (-1.25) decrease churn risk, while `InternetService_Fiber optic` (+1.18), `TotalCharges` (+0.52), and `PaymentMethod_Electronic check` (+0.38) increase risk.
- **Sparse One-Hot Feature Space:** 26 of 30 post-encoding features are binary, making a linear boundary equivalent to a weighted indicator vote.
- **Low Variance Regime:** In a dataset with moderate size (5,634 training rows) and noise, low-variance linear estimators avoid fitting sample noise, achieving the highest ROC-AUC (0.8422).

#### Why Unpruned Decision Tree Overfit
An unpruned Decision Tree suffered severe overfitting:
- Train Accuracy: **99.80%** vs. Test Accuracy: **72.60%**
- Grew to **depth 23 with 1,102 leaf nodes** (~1 leaf per 5 training samples), memorizing noise.
- **Ensemble Improvement:** Ensembling 300 decision trees via **Random Forest** dramatically reduced variance, boosting F1 from **0.4812** to **0.5723** and ROC-AUC from **0.6465** to **0.8272**.

#### Other Algorithms
- **KNN ($k=25$):** Achieved 2nd place (0.5890 F1). In the binary-dominated feature space, Euclidean distance effectively acts as Hamming distance across customer attributes.
- **Naive Bayes:** Achieved highest Recall (**0.8663**), but lowest Precision (**0.4269**). Strongly violated by correlated features (`tenure` vs `TotalCharges` $r = 0.83$), over-counting correlated signals.
- **SVM (RBF):** High Precision (**0.6496**), lower Recall (**0.4759**). Soft-margin penalty ($C=1.0$) on imbalanced data favors majority class predictions unless class weights are adjusted.

---

## Linear Regression from Scratch (NumPy)

This study implements multiple linear regression from scratch using NumPy, without using `sklearn.linear_model.LinearRegression`, to verify the core mathematical mechanics of hypothesis formulation, cost computation, and gradient descent minimization.

Located in notebook: [`linear_regression_scratch.ipynb`](linear_regression_scratch.ipynb).

### 1. Mathematical Formulation

#### Hypothesis Function
For $m$ training examples and $n$ features, the prediction vector $\hat{y}$ is:
$$h_\theta(X) = X \theta = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n$$

#### Mean Squared Error (MSE) Cost Function
Measures average squared error across samples:
$$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right)^2$$

The $\frac{1}{2}$ factor simplifies the derivative during gradient calculation.

---

### 2. Vectorized Gradient Derivation

Taking partial derivatives with respect to each parameter $\theta_j$:
$$\frac{\partial J(\theta)}{\partial \theta_j} = \frac{1}{m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right) x_j^{(i)}$$

Expressing this in matrix vector notation yields:
$$\nabla_\theta J(\theta) = \frac{1}{m} X^T (X \theta - y)$$

#### Parameter Update Rule
Simultaneous update at learning rate $\alpha$:
$$\theta := \theta - \alpha \nabla_\theta J(\theta)$$

---

### 3. Validation against Scikit-Learn

The custom implementation was trained on the **California Housing** dataset (20,640 rows, 8 features, 80/20 train/test split):
- Learning rate $\alpha = 0.1$, Iterations = 1000.
- Cost smoothly decreased from **~2.34 to ~0.26**, demonstrating gradient convergence.
- Learned parameters $(\theta_0, \theta_1, \dots, \theta_n)$ and evaluation metrics ($R^2$, MSE) matched `scikit-learn`'s `LinearRegression` to within $10^{-3}$ precision.

![Cost Convergence](cost_convergence.png)

---

## Unsupervised Learning: K-Means + PCA

An unsupervised pipeline that finds and visualizes structure in the **Wine** dataset *without using the labels*. Full write-up: [`unsupervised-learning/README.md`](unsupervised-learning/README.md). Code: [`unsupervised-learning/pipeline.py`](unsupervised-learning/pipeline.py).

### 1. Dataset & Preprocessing

`sklearn.datasets.load_wine` — 178 wines, 13 numeric chemical features (alcohol, flavanoids, proline, color intensity, etc.). The 3-cultivar `target` was dropped and **never used for fitting**; it was consulted only afterwards as a sanity check. Features are standardized with `StandardScaler` because scales differ enormously (proline ~1000 vs. hue ~1), which would otherwise dominate K-Means' distance calculation.

### 2. Choosing k

K-Means (`n_init=10`, `random_state=42`) was run for k = 2–10:

| k | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 1658.8 | 0.259 |
| **3** | **1277.9** | **0.285** |
| 4 | 1175.4 | 0.260 |
| 5 | 1109.5 | 0.202 |
| 6 | 1046.0 | 0.237 |

![Elbow & Silhouette](unsupervised-learning/figures/elbow_silhouette.png)

**k = 3** has the highest silhouette and the largest inertia drop (k=2→3: −381, then only −103 and −66). The elbow is gentle and the silhouette is modest (0.285), so clusters are meaningful but overlap somewhat.

### 3. PCA & Explained Variance

| Component | Explained Variance Ratio |
|---|---:|
| PC1 | 36.2% |
| PC2 | 19.2% |
| **Total (2D)** | **55.4%** |

The 2D projection retains ~55% of the original variance; the other ~45% is lost, so some visual overlap is a projection artifact.

![PCA Clusters](unsupervised-learning/figures/pca_clusters.png)

### 4. Cluster Interpretation

| Cluster | n | Profile (z-score highlights) |
|---|---:|---|
| 0 | 65 | **Light, low-alcohol, pale wines** — lowest alcohol (−0.93) and color intensity (−0.90), low proline |
| 1 | 51 | **Dark, acidic, low-phenol wines** — highest malic acid (+0.87) and color (+0.94); lowest flavanoids (−1.22) and hue (−1.16) |
| 2 | 62 | **Full-bodied, phenol-rich wines** — highest alcohol (+0.84), proline (+1.13), flavanoids (+0.98) |

PC1 is essentially a *phenolic richness* axis (flavanoids, total phenols, OD280) and PC2 an *intensity* axis (color intensity, alcohol, proline). As a post-hoc check, the clusters match the three real grape cultivars (Adjusted Rand Index = **0.897**), meaning K-Means recovered the cultivar structure from chemistry alone.

**Limitations:** modest silhouette; 2D PCA keeps only 55% of variance; K-Means assumes roughly spherical, similarly-sized clusters.

---

## Repository Structure

```
.
├── model-comparison-report/
│   ├── pipeline.py                   # Unified ML-1/ML-2/ML-3/ML-4 comparison pipeline
│   ├── test_milestone.py             # Automated tests for clustering, loading & plots
│   ├── README.md                     # Milestone comparison report & recommendation
│   ├── comparison_table.csv          # Unified metrics across all 5 approaches
│   ├── cluster_profiles.csv          # Unsupervised segment profiles & churn alignment
│   ├── classification_reports.txt    # Per-class precision, recall & F1 breakdown
│   ├── summary.json                  # Full structured metrics & OOF calibration summary
│   └── figures/                      # 6 milestone visualizations (PCA, clusters, CM, ROC, PR)
├── model-evaluation/
│   ├── evaluator.py                  # Reusable CV, confusion matrix, ROC, PR & threshold toolkit
│   ├── pipeline.py                   # CLI benchmark runner (--dataset fraud / telco)
│   ├── test_evaluator.py             # Unit tests for CV parity, leakage-free OOF, CM & plots
│   ├── README.md                     # Detailed imbalanced evaluation analysis & deployment rationale
│   ├── results_summary.csv           # Combined test + CV metrics table
│   ├── cv_fold_details.csv           # Per-fold stratified CV metrics
│   ├── threshold_sweep.csv           # Threshold sensitivity metrics
│   ├── classification_reports.txt    # Per-class precision, recall & F1 breakdown
│   ├── summary.json                  # Full structured metrics & OOF calibration summary
│   └── figures/
│       ├── accuracy_paradox.png      # Accuracy vs Recall, F1 & PR-AUC comparison
│       ├── cv_fold_scores.png        # 5-fold stratified CV mean ± std & fold scatter
│       ├── confusion_matrices.png    # Held-out test confusion matrices
│       ├── roc_curves.png            # Combined ROC curves
│       ├── precision_recall_curves.png # Combined PR curves with prevalence baseline
│       └── threshold_tradeoff.png    # Precision/Recall/F1 across thresholds
├── data/
│   └── Telco-Customer-Churn.csv      # Dataset (7,043 rows, 19 features)
├── results/
│   ├── comparison_table.csv          # Classification benchmark results (CSV)
│   ├── summary.json                  # Experiment config & metric summary
│   ├── classification_reports.txt    # Per-class precision, recall & F1 breakdown
│   ├── model_comparison.png          # All models across key metrics
│   ├── f1_ranking.png                # F1-score ranking visualization
│   ├── roc_curves.png                # Combined ROC curves plot
│   └── confusion_matrices.png        # 6-panel confusion matrices
├── unsupervised-learning/
│   ├── pipeline.py                   # K-Means + PCA pipeline (Wine dataset)
│   ├── README.md                     # Detailed unsupervised write-up
│   ├── cluster_profiles.csv          # Mean feature values per cluster
│   ├── run_output.txt                # Console output of the run
│   └── figures/
│       ├── elbow_silhouette.png      # Elbow + silhouette analysis
│       └── pca_clusters.png          # PCA scatter colored by cluster
├── main.py                           # Classification pipeline & benchmark script
├── linear_regression_scratch.ipynb   # From-scratch Linear Regression implementation
├── cost_convergence.png              # Gradient descent convergence graph
├── requirements.txt                  # Required Python dependencies
├── .gitignore                        # Git ignore file
└── README.md                         # Project documentation
```

---

## Installation & Reproduction

1. **Clone the repository:**
   ```bash
   git clone https://github.com/shaikhadnan0123/valentius-kryptix-ml1.git
   cd valentius-kryptix-ml1
   ```

2. **Set up environment & dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the Milestone Model Comparison Report & Tests:**
   ```bash
   python model-comparison-report/pipeline.py
   python -m unittest discover -s model-comparison-report -p "test_*.py" -v
   ```
   *Comparison tables, cluster profiles, and 6 charts are saved to `model-comparison-report/`.*

4. **Run the Model Evaluation Toolkit & Unit Tests:**
   ```bash
   python model-evaluation/pipeline.py --dataset fraud --folds 5
   python model-evaluation/pipeline.py --dataset telco --folds 5
   python -m unittest discover -s model-evaluation -p "test_*.py" -v
   ```
   *Figures and tabular reports are saved to `model-evaluation/`.*

5. **Run the Supervised Classification Benchmark:**
   ```bash
   python main.py
   ```
   *Execution time is < 30 seconds. Output plots and metric summaries will be generated in `results/`.*

6. **Run the From-Scratch Linear Regression Notebook:**
   ```bash
   jupyter notebook linear_regression_scratch.ipynb
   ```

7. **Run the Unsupervised Learning Pipeline:**
   ```bash
   python unsupervised-learning/pipeline.py
   ```
   *Figures are written to `unsupervised-learning/figures/` (created automatically).*

---

## Future Enhancements

- Incorporate `class_weight="balanced"` and custom decision threshold tuning for imbalanced classification.
- Hyperparameter tuning (`GridSearchCV`) for SVM ($C, \gamma$), Decision Tree depth/pruning, and KNN $k$.
- Benchmark Gradient Boosting models (`XGBoost`, `LightGBM`, `CatBoost`).
- Introduce cost-sensitive matrix evaluation to weigh False Negatives (lost churners) against False Positives (retention discounts).
- Compare K-Means against Gaussian Mixture Models and hierarchical clustering, and try t-SNE/UMAP for non-linear visualization.