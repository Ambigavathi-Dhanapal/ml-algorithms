# Machine Learning Algorithms — Study & Implementation Tracker

A structured, category-wise portfolio of core ML algorithms built in Python using a consistent **7-step leakage-safe `Pipeline` workflow**—from problem framing and EDA through `joblib` model packaging—paired with visual interview notes.

---

## Repository Structure & Quickstart

```text
ml-algorithms/
├── README.md
└── day-01-supervised-learning/
    ├── 01_linear_regression.ipynb
    ├── 02_regularized_regression.ipynb
    ├── 03_california_housing_regression.ipynb
    ├── 04_logistic_regression.ipynb
    ├── 05_knn.ipynb
    ├── 06_svm.ipynb
    ├── 07_naive_bayes.ipynb
    ├── INTERVIEW_NOTES_Day01.md
    └── images/
```

```bash
pip install numpy pandas scikit-learn matplotlib joblib jupyter
```

---

## Standard ML Workflow (7 Steps per Notebook)

```text
[1. Problem Framing]           --> Task type (Regression / Classification) + Success Metric
         |
         v
[2. Data Ingestion & Prep]     --> Load, check shape/duplicates/nulls, Train/Test Split
         |
         v
[3. EDA & Visuals]             --> Summary stats, distributions, correlations, class balance
         |
         v
[4. Preprocessing & Pipeline]  --> Impute + Encode + Scale inside Pipeline (fit on train only)
         |
         v
[5. Baseline + Model Training] --> Dummy baseline --> Candidate models + Hyperparameter tuning
         |
         v
[6. Evaluation & Error Check]  --> Compare vs. baseline, inspect worst errors / confusion matrix
         |
         v
[7. Model Packaging]           --> Save full Pipeline (joblib), reload & verify on unseen samples
         |
         v  (Beyond Notebooks --> src/ Production Code)
[8. Deployment & Monitoring]   --> FastAPI + Docker + CI/CD + Drift & Decay Monitoring
```

---

## Data Preparation Checklist (Before Modeling)

- **Missing values:** Check with `df.isnull().sum()`. Drop columns with heavy gaps (~30–40%+); impute moderate gaps with mean, median, or group-based values.
- **Duplicates:** Check with `df.duplicated().sum()`, drop them, and `reset_index(drop=True)`.
- **Encoding:** Use `OneHotEncoder` for nominal categories (`ColumnTransformer`); avoid ordinal/label encoding on features where it implies a false ranking.
- **Scaling:** Apply `StandardScaler` ($Z = (X - \mu) / \sigma$) for linear, distance (`k-NN`, `SVM`), neural, and unsupervised (`K-Means`, `PCA`) models.
- **Data leakage:** Split into train and test **first**; fit all transformations on training data only.
- **Pipelines:** Bundle preprocessing and model together in `sklearn.pipeline.Pipeline` for reproducible, leakage-safe workflows.
- **Business context:** Let the problem domain guide every preprocessing and metric choice.

### Feature Engineering (Turning Raw Data into Useful Signals)
- **Date features:** Pull out `day_of_week`, `is_weekend`, `month`, and `hour` from timestamps to capture calendar patterns.
- **Ratios:** Combine columns into meaningful rates—like `discount_%` or `bedrooms_per_room`—instead of relying only on raw totals.
- **RFM Analysis:** Score customers by **R**ecency (how recently they bought), **F**requency (how often), and **M**onetary value (how much they spent) to spot **star / high-value customers**.
- **One-Hot Encoding:** Turn category names (e.g., city, product type) into `0`/`1` binary columns so models don't assume a fake order.
- **Watch out for Data Leakage:** Never include features that only exist *after* the outcome happens (e.g., using `refund_amount` to predict whether an order will be cancelled).

### Handling Class Imbalance (When One Class Is Rare)
- **Why Accuracy lies:** If 99% of orders are normal and 1% are fraud, a model that always guesses "normal" gets 99% accuracy—but catches 0 fraud.
- **Use better metrics:** Look at **Precision** (how many flagged cases were real), **Recall** (how many real cases we caught), and **F1-Score** (balance of both).
- **Split carefully:** Use a stratified split (`train_test_split(..., stratify=y)`) so train and test keep the same class ratio.
- **Resampling & SMOTE:** Use **SMOTE** to generate synthetic minority-class examples (instead of just duplicating rows), or adjust `class_weight="balanced"`.
- **Golden Rule:** Resample **only the training data**—never touch the test data, so evaluation stays honest.

### EDA Visuals Guide (When to Use What Plot)

| Question You Are Asking | Plot to Use | What to Look For |
|---|---|---|
| **What does one numeric column look like?** | **Histogram** (`plt.hist`) | Shape (normal vs. skewed), gaps, or hard caps |
| **Are there outliers or huge scale differences?** | **Box Plot** (`plt.boxplot`) | Extreme points; scale gaps across features |
| **Are my classes balanced?** *(Classification)* | **Bar Chart** (`plt.bar`) | Rare classes / class imbalance |
| **Is there a straight-line trend?** *(Numeric vs. Numeric)* | **Scatter Plot** (`plt.scatter`) | Linear trend vs. curved pattern or noise |
| **Does a feature separate classes?** *(Numeric vs. Category)* | **Overlapping Histograms / Box Plots** | Separated peaks = strong signal; overlap = weak |
| **Which features move together?** *(Many Numerics)* | **Correlation Heatmap** (`plt.imshow(df.corr())`) | Strong target signals and multicollinearity |

---

## 1. Supervised Learning — Regression (Predicting Continuous Values)

| Status | Algorithm | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **Linear Regression** | [`01_linear_regression.ipynb`](day-01-supervised-learning/01_linear_regression.ipynb) | `load_diabetes`, straight-line assumption, MAE vs. RMSE vs. $R^2$, residuals |
| [x] | **Ridge & Lasso Regression** (L2 / L1) | [`02_regularized_regression.ipynb`](day-01-supervised-learning/02_regularized_regression.ipynb) | Bias–variance tradeoff, L1 feature selection vs. L2 shrinkage, `RidgeCV`/`LassoCV` |
| [x] | **California Housing Regression** | [`03_california_housing_regression.ipynb`](day-01-supervised-learning/03_california_housing_regression.ipynb) | Real-world 20k rows, ratio feature engineering (`bedrooms_per_room`), `RidgeCV` |

---

## 2. Supervised Learning — Classification (Predicting Categories)

| Status | Algorithm | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **Logistic Regression** | [`04_logistic_regression.ipynb`](day-01-supervised-learning/04_logistic_regression.ipynb) | Sigmoid, log-loss, precision/recall/F1, ROC-AUC, threshold tuning (`0.5` vs `0.3`) |
| [x] | **k-Nearest Neighbors (k-NN)** | [`05_knn.ipynb`](day-01-supervised-learning/05_knn.ipynb) | Distance metrics, mandatory scaling, choosing `k`, curse of dimensionality |
| [x] | **Support Vector Machine (SVM)** | [`06_svm.ipynb`](day-01-supervised-learning/06_svm.ipynb) | Margin maximization, support vectors, `C` tuning, linear vs. RBF kernel |
| [x] | **Naive Bayes** (`GaussianNB`) | [`07_naive_bayes.ipynb`](day-01-supervised-learning/07_naive_bayes.ipynb) | Bayes' theorem, conditional independence assumption, class priors & probabilities |

> **Day 1 Interview Cheat Sheet:** [`INTERVIEW_NOTES_Day01.md`](day-01-supervised-learning/INTERVIEW_NOTES_Day01.md) (visuals + definitions + rapid-fire Q&A)

---

## 3. Tree-Based Models & Ensembles *(Planned — Day 2 & 3)*

| Status | Algorithm | Planned Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [ ] | **Decision Tree** (CART) | `08_decision_tree.ipynb` | Gini impurity vs. entropy, information gain, overfitting, pruning (`max_depth`) |
| [ ] | **Random Forest** (Bagging) | `09_random_forest.ipynb` | Bootstrap aggregating, feature subsampling, variance reduction, feature importance |
| [ ] | **XGBoost / Gradient Boosting** (+ LightGBM notes) | `10_xgboost_gradient_boosting.ipynb` | Sequential residual learning, learning rate, early stopping, depth-wise vs. leaf-wise, SHAP |

---

## 4. Unsupervised Learning — Clustering & Dimensionality Reduction *(Planned — Day 4)*

| Status | Algorithm | Planned Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [ ] | **K-Means Clustering** | `11_kmeans.ipynb` | Centroids, inertia, Elbow method, Silhouette score, `k-means++`, scaling |
| [ ] | **DBSCAN** | `12_dbscan.ipynb` | Density-based clustering (`eps`, `min_samples`), arbitrary shapes, outlier detection |
| [ ] | **Principal Component Analysis (PCA)** | `13_pca.ipynb` | Variance maximization, eigenvalues/eigenvectors, explained variance ratio, scaling |

---

## 5. Anomaly Detection *(Planned — Day 5)*

| Status | Algorithm | Planned Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [ ] | **Isolation Forest** | `14_isolation_forest.ipynb` | Random feature splits, path length as anomaly score, `contamination`, imbalanced PR-AUC |

---

## 6. Text Retrieval & Neural Foundations *(Planned — Day 5 & 6)*

| Status | Algorithm | Planned Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [ ] | **TF-IDF + Cosine Similarity** | `15_tfidf_cosine_similarity.ipynb` | Sparse text representation, IDF weighting, BM25 intuition, sparse vs. dense RAG retrieval |
| [ ] | **MLP & Autoencoder** | `16_mlp_and_autoencoder.ipynb` | Forward/backpropagation, ReLU, Adam optimizer, reconstruction error for anomaly detection |

---

## Sprint Progress
- [x] **Day 1 (Supervised Learning — 7 Notebooks + Interview Notes):** `01`–`07` + [`INTERVIEW_NOTES_Day01.md`](day-01-supervised-learning/INTERVIEW_NOTES_Day01.md)
- [ ] **Day 2 (Tree-Based Models & Ensembles):** Decision Tree + Random Forest
- [ ] **Day 3 (Boosting):** XGBoost / Gradient Boosting + LightGBM notes
- [ ] **Day 4 (Unsupervised Learning):** K-Means + DBSCAN + PCA
- [ ] **Day 5 (Anomaly Detection & Retrieval):** Isolation Forest + TF-IDF & Cosine Similarity
- [ ] **Day 6 (Neural Foundations & Review):** MLP & Autoencoder + Side-by-side comparison & mock interview
