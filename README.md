# Machine Learning Algorithms — Study & Implementation Portfolio

A structured, category-wise portfolio of core ML algorithms built in Python using a consistent **7-step leakage-safe `Pipeline` workflow**—from problem framing and EDA through `joblib` model packaging—paired with visual interview notes.

---

## Repository Structure & Quickstart

```text
ml-algorithms/
├── README.md
├── requirements.txt
├── .gitignore
├── .github/workflows/ci.yml
├── 01-supervised-learning/
│   ├── 01_linear_regression.ipynb
│   ├── 02_regularized_regression.ipynb
│   ├── 03_california_housing_regression.ipynb
│   ├── 04_logistic_regression.ipynb
│   ├── 05_knn.ipynb
│   ├── 06_svm.ipynb
│   ├── 07_naive_bayes.ipynb
│   ├── INTERVIEW_NOTES.md
│   └── images/
├── 02-unsupervised-learning/
│   ├── 08_kmeans.ipynb
│   ├── 09_hierarchical_clustering.ipynb
│   ├── 10_dbscan.ipynb
│   ├── 11_pca.ipynb
│   ├── 12_isolation_forest.ipynb
│   ├── INTERVIEW_NOTES.md
│   └── images/
├── 03-trees-and-ensembles/
│   ├── 13_decision_tree.ipynb
│   ├── 14_random_forest.ipynb
│   ├── 15_extra_trees.ipynb
│   ├── 16_gradient_boosting_xgboost.ipynb
│   ├── INTERVIEW_NOTES.md
│   └── images/
├── 04-text-retrieval-and-neural-nets/
│   ├── 17_tfidf_cosine_similarity.ipynb
│   ├── 18_mlp_and_autoencoder.ipynb
│   ├── INTERVIEW_NOTES.md
│   └── images/
├── 05-advanced-ml-and-rl/
│   ├── 19_imbalance_smote_and_calibration.ipynb
│   ├── 20_timeseries_cv_and_explainability.ipynb
│   ├── 21_recommender_and_drift_testing.ipynb
│   ├── 22_reinforcement_learning_qlearning.ipynb
│   ├── INTERVIEW_NOTES.md
│   └── images/
├── 06-mlops/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── README.md
│   ├── src/
│   │   ├── features.py
│   │   ├── train.py
│   │   └── app.py
│   └── tests/
│       └── test_api.py
└── generated-models/               # Auto-generated when notebooks run (gitignored)
    └── *.joblib
```

### Quickstart

1. **Create and activate a virtual environment:**

   ```powershell
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install pinned dependencies:**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Run the notebooks:**
   - **VS Code / Cursor:** Open any `.ipynb` file and select `.venv` via **Select Kernel → Python Environments**.
   - **JupyterLab:** Run `jupyter lab` from the activated environment.

> **Note on Saved Models:** Trained `.joblib` pipelines are excluded from Git to keep the repository lightweight. Running any notebook automatically generates and saves its model artifact into `generated-models/`.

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

## 1. Supervised Learning — Regression (`01-supervised-learning/`)

| Status | Algorithm | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **Linear Regression** | [`01_linear_regression.ipynb`](01-supervised-learning/01_linear_regression.ipynb) | `load_diabetes`, straight-line assumption, MAE vs. RMSE vs. $R^2$, residuals |
| [x] | **Ridge & Lasso Regression** (L2 / L1) | [`02_regularized_regression.ipynb`](01-supervised-learning/02_regularized_regression.ipynb) | Bias–variance tradeoff, L1 feature selection vs. L2 shrinkage, `RidgeCV`/`LassoCV` |
| [x] | **California Housing Regression** | [`03_california_housing_regression.ipynb`](01-supervised-learning/03_california_housing_regression.ipynb) | Real-world 20k rows, ratio feature engineering (`bedrooms_per_room`), `RidgeCV` |

---

## 2. Supervised Learning — Classification (`01-supervised-learning/`)

| Status | Algorithm | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **Logistic Regression** | [`04_logistic_regression.ipynb`](01-supervised-learning/04_logistic_regression.ipynb) | Sigmoid, log-loss, precision/recall/F1, ROC-AUC, threshold tuning (`0.5` vs `0.3`) |
| [x] | **k-Nearest Neighbors (k-NN)** | [`05_knn.ipynb`](01-supervised-learning/05_knn.ipynb) | Distance metrics, mandatory scaling, choosing `k`, curse of dimensionality |
| [x] | **Support Vector Machine (SVM)** | [`06_svm.ipynb`](01-supervised-learning/06_svm.ipynb) | Margin maximization, support vectors, `C` tuning, linear vs. RBF kernel |
| [x] | **Naive Bayes** (`GaussianNB`) | [`07_naive_bayes.ipynb`](01-supervised-learning/07_naive_bayes.ipynb) | Bayes' theorem, conditional independence assumption, class priors & probabilities |

> **Module 1 Interview Notes:** [`01-supervised-learning/INTERVIEW_NOTES.md`](01-supervised-learning/INTERVIEW_NOTES.md)

---

## 3. Unsupervised Learning & Anomaly Detection (`02-unsupervised-learning/`)

| Status | Algorithm | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **K-Means Clustering** | [`08_kmeans.ipynb`](02-unsupervised-learning/08_kmeans.ipynb) | Centroids, inertia, Elbow method, Silhouette score, `k-means++`, scaling |
| [x] | **Hierarchical Clustering** | [`09_hierarchical_clustering.ipynb`](02-unsupervised-learning/09_hierarchical_clustering.ipynb) | Bottom-up merging, `ward`/`complete`/`average` linkage, **Dendrogram** |
| [x] | **DBSCAN** | [`10_dbscan.ipynb`](02-unsupervised-learning/10_dbscan.ipynb) | Density-based (`eps`, `min_samples`), curved shapes, automatic noise (`-1`) |
| [x] | **Principal Component Analysis (PCA)** | [`11_pca.ipynb`](02-unsupervised-learning/11_pca.ipynb) | Variance maximization, Scree plot, 2D projection, mandatory scaling |
| [x] | **Isolation Forest** | [`12_isolation_forest.ipynb`](02-unsupervised-learning/12_isolation_forest.ipynb) | Random splits, short path length for anomalies, `contamination`, PR-AUC |

> **Module 2 Interview Notes:** [`02-unsupervised-learning/INTERVIEW_NOTES.md`](02-unsupervised-learning/INTERVIEW_NOTES.md)

---

## 4. Tree-Based Models & Ensembles (`03-trees-and-ensembles/`)

| Status | Algorithm | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **Decision Tree** (CART) | [`13_decision_tree.ipynb`](03-trees-and-ensembles/13_decision_tree.ipynb) | Gini impurity vs. entropy, `plot_tree`, overfitting vs. `max_depth` pruning |
| [x] | **Random Forest** (Bagging) | [`14_random_forest.ipynb`](03-trees-and-ensembles/14_random_forest.ipynb) | Bootstrap aggregating, `StratifiedKFold`, `GridSearchCV`, `oob_score`, feature importance |
| [x] | **Extra Trees** | [`15_extra_trees.ipynb`](03-trees-and-ensembles/15_extra_trees.ipynb) | Random split thresholds vs. best splits, speed & variance reduction on `load_digits` |
| [x] | **AdaBoost, Gradient Boosting & XGBoost** | [`16_gradient_boosting_xgboost.ipynb`](03-trees-and-ensembles/16_gradient_boosting_xgboost.ipynb) | Sequential residual learning, `learning_rate`, early stopping, `HistGradientBoosting` / LightGBM |

> **Module 3 Interview Notes:** [`03-trees-and-ensembles/INTERVIEW_NOTES.md`](03-trees-and-ensembles/INTERVIEW_NOTES.md)

---

## 5. Text Retrieval & Neural Foundations (`04-text-retrieval-and-neural-nets/`)

| Status | Algorithm | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **TF-IDF + Cosine Similarity** | [`17_tfidf_cosine_similarity.ipynb`](04-text-retrieval-and-neural-nets/17_tfidf_cosine_similarity.ipynb) | Sparse text representation, IDF weighting, BM25 intuition, sparse vs. dense RAG retrieval |
| [x] | **MLP & Autoencoder** | [`18_mlp_and_autoencoder.ipynb`](04-text-retrieval-and-neural-nets/18_mlp_and_autoencoder.ipynb) | Forward/backpropagation, ReLU, Adam optimizer, reconstruction error for anomaly detection |

> **Module 4 Interview Notes:** [`04-text-retrieval-and-neural-nets/INTERVIEW_NOTES.md`](04-text-retrieval-and-neural-nets/INTERVIEW_NOTES.md)

---

## 6. Production ML Concepts & Reinforcement Learning (`05-advanced-ml-and-rl/`)

| Status | Algorithm / Concept | Notebook | Key Concepts & Interview Focus |
|---|---|---|---|
| [x] | **Imbalanced Learning, SMOTE & Calibration** | [`19_imbalance_smote_and_calibration.ipynb`](05-advanced-ml-and-rl/19_imbalance_smote_and_calibration.ipynb) | `class_weight`, train-only SMOTE, PR-AUC threshold tuning, `CalibratedClassifierCV`, Brier score |
| [x] | **Time-Series CV & Explainability** | [`20_timeseries_cv_and_explainability.ipynb`](05-advanced-ml-and-rl/20_timeseries_cv_and_explainability.ipynb) | Lag/rolling features, `TimeSeriesSplit` vs. leaky K-Fold, `permutation_importance` |
| [x] | **Recommender Systems, A/B Testing & Drift** | [`21_recommender_and_drift_testing.ipynb`](05-advanced-ml-and-rl/21_recommender_and_drift_testing.ipynb) | Collaborative filtering (`TruncatedSVD`), cold-start, z-test, KS-test & PSI |
| [x] | **Reinforcement Learning (Bandits & Q-Learning)** | [`22_reinforcement_learning_qlearning.ipynb`](05-advanced-ml-and-rl/22_reinforcement_learning_qlearning.ipynb) | Multi-Armed Bandits ($\epsilon$-greedy, UCB1), MDP, Bellman Q-Learning, RLHF bridge |

> **Module 5 Interview Notes:** [`05-advanced-ml-and-rl/INTERVIEW_NOTES.md`](05-advanced-ml-and-rl/INTERVIEW_NOTES.md)

---

## Module Progress
- [x] **Module 1 — Supervised Learning (7 Notebooks + Visual Notes):** [`01-supervised-learning/`](01-supervised-learning/)
- [x] **Module 2 — Unsupervised Learning & Anomaly Detection (5 Notebooks + Visual Notes):** [`02-unsupervised-learning/`](02-unsupervised-learning/)
- [x] **Module 3 — Tree-Based Models & Ensembles (4 Notebooks + Visual Notes):** [`03-trees-and-ensembles/`](03-trees-and-ensembles/)
- [x] **Module 4 — Text Retrieval & Neural Foundations (2 Notebooks + Visual Notes):** [`04-text-retrieval-and-neural-nets/`](04-text-retrieval-and-neural-nets/)
- [x] **Module 5 — Production ML Concepts & Reinforcement Learning (4 Notebooks + Visual Notes):** [`05-advanced-ml-and-rl/`](05-advanced-ml-and-rl/)
- [x] **Module 6 — Production MLOps Serving (`06-mlops/`):** [`06-mlops/`](06-mlops/) — FastAPI (`/health`, `/predict`), `pytest`, `Ruff`, `Dockerfile`, and GitHub Actions CI

---

## Step 8 — Production MLOps Serving (`06-mlops/`)

Serves the California Housing `RidgeCV` pipeline (`03_california_housing_regression.joblib`) as a validated REST API. See [`06-mlops/README.md`](06-mlops/README.md) for full details.

```bash
# 1. Start the FastAPI server (auto-trains if model artifact is missing)
PYTHONPATH=06-mlops uvicorn src.app:app --reload

# 2. Lint and run tests
python -m ruff check 06-mlops --config 06-mlops/pyproject.toml
python -m pytest -c 06-mlops/pyproject.toml -v

# 3. Build and run with Docker
docker build -f 06-mlops/Dockerfile -t ml-algorithms-api .
docker run -p 8000:8000 ml-algorithms-api
```
