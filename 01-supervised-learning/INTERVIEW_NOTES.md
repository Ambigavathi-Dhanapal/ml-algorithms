# Module 1 — Supervised Learning Interview Cheat Sheet

> Quick-revision notes: 7-step ML pipeline, data preparation, regression, classification, and the 6 core Day 1 algorithms (`01`–`07`).

---

## 1. The 7-Step Leakage-Safe ML Workflow

![7-Step Leakage-Safe ML Pipeline Workflow](images/ml_pipeline_flow.png)

Every notebook follows Steps **1–7** (`Problem Framing → Data Prep → EDA → Pipeline → Baseline & Train → Evaluate → Package & Reload`). Step **8 (Deployment & Monitoring)** lives in `src/` production code.

---

## 2. Data Preparation & Pipeline Concepts

### Data Leakage vs. Split First
![Data Leakage vs. Split First](images/02_data_leakage.png)

- **Data Leakage:** When information from the validation/test set (or the future) accidentally leaks into training, giving unrealistically high scores.
- **Rule:** Always `train_test_split` **first**; fit imputers, encoders, and scalers on **training data only**.

---

### `Pipeline` & Model Packaging (`joblib`)
![sklearn Pipeline and joblib Model Packaging](images/03_pipeline_and_packaging.png)

- **`Pipeline`:** An `sklearn` wrapper that chains preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and the model into one object so `.fit()` and `.predict()` stay leakage-free and reproducible.
- **Model Packaging (`joblib`):** Saving the **entire `Pipeline`** (not just the model) ensures unseen production/test data receives the exact same imputation and scaling parameters.

---

### Standardization (`StandardScaler`) vs. Normalization (`MinMaxScaler`)
![Standardization vs Normalization](images/04_scaling_vs_normalization.png)

- **Standardization (`StandardScaler`):** Centers features to mean $0$ and standard deviation $1$ using $Z = (X - \mu)/\sigma$; required for linear, distance (`k-NN`, `SVM`), neural, and `PCA` models.
- **Normalization (`MinMaxScaler`):** Rescales features into a fixed range, usually $[0, 1]$.
- **Outliers (`RobustScaler`):** Scales using median and IQR instead of mean/std—use when data has extreme outliers or heavy skew.
- **Time-Series Split:** Never random-split time-ordered data; use a chronological split (`TimeSeriesSplit`) to prevent future leakage.

---

### One-Hot Encoding & Feature Engineering
![One-Hot Encoding and Feature Engineering](images/05_ohe_and_feature_engineering.png)

- **One-Hot Encoding:** Converts categorical values into binary `0`/`1` columns so models don't assume a fake numeric ranking.
- **Feature Engineering:** Creating stronger inputs from raw data—e.g., date parts (`day_of_week`, `is_weekend`, `month`, `hour`), ratios (`bedrooms_per_room`, `discount_%`), and **RFM** (Recency, Frequency, Monetary) for customer segmentation.

---

## 3. Class Imbalance & Baselines

### Stratified Split (`stratify=y`)
![Stratified Split](images/06_stratified_split.png)

- **Stratified Split (`stratify=y`):** Keeps the exact same class proportions in both train and test sets—essential when one class is rare.

---

### SMOTE (Resample Training Data Only)
![SMOTE in Training Set Only](images/07_smote.png)

- **SMOTE:** Creates synthetic minority-class examples instead of duplicating rows to handle class imbalance.
- **Golden Rule:** Resample **only the training data**, never the test data.

---

### Baseline (`DummyRegressor` / `DummyClassifier`)
![Baseline vs Trained Models](images/08_baseline_vs_model.png)

- **Baseline:** A simple sanity-check model (predicting the mean or majority class) that your real model must beat.

---

## 4. Regression, Overfitting & Regularization

### Overfitting vs. Underfitting
![Underfitting vs Good Fit vs Overfitting](images/09_overfitting_underfitting.png)

- **Overfitting (High Variance):** Model memorized training noise → great train score, poor test score. *Fixes: regularization, simpler model, more data.*
- **Underfitting (High Bias):** Model is too simple → poor train and test scores. *Fixes: better features, less regularization, stronger model.*

### Key Regression Terms
- **Linear Regression (OLS):** Fits a straight line by minimizing squared residuals; works best when the true pattern is linear.
- **Multicollinearity:** When input features are strongly correlated with each other (making linear weights unstable); **Ridge** and **Lasso** fix this.
- **Residuals:** Actual minus predicted ($y - \hat{y}$); in a good fit, residuals center around $0$ with no pattern.
- **MAE:** Average size of a miss in original output units (treats all errors equally).
- **RMSE:** Square root of average squared errors (penalizes large misses heavily).
- **$R^2$:** Fraction of target variance explained ($1$ = perfect, $0$ = mean baseline).
- **Ridge (L2):** Adds $\alpha \sum w_i^2$ penalty; shrinks all weights smoothly toward $0$.
- **Lasso (L1):** Adds $\alpha \sum |w_i|$ penalty; shrinks weak weights to **exact $0$** (automatic feature selection).

---

## 5. Classification & Evaluation Metrics

### Confusion Matrix
![Confusion Matrix](images/10_confusion_matrix.png)

- **Sigmoid Function:** Squashes any real number into a probability in $(0, 1)$ (used in Logistic Regression).
- **Log-Loss (Binary Cross-Entropy):** Penalizes confident wrong predictions heavily; the loss Logistic Regression minimizes.
- **Decision Threshold:** Default is `0.5`. Lowering it (e.g., `0.3`) increases **Recall** (catches more positives) at the cost of **Precision** (more false alarms).
- **Precision:** $\text{TP} / (\text{TP} + \text{FP})$ — *"Of everything flagged positive, how much was truly positive?"*
- **Recall:** $\text{TP} / (\text{TP} + \text{FN})$ — *"Of all actual positives, how many did we catch?"*
- **F1-Score:** Harmonic mean of Precision and Recall; best single metric for imbalanced classes.
- **ROC-AUC vs. PR-AUC:** `ROC-AUC` measures ranking quality across thresholds; prefer **`PR-AUC`** when positives are very rare.

---

## 6. Day 1 Algorithms at a Glance

| Algorithm | How It Works | Scaling Needed? | Key Hyperparameters | Watch Out For |
|---|---|---|---|---|
| **Linear Regression** | Straight-line fit minimizing squared error | Helpful | — | Fails on non-linear data & outliers |
| **Ridge / Lasso** | Linear regression + L2 / L1 weight penalty | **Yes** | `alpha` (`RidgeCV`, `LassoCV`) | Needs `StandardScaler` so penalties are fair |
| **Logistic Regression** | Linear boundary + Sigmoid probability | **Yes** | `C`, `max_iter`, threshold | Assumes linear log-odds boundary |
| **k-NN** | Majority vote of `k` nearest points | **Yes (Mandatory)** | `n_neighbors` (`k`), metric | Slow at prediction; **curse of dimensionality** |
| **SVM (`SVC`)** | Maximizes margin using **support vectors** | **Yes (Mandatory)** | `kernel` (`linear`/`rbf`), `C` | Slow on very large datasets |
| **Naive Bayes (`GaussianNB`)** | Bayes' theorem assuming independent features | Optional | `var_smoothing` | "Naive" independence assumption rarely holds strictly |

---

## 7. Rapid-Fire Interview Q&A (Practice Out Loud)

1. **Why put `StandardScaler` inside a `Pipeline`?**  
   To prevent data leakage—$\mu$ and $\sigma$ are learned only from training folds and applied identically to test/new data.
2. **Why save the full `Pipeline` with `joblib` instead of just the model?**  
   So inference on unseen data automatically runs the exact same imputation and scaling learned during training.
3. **When do you choose Lasso over Ridge?**  
   When you want sparse models / automatic feature selection (Lasso zeroes out weak features; Ridge shrinks all weights smoothly).
4. **Why is Accuracy misleading on imbalanced data?**  
   Predicting the majority class gives high accuracy while catching zero minority cases; use Precision, Recall, F1, or PR-AUC instead.
5. **Why do `k-NN` and `SVM` fail without scaling?**  
   Large-scale features (e.g., `area = 1000` vs. `smoothness = 0.1`) dominate Euclidean distances and margin calculations.
