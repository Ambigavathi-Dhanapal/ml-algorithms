# Module 3 — Tree-Based Models & Ensembles Interview Cheat Sheet

> Quick-revision notes with large visuals placed immediately above each concept for Decision Trees (`13`), Random Forests (`14`), Extra Trees (`15`), and Boosting Ensembles (`16`).

---

## 1. Decision Tree (CART) & Pruning

![Decision Tree Splitting and Pruning](images/01_decision_tree_splits.png)

- **Tree Anatomy:** **Root Node** (first split) → **Decision / Branch Nodes** (intermediate splits) → **Leaf Nodes** (final prediction).
- **Classification vs. Regression:**
  - *Classification:* Splits minimize **Gini Impurity** (or Entropy); leaf predicts by **majority vote**.
  - *Regression:* Splits minimize **MSE / MAE**; leaf predicts the **average** of values in that node.
- **Overfitting & Pruning:** An unpruned tree (`max_depth=None`) memorizes noise (**high variance**). Control tree growth with **`max_depth`**, **`min_samples_leaf`**, **`min_samples_split`**, and use **`class_weight="balanced"`** for imbalanced classes.
- **Feature Scaling:** **Not needed!** Trees only compare thresholds (`x <= 755`), so monotonic scaling (`StandardScaler`) does not change splits.

---

## 2. Bagging (Random Forest) vs. Boosting

![Bagging vs Boosting](images/02_bagging_vs_boosting.png)

- **Bagging (Bootstrap Aggregating):** Trains many independent trees in **parallel** on random bootstrap samples (sampling with replacement) and averages/votes their predictions → **reduces variance (overfitting)**.
- **Random Forest:** Bagging + **random feature subsampling** (`max_features="sqrt"`) at every split so trees stay decorrelated and don't all rely on the same dominant feature.
- **Boosting (Day 3 preview):** Trains trees **sequentially**, where each new tree learns from the errors (residuals) of previous trees → **reduces bias**.

---

## 3. OOB Score & Feature Importance

![Single Tree vs Random Forest and Feature Importance](images/03_oob_and_feature_importance.png)

- **Out-of-Bag (`oob_score=True`) Validation:** Because bootstrap sampling draws with replacement, ~37% of training rows are left out of each tree. Evaluating each tree on its left-out rows gives free built-in cross-validation.
- **Feature Importance vs. Permutation / SHAP:** Gini importance can bias toward high-cardinality numeric features—use **Permutation Importance** or **SHAP** for more reliable explanations.
- **Early Stopping (Boosting):** Stops adding trees automatically when validation error stops improving (`n_iter_no_change` / `early_stopping_rounds`) to prevent overfitting.

---

## 4. Tree-Based Algorithms Comparison (`13`–`16`)

| Algorithm | Strategy | Split Method | Best For | Key Hyperparameters |
|---|---|---|---|---|
| **Decision Tree** | Single tree | Best threshold (Gini/Entropy) | Fast baseline, explainable rules | `max_depth`, `min_samples_leaf` |
| **Random Forest** | Bagging (parallel) | Best threshold on random feature subset | Strong default tabular model; low variance | `n_estimators`, `max_depth`, `max_features` |
| **Extra Trees** | Bagging (parallel) | **Random threshold** on random feature subset | Faster training on noisy / high-dim features | `n_estimators`, `max_depth` |
| **AdaBoost** | Boosting (sequential) | Re-weights misclassified samples | Simple weak learners (stumps) | `n_estimators`, `learning_rate` |
| **Gradient Boosting / XGBoost** | Boosting (sequential) | Fits trees to residual gradients | Highest accuracy on tabular/time-series data | `learning_rate`, `n_estimators`, `max_depth`, `subsample` |
| **LightGBM / HistGradientBoosting** | Boosting (sequential) | Histogram binning + leaf-wise growth | Very large datasets (fast memory/speed) | `max_iter`/`n_estimators`, `num_leaves`, `learning_rate` |
| **CatBoost** | Boosting (sequential) | Oblivious trees + native categorical handling | Datasets with many categorical columns | `depth`, `learning_rate`, `iterations` |
| **Isolation Forest** *(Day 5)* | Unsupervised trees | Random splits to isolate outliers | Anomaly / fraud / log detection | `contamination`, `n_estimators` |

---

## 5. Cross-Validation & Hyperparameter Tuning
- **K-Fold CV:** Splits training data into `K` folds, trains on `K-1` folds, validates on the remaining fold, and averages the `K` scores.
- **Stratified K-Fold (`StratifiedKFold`):** Keeps the exact class proportions in every fold—essential for **imbalanced classification**.
- **Grid Search (`GridSearchCV`) / Random Search (`RandomizedSearchCV`):** Searches hyperparameter combinations using CV. **Always pass a `Pipeline` (never a bare model)** so imputation/scaling fits fresh inside each fold with zero data leakage.

---

## 6. Rapid-Fire Interview Q&A (Practice Out Loud)

1. **Why don't Decision Trees or Random Forests need `StandardScaler`?**  
   Because trees split on rank-order thresholds (`x <= c`), not distances or dot products—scaling leaves the split order unchanged.
2. **How does Random Forest prevent all trees from looking identical?**  
   Two sources of randomness: **row bootstrapping** (each tree sees ~63% unique rows) and **feature subsampling** (`max_features="sqrt"` at each split).
3. **What is Out-of-Bag (OOB) error?**  
   Validation error computed on the ~37% of training samples not included in a tree's bootstrap sample—no separate validation split required.
4. **Bagging vs. Boosting — what is the core difference?**  
   Bagging (Random Forest) builds trees **independently in parallel** to reduce **variance**; Boosting (XGBoost) builds trees **sequentially** to reduce **bias**.
