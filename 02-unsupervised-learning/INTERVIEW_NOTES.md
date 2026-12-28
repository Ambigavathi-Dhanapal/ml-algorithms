# Module 2 — Unsupervised Learning Interview Cheat Sheet

> Quick-revision notes with large visuals placed immediately above each concept for K-Means (`08`), Hierarchical Clustering (`09`), DBSCAN (`10`), PCA (`11`), and Isolation Forest (`12`).

---

## 1. K-Means Clustering & Choosing `k`

![K-Means Elbow and Clustering](images/01_kmeans_elbow.png)

- **K-Means:** Partitions unlabeled data into `k` clusters by assigning each point to its nearest centroid and updating centroids iteratively.
- **`k-means++`:** Smart centroid initialization that spreads starting centroids apart so K-Means converges faster and avoids poor local minima.
- **Choosing `k`:** Use the **Elbow Method** (where inertia stops dropping sharply) and the **Silhouette Score** ($-1$ to $+1$, closer to $+1$ = well-separated clusters).
- **Scaling Is Mandatory:** Uses Euclidean distance, so always apply `StandardScaler` first.

---

## 2. DBSCAN vs. K-Means & Hierarchical Clustering

![DBSCAN vs K-Means](images/02_dbscan_vs_kmeans.png)

- **DBSCAN:** Groups densely packed points using **`eps`** (radius) and **`min_samples`** (min neighbors). Finds **arbitrary curved shapes** and automatically labels sparse outliers as **`-1` (noise)** without needing `k` upfront.
- **Hierarchical Clustering (`AgglomerativeClustering`):** Bottom-up merging of closest clusters (using `ward`, `complete`, or `average` linkage) visualized as a **Dendrogram**—cut the tree at any height to choose `k`.

---

## 3. Principal Component Analysis (PCA)

![PCA Scree Plot and Max Variance](images/03_pca_variance.png)

- **PCA:** Linearly projects high-dimensional features onto fewer uncorrelated axes (**Principal Components**) that capture maximum variance.
- **Explained Variance Ratio:** Tells you how much information each PC keeps (use a **Scree Plot** to pick enough PCs for e.g. 80–95% variance).
- **Scaling Is Mandatory:** Without `StandardScaler`, large-scale features dominate the variance calculation.
- **PCA Before Clustering:** Running PCA before `K-Means` or `DBSCAN` reduces noise and helps beat the **curse of dimensionality**.
- **PCA vs. t-SNE / UMAP:** `PCA` is linear and supports `.transform()` on unseen data; `t-SNE` / `UMAP` are non-linear and used mainly for 2D/3D visualization.

---

## 4. Isolation Forest (Unsupervised Anomaly Detection)

![Isolation Forest](images/04_isolation_forest.png)

- **Isolation Forest:** Builds random decision trees by picking random features and random split values. **Anomalies** sit far from normal points and get isolated in **fewer splits (shorter path length)**.
- **Key Parameter:** `contamination` = expected fraction of anomalies (e.g., `0.05`).
- **Evaluation:** Since anomalies are rare, evaluate with **Precision, Recall, F1, and PR-AUC** (never Accuracy).

---

## 5. Rapid-Fire Interview Q&A (Practice Out Loud)

1. **When does DBSCAN beat K-Means?**  
   When clusters have irregular/non-spherical shapes, when you don't know `k` upfront, or when you want automatic outlier (`-1`) detection.
2. **Why is `StandardScaler` mandatory before K-Means, DBSCAN, and PCA?**  
   All three rely on Euclidean distance or feature variance—unscaled large-magnitude columns would dominate the results.
3. **How do you choose the number of components in PCA?**  
   Plot the cumulative **Explained Variance Ratio** (Scree Plot) and pick the smallest number of components that retain your target variance (e.g., 85–95%).
4. **How does Isolation Forest detect anomalies without labels?**  
   Rare/extreme points require far fewer random splits to isolate than dense normal points, giving them shorter average path lengths.
