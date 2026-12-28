# Module 4 — Text Retrieval & Neural Foundations Interview Cheat Sheet

> Quick-revision notes with visuals placed immediately above each concept for TF-IDF & Cosine Similarity (`17`), MLPs & Activations (`18`), and Autoencoder Anomaly Detection (`18`).

---

## 1. TF-IDF, Cosine Similarity & Hybrid RAG (`17`)

![TF-IDF, Cosine Similarity, and Hybrid RAG](images/01_tfidf_cosine_and_rag.png)

- **TF-IDF Intuition:**
  - **TF (Term Frequency):** How often a term appears in a document (use `sublinear_tf=True` for $1 + \log(\text{tf})$ so repeated words saturate).
  - **IDF (Inverse Document Frequency):** $\log\left(\frac{1 + N}{1 + df}\right) + 1$ — downweights common words (`the`, `model`) and boosts rare domain terms (`RRF`, `XGBoost`).
- **Cosine Similarity:** $\cos(\theta) = \frac{A \cdot B}{\|A\|\|B\|}$. Measures the **angle** between vectors, not Euclidean length—so a short 1-sentence query and a long 5-paragraph document on the same topic still score high.
- **BM25 vs. TF-IDF:** BM25 improves on TF-IDF with **term-frequency saturation** ($k_1$) and **document-length normalization** ($b$), making it the standard sparse retriever in production search & RAG.
- **Sparse vs. Dense vs. Hybrid RAG:**
  - **Sparse (TF-IDF / BM25):** Exact keyword, product ID, error code, and acronym matching; zero GPU needed.
  - **Dense (Bi-Encoder Embeddings):** Captures semantic meaning and synonyms (*"making up false facts"* $\leftrightarrow$ *"hallucinations"*).
  - **Hybrid Search + Reranking:** Combine sparse + dense rankings via **Reciprocal Rank Fusion (RRF)**, then refine top candidates with a **Cross-Encoder Reranker**.

---

## 2. Multilayer Perceptron (MLP), Activations & Backprop (`18`)

![MLP Activations and Vanishing Gradient](images/02_mlp_activations_and_backprop.png)

- **Why Nonlinearity Matters:** Stacking linear layers without an activation function collapses into a single linear transformation.
- **Activation Functions:**
  - **ReLU** ($\max(0, z)$): Default for hidden layers; derivative is `1` for $z > 0$, avoiding **vanishing gradients** and training fast.
  - **Sigmoid / Tanh:** Useful on output layers (binary probability / `[-1, 1]`), but derivatives saturate near `0` at large $|z|$, slowing deep-layer gradient flow.
- **Training Loop & Regularization:**
  - **Backpropagation + Adam:** Computes layer gradients via the chain rule; **Adam** adapts per-parameter learning rates using momentum and squared-gradient estimates.
  - **Mandatory Scaling:** Always fit `StandardScaler` inside a `Pipeline` on training data only—unscaled features cause exploding/skewed gradients.
  - **Preventing Overfitting:** `early_stopping=True` (monitors validation loss), L2 weight decay (`alpha`), and Dropout.

---

## 3. Autoencoders for Anomaly Detection (`18`)

![Autoencoder Architecture and Reconstruction Error](images/03_autoencoder_anomaly_detection.png)

- **Bottleneck Principle:** An Autoencoder maps input $X \in \mathbb{R}^d \rightarrow$ compressed latent code $z \in \mathbb{R}^k$ ($k < d$) $\rightarrow$ reconstruction $\hat{X} \in \mathbb{R}^d$.
- **Normal-Only Training:** Train *only* on normal samples so the bottleneck learns normal feature correlations. Anomalies fail to compress cleanly and produce **high reconstruction MSE** $\|X - \hat{X}\|_2^2$.
- **Thresholding & Metrics:** Set the anomaly threshold at a high percentile (e.g., 95th/99th) of normal validation MSE, and evaluate with **ROC-AUC** and **PR-AUC** (preferred when anomalies are rare).

---

## 4. Method Comparison (`17`–`18`)

| Method | Type | Scaling Needed? | Strengths | Limitations |
|---|---|---|---|---|
| **TF-IDF + Cosine** | Sparse text | L2 norm built in | Fast, interpretable, exact keyword/ID match | Misses synonyms & paraphrases |
| **Dense Embeddings** | Neural retrieval | Cosine / normalized | Semantic & synonym matching | Harder on exact rare codes; higher compute |
| **MLPClassifier** | Neural network | **Yes** (`StandardScaler`) | Learns nonlinear feature interactions | Needs more tuning & data than trees on small tabular sets |
| **Autoencoder** | Unsupervised neural | **Yes** (`StandardScaler`) | Captures nonlinear normal manifold for anomaly detection | Sensitive to threshold choice & contaminated training data |

---

## 5. Rapid-Fire Interview Q&A (Practice Out Loud)

1. **Why use Cosine Similarity instead of Euclidean Distance for text?**  
   Euclidean distance penalizes documents of different lengths even when they share the same topic proportions; Cosine Similarity normalizes by vector magnitude and compares direction (angle) only.
2. **When does BM25/TF-IDF beat dense embeddings in RAG?**  
   For exact-match queries—SKUs, error codes (`ERR_403`), proper nouns, or domain acronyms that general embedding models may blur.
3. **Why is ReLU preferred over Sigmoid in hidden layers?**  
   Sigmoid's derivative maxes out at `0.25` and shrinks near `0` for large $|z|$ (vanishing gradient), whereas ReLU has a constant gradient of `1` for $z > 0$.
4. **How do you prevent data leakage in an Autoencoder anomaly detector?**  
   Split train/test first, filter the training set to **normal samples only**, fit `StandardScaler` on those normal training samples, and evaluate reconstruction MSE on the untouched mixed test set.
