# Module 5 — Production ML Concepts & Reinforcement Learning Interview Cheat Sheet

> Quick-revision notes with visuals for Imbalanced Learning & Calibration (`19`), Time-Series CV & Explainability (`20`), Recommender Systems, A/B Testing & Drift (`21`), and Reinforcement Learning (`22`).

---

## 1. Imbalanced Learning, SMOTE & Calibration (`19`)

![Imbalanced Learning and Calibration](images/01_imbalance_and_calibration.png)

- **Why Accuracy Lies:** With 94% negatives and 6% positives, a dummy classifier gets 94% accuracy while catching 0 positives. Use **PR-AUC** (`average_precision_score`) and **F1** at a tuned threshold.
- **SMOTE vs. `class_weight="balanced"`:** SMOTE synthesizes minority points by interpolating between $k$ nearest minority neighbors. **Always apply SMOTE inside the training fold only**—never before splitting!
- **Probability Calibration:** Tree ensembles and SVMs often output poorly calibrated probabilities (S-shaped reliability curve). `CalibratedClassifierCV` (Platt sigmoid or Isotonic) aligns probabilities with true frequencies (lower **Brier Score**).

---

## 2. Time-Series CV & Explainability (`20`)

![TimeSeriesSplit vs Random K-Fold](images/02_timeseries_split_vs_kfold.png)

- **Why Random K-Fold Leaks:** Shuffling time-series rows lets future observations leak into training folds. Always use **`TimeSeriesSplit`** (walk-forward CV) and shift lag/rolling features (`y.shift(1).rolling(7).mean()`).
- **Permutation Importance vs. Gini Importance:** Gini split importance biases toward high-cardinality numeric features; **Permutation Importance** measures true test-metric drop when a feature is shuffled.

---

## 3. Recommender Systems, A/B Testing & Drift (`21`)

- **Collaborative Filtering (`TruncatedSVD`):** Factorizes sparse user-item interactions into latent embeddings ($U \cdot V^T$). Suffers from **cold-start** for brand-new users/items (solve with content/metadata features).
- **A/B Testing:** Compare Control vs. Treatment conversion with a two-sided z-test (`p < 0.05`) and ensure adequate sample size (statistical power).
- **Drift Monitoring:**
  - **KS-Test (`ks_2samp`):** Non-parametric test comparing reference vs. production feature distributions.
  - **PSI (Population Stability Index):** `< 0.1` stable, `0.1–0.25` moderate shift, `> 0.25` significant drift (retrain/investigate).

---

## 4. Reinforcement Learning: Bandits, Q-Learning & RLHF (`22`)

![Reinforcement Learning MDP Loop](images/03_rl_mdp_and_qlearning.png)

- **Multi-Armed Bandits (Stateless RL):** Balance **exploration vs. exploitation** using **$\epsilon$-greedy** or **UCB1** ($Q(a) + \sqrt{\frac{2 \ln t}{N(a)}}$)—widely used in ad ranking and LLM model routing.
- **MDP & Tabular Q-Learning:** Defined by $(S, A, P, R, \gamma)$. Updates action-values via the **Bellman equation**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right]$$
- **GenAI Bridge (RLHF / PPO / GRPO):** In LLM post-training, the **LLM is the policy $\pi_\theta$**, generated tokens are **actions**, a **Reward Model** (or verifier) scores responses, and **KL-penalty** prevents the policy from drifting too far from the base SFT model.
