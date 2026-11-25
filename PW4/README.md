# PW4 — Machine Learning: Supervised and Unsupervised

## Session A: Concrete Compressive Strength (Supervised Learning)

### A1. Dataset & Variables
- **Source**: UCI Concrete Compressive Strength dataset (I-Cheng Yeh, 1998; UCI `id=165`), `1030` rows originally, saved to `data/concrete.csv` via `fetch_concrete.py`.
- **Variables and units**:
  - `cement` — `kg/m^3` (input, continuous)
  - `slag` — `kg/m^3` (input, integer)
  - `ash` — `kg/m^3` (input, continuous)
  - `water` — `kg/m^3` (input, continuous)
  - `superplastic` — `kg/m^3` (input, continuous)
  - `coarse_agg` — `kg/m^3` (input, continuous)
  - `fine_agg` — `kg/m^3` (input, continuous)
  - `age` — `day` (input, integer)
  - `strength` — `MPa` (target, continuous)

### A2. Cleaning & Exploratory Plots
- Checked duplicates (`df.duplicated().sum()`) and missing values (`df.isna().sum()`), removed exact duplicate rows and reset the index before splitting into train and test sets.
- **Why duplicates before splitting are a problem**: if identical rows appear in both train and test sets, the model is evaluated on essentially seen examples, causing optimistic test metrics (data leakage).
- **Numerical scale differences**: mass-based aggregates and binders (`cement`, `slag`, `ash`, `water`, `coarse_agg`, `fine_agg`) span tens to hundreds of `kg/m^3`, whereas `superplastic` and `age` have smaller numeric ranges.
- **Plots**: `a2_strength_vs_cement.png` (strength generally increases with higher cement content, with spread from age and mix differences) and `a2_strength_vs_age.png` (strength rises rapidly early in curing and levels off as age increases).

### A3. Train / Test Split
- Split cleaned data with `train_test_split(..., test_size=0.2, random_state=42)` (`80%` train, `20%` test).

### A4. Linear Regression & Residuals
- Fitted `LinearRegression(fit_intercept=True)` on the training split:
  $$\widehat{\text{strength}} = \beta_0 + \beta_{\text{cement}}\cdot\text{cement} + \beta_{\text{slag}}\cdot\text{slag} + \beta_{\text{ash}}\cdot\text{ash} + \beta_{\text{water}}\cdot\text{water} + \beta_{\text{superplastic}}\cdot\text{superplastic} + \beta_{\text{coarse\_agg}}\cdot\text{coarse\_agg} + \beta_{\text{fine\_agg}}\cdot\text{fine\_agg} + \beta_{\text{age}}\cdot\text{age}$$
  where $\beta_0$ is in $\text{MPa}$, coefficients on $\text{kg/m}^3$ features are in $\text{MPa}/(\text{kg/m}^3)$, and the coefficient on `age` is in $\text{MPa}/\text{day}$.
- Residual plot `a4_residuals_vs_age.png` (test residuals vs `age` on a log x-axis) shows non-random curvature/trends across curing age, indicating that a purely linear additive function of raw inputs misses nonlinear hydration kinetics.

### A5. Polynomial Regression (Degrees 1–4)
- Evaluated `PolynomialFeatures(degree=d, include_bias=False) -> StandardScaler() -> LinearRegression()` for `d` in `{1, 2, 3, 4}`.
- As degree increases, the number of polynomial features $p$ grows rapidly while training error drops; at `degree=4`, $p$ becomes large relative to the training sample size, risking overfitting and unstable out-of-sample generalization.
- Adjusted $R^2$ penalizes adding features on the training set, but does not replace test-set evaluation because it still measures in-sample fit rather than true generalization on unseen data.

### A6. Classification (`strength >= 40 MPa`): KNN & Decision Tree
- Target: `y_class = (df["strength"] >= 40).astype(int)` with stratified `80/20` split (`random_state=42`).
- **KNN (`K` in `{1, 3, 5, 7, 15, 25, 51, 101}`)**: plotted train and test accuracy in `a6_knn_sweep.png`. Small `K=1` overfits training data; large `K` oversmooths decision boundaries. With `StandardScaler`, `K=7` gives strong balance (`test_acc = 0.8358`), whereas unscaled features distort Euclidean distances. Across 5 splits (`random_state=0..4`), test accuracy varies naturally with split sampling, so small differences within that spread should be treated cautiously.
- **Decision Tree (`criterion="entropy"`, `max_depth` in `{1, 2, 3, 4, 5, 6, 8, None}`)**: plotted in `a6_tree_sweep.png`. Growing depth increases training accuracy toward `1.0` and widens the train-test gap; `max_depth=4` keeps accuracy solid while remaining readable (`export_text` top two levels split on `superplastic`, then `fine_agg` / `cement`, which aligns physically with mix workability/water demand and binder strength).

### A7. Classification Metrics & Thresholds
- Saved summary metrics for chosen KNN and chosen Decision Tree to `results/A_metrics.csv` (`TP`, `FP`, `FN`, `TN`, `accuracy`, `precision`, `recall`, `f1`).
- On a construction site, **False Negatives (`FN`)** / under-predicting risk or misclassifying mixes near the `40 MPa` threshold is critical for structural safety, governed by `recall` (and `F1`).
- Sweeping probability thresholds `0.3, 0.5, 0.7, 0.9` trades `recall` against `precision`: lowering threshold catches more positives (`higher recall`, more `FP`), while raising threshold increases `precision` at the cost of missed positives (`lower recall`, more `FN`).

### A8. Feature Importance & Bonus (Domain Knowledge)
- Compared raw linear coefficients, standardised coefficients (`MPa / SD`), tree `feature_importances_`, and `permutation_importance` (scoring `f1`, `n_repeats=20`, `random_state=0`), plotted in `a8_feature_importance.png`.
- Raw coefficients depend on units and scale; standardised coefficients and tree/permutation importances put features on comparable footings, highlighting `cement`, `superplastic`, and `age` among top drivers (consistent with curing age and binder/water chemistry).
- High feature importance shows predictive association in the dataset, not guaranteed causal intervention effect (as seen in PW3 on confounding).
- **Bonus**: replacing `age` with `np.log(age)` and adding water-to-binder ratio $w/b = \text{water}/(\text{cement}+\text{slag}+\text{ash})$ achieves `test_R2 = 0.8064` (`test_RMSE = 7.6003`) with only 8 features—demonstrating how domain physics achieves competitive generalization without high-degree polynomial bloat.

---

## Session B: Wine Chemistry (Unsupervised Learning)

### B1–B2. Wine Dataset & Unscaled PCA
- Loaded `load_wine(as_frame=True)` (`178` samples, `13` chemical measurements, `cultivar` withheld until B6).
- Features with largest ranges/standard deviations (such as `proline`) dominate raw PCA (`pca_raw`) because PCA centers without rescaling—so raw PC1 reflects measurement scale rather than balanced chemical variation.

### B3. Scaled PCA (`StandardScaler`)
- Standardized features (`mean ≈ 0`, `std = 1`) and ran `PCA()`.
- Reported individual and cumulative explained variance ratios, scree plot (`b3_scree_plot.png` with `0.90` reference line), PC1/PC2 loadings (chemical contributions to positive/negative directions), and unlabelled `PC1–PC2` scatter (`b3_pca_raw_scatter.png`), showing ~3 clear clusters by eye.

### B4–B5. K-Means Clustering & Cluster Profiles
- With `k=3` and `n_init=1`, different `random_state` seeds (`0..7`) yield different inertias due to initial centroid placement; `n_init=10` runs multiple initializations and keeps the lowest inertia.
- Plotted elbow curve (`b4_kmeans_elbow.png`) for `k=1..10`: `k=3` matches the elbow and physical wine varieties; minimizing inertia blindly pushes `k` up to `n` (zero inertia when every point is its own cluster, losing grouping structure).
- Examined cluster sizes and centroids transformed back to original units (`scaler.inverse_transform`), and plotted `b5_pca_clusters.png`.

### B6 & Bonus: Cultivar Agreement & Supervised Comparison
- Computed crosstabs and agreement scores (`table.max(axis=0).sum() / len(cultivar)`), saved to `results/B_agreement.csv`:
  - `scaled_all_features`: `0.9663`
  - `raw_unscaled`: `0.7022`
  - `scaled_pc1_pc2`: `0.9663`
- High agreement (`0.9663`) on scaled features and `PC1–PC2` shows that the three grape cultivars have distinct chemical profiles, whereas unscaled data drops to `0.7022` due to scale dominance.
- **Bonus**: supervised `KNeighborsClassifier(5)` (`test_size=0.25, random_state=42, stratify=cultivar`) achieves `0.9333` test accuracy both with `StandardScaler` and `StandardScaler + PCA(2)`. Comparing unsupervised cluster agreement directly with supervised test accuracy is not completely fair because unsupervised agreement is evaluated across all 178 wines by majority class per cluster without a held-out test split or labeled training supervision.

---

## B7. Reproducibility with Snakemake
- Four rules in `Snakefile`: `all`, `fetch`, `session_a`, `session_b`.
- **Reproduce everything with one command**:
  `snakemake --cores 1`
- **Snakemake behavior checks**:
  1. `snakemake -n` prints the planned DAG/jobs without executing them.
  2. After deleting `data/` and `results/`, `snakemake --cores 1` rebuilds `data/concrete.csv`, `results/A_metrics.csv`, and `results/B_agreement.csv` in dependency order.
  3. Running `snakemake --cores 1` again reports `Nothing to be done` because outputs exist and are up to date relative to their inputs.
  4. Editing a parameter in `sessionA.py` makes `sessionA.py` newer than `results/A_metrics.csv`, so `snakemake --cores 1` reruns `session_a` and `all`, while skipping `fetch` (if `data/concrete.csv` is current) and `session_b` (unrelated to `sessionA.py`).
