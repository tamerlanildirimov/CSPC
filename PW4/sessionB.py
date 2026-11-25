import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)

# --- B1: Load and hide labels ---
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target

print("=== B1: Wine DESCR ===")
print(wine.DESCR)
print("\n=== B1: X.describe() ===")
desc = X.describe().T
print(desc[["min", "50%", "mean", "max", "std"]])
print("\nRange (max - min) sorted descending:")
print((desc["max"] - desc["min"]).sort_values(ascending=False))
print("\nStd sorted descending:")
print(desc["std"].sort_values(ascending=False))

# --- B2: PCA on raw data ---
pca_raw = PCA()
pca_raw.fit(X)
pc1_loadings = pd.Series(pca_raw.components_[0], index=X.columns).sort_values(
    key=abs, ascending=False
)
print("\n=== B2: Raw PCA ===")
print(f"PC1 explained variance ratio: {pca_raw.explained_variance_ratio_[0]:.6f}")
print("PC1 loadings sorted by |loading|:")
print(pc1_loadings)

# --- B3: Scale, then PCA again ---
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("\n=== B3: Scaled Z check ===")
print("Z mean max abs:", np.max(np.abs(Z.mean(axis=0))))
print("Z std min/max:", Z.std(axis=0).min(), Z.std(axis=0).max())

pca_scaled = PCA()
Z_pca = pca_scaled.fit_transform(Z)
evr = pca_scaled.explained_variance_ratio_
cum_evr = np.cumsum(evr)
n_90 = int(np.searchsorted(cum_evr, 0.90) + 1)

print("\nExplained variance ratio & cumulative sum per component:")
for i, (r, c) in enumerate(zip(evr, cum_evr), start=1):
    print(f"  PC{i:2d}: ratio={r:.4f}, cumulative={c:.4f}")
print(f"Components needed for >=90% variance: {n_90}")
print(f"Variance kept in PC1-PC2 plane: {cum_evr[1]:.4f}")

loadings_df = pd.DataFrame(
    {
        "PC1": pca_scaled.components_[0],
        "PC2": pca_scaled.components_[1],
    },
    index=X.columns,
)
print("\nPC1 loadings sorted:")
print(loadings_df["PC1"].sort_values(ascending=False))
print("\nPC2 loadings sorted:")
print(loadings_df["PC2"].sort_values(ascending=False))

fig, ax = plt.subplots(figsize=(7.5, 4.5))
comp_idx = np.arange(1, len(evr) + 1)
ax.bar(comp_idx, evr, alpha=0.7, label="Individual EVR")
ax.plot(comp_idx, cum_evr, "o-", color="tab:orange", label="Cumulative EVR")
ax.axhline(0.90, color="red", linestyle="--", label="0.90 threshold")
ax.set_xticks(comp_idx)
ax.set_xlabel("Principal Component")
ax.set_ylabel("Explained Variance Ratio")
ax.set_title("Scree Plot (Scaled Wine Data)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("b3_scree_plot.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.scatter(Z_pca[:, 0], Z_pca[:, 1], alpha=0.75, s=30)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Wines on PC1-PC2 (unlabelled)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("b3_pca_raw_scatter.png", dpi=150)
plt.close()

# --- B4: K-Means ---
print("\n=== B4a: k=3, n_init=1, random_state=0..7 ===")
for rs in range(8):
    km_tmp = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs)
    km_tmp.fit(Z)
    print(f"  random_state={rs}: inertia={km_tmp.inertia_:.4f}")

inertias = []
k_range = list(range(1, 11))
for k in k_range:
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0)
    km_k.fit(Z)
    inertias.append(km_k.inertia_)

print("\n=== B4b: Inertia for k=1..10 (n_init=10, random_state=0) ===")
for k, ine in zip(k_range, inertias):
    print(f"  k={k:2d}: inertia={ine:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(k_range, inertias, "o-")
ax.set_xticks(k_range)
ax.set_xlabel("Number of clusters k")
ax.set_ylabel("Inertia")
ax.set_title("K-Means Elbow Curve (Scaled Wine Data)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("b4_kmeans_elbow.png", dpi=150)
plt.close()

# --- B5: What are the clusters? ---
chosen_k_b = 3
km = KMeans(
    n_clusters=chosen_k_b,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=0,
)
km.fit(Z)
counts = np.bincount(km.labels_)
centers_orig = pd.DataFrame(
    scaler.inverse_transform(km.cluster_centers_),
    columns=X.columns,
    index=[f"cluster_{i}" for i in range(chosen_k_b)],
)

print("\n=== B5: Cluster sizes & centers in original units ===")
for i, c in enumerate(counts):
    print(f"  Cluster {i}: n={c}")
print("\nCluster centers (original units):")
print(centers_orig.T.round(3))

fig, ax = plt.subplots(figsize=(6.5, 5))
sc = ax.scatter(Z_pca[:, 0], Z_pca[:, 1], c=km.labels_, cmap="viridis", alpha=0.8, s=30)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Wines on PC1-PC2 Coloured by K-Means Cluster (k=3)")
plt.colorbar(sc, ax=ax, label="Cluster")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("b5_pca_clusters.png", dpi=150)
plt.close()


def agreement_score(labels_arr, y_true):
    ct = pd.crosstab(y_true, labels_arr)
    score = ct.max(axis=0).sum() / len(y_true)
    return ct, float(score)


# --- B6: The reveal ---
ct_scaled, agr_scaled = agreement_score(km.labels_, cultivar)
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(X)
ct_raw, agr_raw = agreement_score(km_raw.labels_, cultivar)
km_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z_pca[:, :2])
ct_pc2, agr_pc2 = agreement_score(km_pc2.labels_, cultivar)

print("\n=== B6: Crosstabs & Agreement ===")
print("Scaled crosstab:\n", ct_scaled)
print("Raw crosstab:\n", ct_raw)
print("PC1-PC2 crosstab:\n", ct_pc2)

agr_df = pd.DataFrame(
    {
        "version": ["scaled_all_features", "raw_unscaled", "scaled_pc1_pc2"],
        "agreement": [round(agr_scaled, 4), round(agr_raw, 4), round(agr_pc2, 4)],
    }
)
agr_df.to_csv("results/B_agreement.csv", index=False)
print("\nAgreement table:")
print(agr_df.to_string(index=False))

# --- Bonus: Supervised KNN on Wine ---
Xw_train, Xw_test, cw_train, cw_test = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar
)
pipe_knn_full = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(
    Xw_train, cw_train
)
pipe_knn_pca2 = make_pipeline(
    StandardScaler(), PCA(n_components=2), KNeighborsClassifier(n_neighbors=5)
).fit(Xw_train, cw_train)

print("\n=== Bonus: Supervised KNN on Wine (test_size=0.25, rs=42, stratified) ===")
print(f"StandardScaler + KNN(5) test accuracy: {pipe_knn_full.score(Xw_test, cw_test):.4f}")
print(
    f"StandardScaler + PCA(2) + KNN(5) test accuracy: {pipe_knn_pca2.score(Xw_test, cw_test):.4f}"
)
