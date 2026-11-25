import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# 1. Load data
df = pd.read_csv("heart.csv")
print("Shape:", df.shape)
print(df.head())

continuous_cols = ["age", "chol", "trestbps", "thalach"]
print("\nSummary statistics:")
print(df[continuous_cols].describe())

# 2. Visualise distributions (4 panels)
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes = axes.ravel()

for ax, col in zip(axes, continuous_cols):
    series = df[col].dropna()
    ax.hist(series, bins=20, density=True, alpha=0.7, edgecolor="black")
    xmin, xmax = ax.get_xlim()
    x_grid = np.linspace(xmin, xmax, 200)
    mu, sigma = series.mean(), series.std(ddof=1)
    ax.plot(x_grid, stats.norm.pdf(x_grid, mu, sigma), "r--", lw=1.5, label="Normal fit")
    ax.set_title(f"{col} (mean={mu:.1f}, std={sigma:.1f})")
    ax.set_xlabel(col)
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("distributions.png", dpi=150)
plt.close()

# 3. Normality check (Shapiro-Wilk test)
print("\nNormality check (Shapiro-Wilk):")
for col in continuous_cols:
    series = df[col].dropna()
    stat, p_val = stats.shapiro(series)
    verdict = "approx. normal" if p_val > 0.05 else "not normal"
    print(f"  {col:10s}: W={stat:.4f}, p={p_val:.4g} -> {verdict}")