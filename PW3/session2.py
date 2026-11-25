import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv("heart.csv")

# Task 4: Compare thalach between target==0 and target==1
g0 = df.loc[df["target"] == 0, "thalach"].dropna()
g1 = df.loc[df["target"] == 1, "thalach"].dropna()

u_stat, p_mw = stats.mannwhitneyu(g0, g1, alternative="two-sided")
t_stat, p_t = stats.ttest_ind(g0, g1, equal_var=False)

mean0, sem0 = g0.mean(), g0.sem()
mean1, sem1 = g1.mean(), g1.sem()

print("=== Task 4: thalach by target ===")
print(f"Group 0 (n={len(g0)}): mean={mean0:.2f}, SEM={sem0:.2f}, median={g0.median():.1f}")
print(f"Group 1 (n={len(g1)}): mean={mean1:.2f}, SEM={sem1:.2f}, median={g1.median():.1f}")
print(f"Mann-Whitney U={u_stat:.1f}, p={p_mw:.4g}")
print(f"Welch t={t_stat:.3f}, p={p_t:.4g}")

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.bar(["target = 0", "target = 1"], [mean0, mean1], yerr=[sem0, sem1], capsize=6, alpha=0.75, edgecolor="black")
ax.set_ylabel("Mean thalach (± SEM)")
ax.set_title("Max Heart Rate (thalach) by Target Group")
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("thalach_by_target.png", dpi=150)
plt.close()

# Task 5: age vs thalach
sub_at = df[["age", "thalach"]].dropna()
rho, p_sp = stats.spearmanr(sub_at["age"], sub_at["thalach"])
r_p, p_pr = stats.pearsonr(sub_at["age"], sub_at["thalach"])

print("\n=== Task 5: age vs thalach ===")
print(f"Spearman rho={rho:.4f}, p={p_sp:.4g}")
print(f"Pearson r={r_p:.4f}, p={p_pr:.4g}")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(sub_at["age"], sub_at["thalach"], alpha=0.6, edgecolor="k", s=30)
m, b = np.polyfit(sub_at["age"], sub_at["thalach"], 1)
x_line = np.linspace(sub_at["age"].min(), sub_at["age"].max(), 100)
ax.plot(x_line, m * x_line + b, "r--", lw=1.5, label=f"Linear fit (Spearman ρ={rho:.2f})")
ax.set_xlabel("age")
ax.set_ylabel("thalach")
ax.set_title("age vs thalach")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("age_vs_thalach.png", dpi=150)
plt.close()

# Task 6 & 7: chemicals_cancer.csv
chem = pd.read_csv("chemicals_cancer.csv")
print("\n=== Chemicals dataset ===")
print("Columns:", chem.columns.tolist(), "shape:", chem.shape)

target_col = "malignancy_score" if "malignancy_score" in chem.columns else [
    c for c in chem.columns if "malig" in c.lower() or "cancer" in c.lower() or "score" in c.lower()
][0]

print(f"\n=== Task 6: Naive association with '{target_col}' ===")
for col in ["benzene", "cadmium"]:
    if col in chem.columns:
        r_val, p_val = stats.pearsonr(chem[col], chem[target_col])
        rho_val, prho_val = stats.spearmanr(chem[col], chem[target_col])
        print(f"  {col:10s}: Pearson r={r_val:.4f} (p={p_val:.4g}), Spearman rho={rho_val:.4f} (p={prho_val:.4g})")

print("\n=== Task 7: Restricted by pollution_index (40 < pollution_index < 60) ===")
if "pollution_index" in chem.columns:
    mid = chem[(chem["pollution_index"] > 40) & (chem["pollution_index"] < 60)]
    print(f"Subset size: {len(mid)}")
    for col in ["benzene", "cadmium"]:
        if col in mid.columns and len(mid) > 2:
            r_val, p_val = stats.pearsonr(mid[col], mid[target_col])
            rho_val, prho_val = stats.spearmanr(mid[col], mid[target_col])
            print(f"  {col:10s}: Pearson r={r_val:.4f} (p={p_val:.4g}), Spearman rho={rho_val:.4f} (p={prho_val:.4g})")

# Bonus
probs = df["target"].value_counts(normalize=True)
entropy_bits = stats.entropy(probs, base=2)
print("\n=== Bonus: target balance & Shannon entropy ===")
print(probs)
print(f"Shannon entropy (bits): {entropy_bits:.4f} (max for 2 classes = 1.0000)")
