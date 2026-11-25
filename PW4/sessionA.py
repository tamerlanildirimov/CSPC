import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True)
feature_cols = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]

# --- A2: Clean and look ---
raw_df = pd.read_csv("data/concrete.csv")
n_dups = int(raw_df.duplicated().sum())
n_na = int(raw_df.isna().sum().sum())
df = raw_df.drop_duplicates().reset_index(drop=True)

print("=== A2: Cleaning & Summary ===")
print(f"Original shape: {raw_df.shape}, duplicates: {n_dups}, missing values: {n_na}")
print(f"Cleaned shape: {df.shape}")
print(df.describe().T[["min", "50%", "mean", "max", "std"]])

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(df["cement"], df["strength"], alpha=0.45, s=20)
ax.set_xlabel("cement (kg/m^3)")
ax.set_ylabel("strength (MPa)")
ax.set_title("Concrete Strength vs Cement")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("a2_strength_vs_cement.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(df["age"], df["strength"], alpha=0.45, s=20)
ax.set_xlabel("age (day)")
ax.set_ylabel("strength (MPa)")
ax.set_title("Concrete Strength vs Age")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("a2_strength_vs_age.png", dpi=150)
plt.close()

X = df[feature_cols]
y = df["strength"]

# --- A3: Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\n=== A3: Train/Test Split ===")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")


def adj_r2(r2, n, p):
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)


# --- A4: Linear regression ---
lin = LinearRegression(fit_intercept=True)
lin.fit(X_train, y_train)
pred_tr = lin.predict(X_train)
pred_te = lin.predict(X_test)

rmse_tr = np.sqrt(mean_squared_error(y_train, pred_tr))
rmse_te = np.sqrt(mean_squared_error(y_test, pred_te))
mae_te = mean_absolute_error(y_test, pred_te)
r2_tr = r2_score(y_train, pred_tr)
r2_te = r2_score(y_test, pred_te)
ar2_tr = adj_r2(r2_tr, len(X_train), X_train.shape[1])

print("\n=== A4: Linear Regression ===")
print(f"Intercept: {lin.intercept_:.4f} MPa")
for col, coef in zip(feature_cols, lin.coef_):
    unit = "MPa/day" if col == "age" else "MPa/(kg/m^3)"
    print(f"  {col:14s}: {coef:+.6f} {unit}")
print(
    f"Train RMSE={rmse_tr:.4f}, Test RMSE={rmse_te:.4f}, Test MAE={mae_te:.4f}, "
    f"Train R2={r2_tr:.4f}, Adj R2={ar2_tr:.4f}, Test R2={r2_te:.4f}"
)

residuals_te = y_test - pred_te
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(X_test["age"], residuals_te, alpha=0.6, s=25)
ax.axhline(0, color="red", linestyle="--", lw=1.2)
ax.set_xscale("log")
ax.set_xlabel("age (day, log scale)")
ax.set_ylabel("Residual (y_test - y_pred, MPa)")
ax.set_title("Test Residuals vs Age (log scale)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("a4_residuals_vs_age.png", dpi=150)
plt.close()

# --- A5: Polynomial regression ---
print("\n=== A5: Polynomial Regression ===")
poly_rows = []
for deg in [1, 2, 3, 4]:
    pipe = make_pipeline(
        PolynomialFeatures(degree=deg, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )
    pipe.fit(X_train, y_train)
    p_cnt = pipe[0].n_output_features_
    ptr_rmse = np.sqrt(mean_squared_error(y_train, pipe.predict(X_train)))
    pte_rmse = np.sqrt(mean_squared_error(y_test, pipe.predict(X_test)))
    ptr_r2 = r2_score(y_train, pipe.predict(X_train))
    pte_r2 = r2_score(y_test, pipe.predict(X_test))
    par2 = adj_r2(ptr_r2, len(X_train), p_cnt)
    poly_rows.append((deg, p_cnt, ptr_rmse, pte_rmse, ptr_r2, par2, pte_r2))
    print(
        f"deg={deg}: p={p_cnt:4d}, train_RMSE={ptr_rmse:7.4f}, test_RMSE={pte_rmse:7.4f}, "
        f"train_R2={ptr_r2:.4f}, adj_R2={par2:.4f}, test_R2={pte_r2:.4f}"
    )

# --- A6: Classification (strength >= 40 MPa) ---
y_class = (df["strength"] >= 40).astype(int)
Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

k_values = [1, 3, 5, 7, 15, 25, 51, 101]
knn_tr_acc, knn_te_acc = [], []
for k in k_values:
    clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    clf.fit(Xc_train, c_train)
    knn_tr_acc.append(clf.score(Xc_train, c_train))
    knn_te_acc.append(clf.score(Xc_test, c_test))

print("\n=== A6a: KNN Sweep ===")
for k, tr_a, te_a in zip(k_values, knn_tr_acc, knn_te_acc):
    print(f"K={k:3d}: train_acc={tr_a:.4f}, test_acc={te_a:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(k_values, knn_tr_acc, "o-", label="Train accuracy")
ax.plot(k_values, knn_te_acc, "s-", label="Test accuracy")
ax.set_xscale("log")
ax.set_xticks(k_values)
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.set_xlabel("K (n_neighbors, log scale)")
ax.set_ylabel("Accuracy")
ax.set_title("KNN Accuracy vs K")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("a6_knn_sweep.png", dpi=150)
plt.close()

chosen_k = 7
knn_scaled = make_pipeline(
    StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k)
).fit(Xc_train, c_train)
knn_unscaled = KNeighborsClassifier(n_neighbors=chosen_k).fit(Xc_train, c_train)
print(
    f"\nAt K={chosen_k}: scaled test_acc={knn_scaled.score(Xc_test, c_test):.4f}, "
    f"unscaled test_acc={knn_unscaled.score(Xc_test, c_test):.4f}"
)

split_accs = []
for rs in [0, 1, 2, 3, 4]:
    Xtr_s, Xte_s, ctr_s, cte_s = train_test_split(
        X, y_class, test_size=0.2, random_state=rs, stratify=y_class
    )
    m_s = make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=chosen_k)
    ).fit(Xtr_s, ctr_s)
    split_accs.append(m_s.score(Xte_s, cte_s))
print(
    f"5 splits (rs=0..4) test accuracies: {[round(a, 4) for a in split_accs]}, "
    f"mean={np.mean(split_accs):.4f}, std={np.std(split_accs):.4f}, "
    f"range={np.max(split_accs) - np.min(split_accs):.4f}"
)

# Decision Tree sweep
depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_tr_acc, tree_te_acc, tree_leaves = [], [], []
print("\n=== A6b: Decision Tree Sweep (criterion='entropy') ===")
for d in depths:
    dt = DecisionTreeClassifier(
        criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0
    )
    dt.fit(Xc_train, c_train)
    tr_a = dt.score(Xc_train, c_train)
    te_a = dt.score(Xc_test, c_test)
    leaves = dt.get_n_leaves()
    tree_tr_acc.append(tr_a)
    tree_te_acc.append(te_a)
    tree_leaves.append(leaves)
    print(
        f"max_depth={str(d):4s}: leaves={leaves:3d}, train_acc={tr_a:.4f}, test_acc={te_a:.4f}"
    )

x_idx = np.arange(len(depths))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(x_idx, tree_tr_acc, "o-", label="Train accuracy")
ax.plot(x_idx, tree_te_acc, "s-", label="Test accuracy")
ax.set_xticks(x_idx)
ax.set_xticklabels([str(d) for d in depths])
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision Tree Accuracy vs max_depth")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("a6_tree_sweep.png", dpi=150)
plt.close()

chosen_depth = 4
chosen_tree = DecisionTreeClassifier(
    criterion="entropy", max_depth=chosen_depth, min_samples_leaf=1, random_state=0
).fit(Xc_train, c_train)
print(f"\nTop 2 levels of DecisionTree (max_depth={chosen_depth}):")
print(export_text(chosen_tree, feature_names=list(X.columns), max_depth=2))

# --- A7: Metrics & Thresholds ---
print("=== A7: Classification Metrics & Thresholds ===")
metrics_records = []
for name, model in [(f"KNN(K={chosen_k})", knn_scaled), (f"Tree(d={chosen_depth})", chosen_tree)]:
    preds = model.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, preds).ravel()
    acc = accuracy_score(c_test, preds)
    prec = precision_score(c_test, preds)
    rec = recall_score(c_test, preds)
    f1 = f1_score(c_test, preds)
    metrics_records.append(
        {
            "model": name,
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    )
    print(
        f"{name:14s}: TP={tp}, FP={fp}, FN={fn}, TN={tn} | "
        f"acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, f1={f1:.4f}"
    )

pd.DataFrame(metrics_records).to_csv("results/A_metrics.csv", index=False)

proba_tree = chosen_tree.predict_proba(Xc_test)[:, 1]
print("\nThreshold sweep on chosen_tree (proba >= t):")
for thr in [0.3, 0.5, 0.7, 0.9]:
    p_thr = (proba_tree >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, p_thr).ravel()
    prec = precision_score(c_test, p_thr, zero_division=0)
    rec = recall_score(c_test, p_thr, zero_division=0)
    print(
        f"  t={thr:.1f}: TN={tn:2d}, FP={fp:2d}, FN={fn:2d}, TP={tp:2d} | "
        f"precision={prec:.4f}, recall={rec:.4f}"
    )

# --- A8: Feature Importance ---
std_pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
std_coefs = std_pipe[-1].coef_
tree_imp = chosen_tree.feature_importances_
perm_knn = permutation_importance(
    knn_scaled, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)
perm_tree = permutation_importance(
    chosen_tree, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0
)

imp_df = pd.DataFrame(
    {
        "feature": feature_cols,
        "raw_coef": lin.coef_,
        "std_coef": std_coefs,
        "tree_importance": tree_imp,
        "perm_knn_mean": perm_knn.importances_mean,
        "perm_tree_mean": perm_tree.importances_mean,
    }
)
print("\n=== A8: Feature Importance Table ===")
print(imp_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].barh(feature_cols, std_coefs)
axes[0].set_title("Standardised Coefs (MPa / SD)")
axes[0].grid(True, axis="x", alpha=0.3)

axes[1].barh(feature_cols, tree_imp)
axes[1].set_title(f"Tree Importance (d={chosen_depth})")
axes[1].grid(True, axis="x", alpha=0.3)

axes[2].barh(feature_cols, perm_tree.importances_mean)
axes[2].set_title("Permutation Importance (Tree, F1)")
axes[2].grid(True, axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("a8_feature_importance.png", dpi=150)
plt.close()

# --- Bonus: Physics-informed features ---
X_log_age = X.copy()
X_log_age["age"] = np.log(X_log_age["age"])
Xtr_la, Xte_la, ytr_la, yte_la = train_test_split(
    X_log_age, y, test_size=0.2, random_state=42
)
m_la = LinearRegression().fit(Xtr_la, ytr_la)
r2_te_la = r2_score(yte_la, m_la.predict(Xte_la))
rmse_te_la = np.sqrt(mean_squared_error(yte_la, m_la.predict(Xte_la)))

X_wb = X_log_age.copy()
binder = X_wb["cement"] + X_wb["slag"] + X_wb["ash"]
X_wb["w_b_ratio"] = np.where(binder > 0, X_wb["water"] / binder, 0.0)
X_wb = X_wb.drop(columns=["water"])
Xtr_wb, Xte_wb, ytr_wb, yte_wb = train_test_split(
    X_wb, y, test_size=0.2, random_state=42
)
m_wb = LinearRegression().fit(Xtr_wb, ytr_wb)
r2_te_wb = r2_score(yte_wb, m_wb.predict(Xte_wb))
rmse_te_wb = np.sqrt(mean_squared_error(yte_wb, m_wb.predict(Xte_wb)))

print("\n=== Bonus: Domain Knowledge Features ===")
print(
    f"Linear + log(age) (p={X_log_age.shape[1]}): "
    f"test_R2={r2_te_la:.4f}, test_RMSE={rmse_te_la:.4f}"
)
print(
    f"Linear + log(age) + w/b (p={X_wb.shape[1]}): "
    f"test_R2={r2_te_wb:.4f}, test_RMSE={rmse_te_wb:.4f}"
)
