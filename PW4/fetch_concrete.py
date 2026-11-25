import os
import pandas as pd
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)

print("=== Metadata ===")
for k, v in concrete.metadata.items():
    print(f"{k}: {v}")

print("\n=== Variables ===")
print(concrete.variables[["name", "role", "type", "units", "missing_values"]])

X = concrete.data.features.copy()
y = concrete.data.targets.iloc[:, 0].rename("strength")

expected_cols = [
    "cement",
    "slag",
    "ash",
    "water",
    "superplastic",
    "coarse_agg",
    "fine_agg",
    "age",
]
assert list(X.columns) == expected_cols or len(X.columns) == len(expected_cols)
X.columns = expected_cols

os.makedirs("data", exist_ok=True)
df = X.assign(strength=y)
df.to_csv("data/concrete.csv", index=False)
print("\nSaved data/concrete.csv with shape:", df.shape)
