"""
18_brix_outlier_analysis.py

Investigates unusual Brix values within each fruit type and variety.
No observations are removed. Flags are diagnostic only.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

required = {"fruit_type", "variety", "brix", "group_id"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

df["brix"] = pd.to_numeric(df["brix"], errors="coerce")
if df["brix"].isna().any():
    raise ValueError("Missing or non-numeric Brix values found. Resolve before this analysis.")

def robust_z(series):
    median = series.median()
    mad = (series - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return pd.Series(np.nan, index=series.index)
    return 0.6745 * (series - median) / mad

# Fruit-type-level and variety-level robust scores
df["fruitwise_brix_robust_z"] = np.nan
df["varietywise_brix_robust_z"] = np.nan

for _, idx in df.groupby("fruit_type").groups.items():
    df.loc[idx, "fruitwise_brix_robust_z"] = robust_z(df.loc[idx, "brix"])

for _, idx in df.groupby(["fruit_type", "variety"]).groups.items():
    df.loc[idx, "varietywise_brix_robust_z"] = robust_z(df.loc[idx, "brix"])

THRESHOLD = 3.5
df["fruitwise_brix_outlier_flag"] = (
    df["fruitwise_brix_robust_z"].abs() > THRESHOLD
)
df["varietywise_brix_outlier_flag"] = (
    df["varietywise_brix_robust_z"].abs() > THRESHOLD
)

# Descriptive summaries
fruit_summary = (
    df.groupby("fruit_type")["brix"]
    .agg(observations="count", mean="mean", std="std",
         minimum="min", median="median", maximum="max")
    .reset_index()
)

variety_summary = (
    df.groupby(["fruit_type", "variety"])["brix"]
    .agg(observations="count", mean="mean", std="std",
         minimum="min", median="median", maximum="max")
    .reset_index()
)

fruit_flags = (
    df.groupby("fruit_type")
    .agg(
        observations=("brix", "size"),
        fruitwise_flagged=("fruitwise_brix_outlier_flag", "sum"),
        varietywise_flagged=("varietywise_brix_outlier_flag", "sum")
    )
    .reset_index()
)
fruit_flags["fruitwise_flagged_percent"] = (
    100 * fruit_flags["fruitwise_flagged"] / fruit_flags["observations"]
)
fruit_flags["varietywise_flagged_percent"] = (
    100 * fruit_flags["varietywise_flagged"] / fruit_flags["observations"]
)

variety_flags = (
    df.groupby(["fruit_type", "variety"])
    .agg(
        observations=("brix", "size"),
        flagged=("varietywise_brix_outlier_flag", "sum")
    )
    .reset_index()
)
variety_flags["flagged_percent"] = (
    100 * variety_flags["flagged"] / variety_flags["observations"]
)

# Save row-level flags and summaries
df.to_csv(OUT_DIR / "brix_outlier_observation_flags.csv", index=False)
fruit_summary.to_csv(OUT_DIR / "brix_summary_by_fruit.csv", index=False)
variety_summary.to_csv(OUT_DIR / "brix_summary_by_variety.csv", index=False)
fruit_flags.to_csv(OUT_DIR / "brix_outlier_summary_by_fruit.csv", index=False)
variety_flags.to_csv(OUT_DIR / "brix_outlier_summary_by_variety.csv", index=False)

# Plot Brix distributions by fruit type
fruit_order = sorted(df["fruit_type"].unique())
plot_data = [df.loc[df["fruit_type"] == f, "brix"].values for f in fruit_order]

plt.figure(figsize=(9, 5.5))
plt.boxplot(plot_data, tick_labels=fruit_order, showfliers=True)
plt.ylabel("Brix")
plt.xlabel("Fruit type")
plt.title("Brix distribution by fruit type")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "brix_distribution_by_fruit.png", dpi=300)
plt.close()

# Plot Brix distributions by variety, grouped by fruit type labels
labels = [
    f"{row.fruit_type}\n{row.variety}"
    for row in variety_summary.itertuples(index=False)
]
plot_data = [
    df.loc[
        (df["fruit_type"] == row.fruit_type) &
        (df["variety"] == row.variety), "brix"
    ].values
    for row in variety_summary.itertuples(index=False)
]

plt.figure(figsize=(max(11, len(labels) * 1.2), 6))
plt.boxplot(plot_data, tick_labels=labels, showfliers=True)
plt.ylabel("Brix")
plt.title("Brix distribution by fruit variety")
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "brix_distribution_by_variety.png", dpi=300)
plt.close()

print("\nScript 18 completed: Brix outlier investigation.")
print(f"Robust Z-score threshold: {THRESHOLD}")
print("\nBrix summary by fruit:")
print(fruit_summary.round(3).to_string(index=False))
print("\nFruit-wise vs variety-wise Brix outlier flags:")
print(fruit_flags.round(2).to_string(index=False))
print("\nVariety-wise Brix outlier flags:")
print(variety_flags.round(2).to_string(index=False))
print("\nSaved:")
for name in [
    "brix_outlier_observation_flags.csv",
    "brix_summary_by_fruit.csv",
    "brix_summary_by_variety.csv",
    "brix_outlier_summary_by_fruit.csv",
    "brix_outlier_summary_by_variety.csv",
]:
    print(f" - data/processed/{name}")
print(" - figures/brix_distribution_by_fruit.png")
print(" - figures/brix_distribution_by_variety.png")
print("\nNOTE: Brix outlier flags are diagnostic only. No observations were removed.")
