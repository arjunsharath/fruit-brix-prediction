
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "subsample_raw_mean_spectra.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load consolidated data
df = pd.read_csv(DATA_PATH)
df["brix_value"] = pd.to_numeric(df["brix_value"], errors="coerce")

required = [
    "fruit_type", "harmonised_variety",
    "fruit_id", "brix_value"
]

if df[required].isna().any().any():
    raise ValueError("Missing values found in required EDA columns.")

# Identify physical fruits correctly
fruit_groups = [
    "fruit_type", "harmonised_variety", "fruit_id"
]

print("=" * 65)
print("BRIX EXPLORATORY DATA ANALYSIS")
print("=" * 65)

print("\nDataset shape:", df.shape)
print("Subsamples:", len(df))
print("Physical fruits:", df[fruit_groups].drop_duplicates().shape[0])

# --------------------------------------------------
# 1. SUBSAMPLE-LEVEL STATISTICS
# --------------------------------------------------

subsample_summary = (
    df.groupby(["fruit_type", "harmonised_variety"])
    .agg(
        subsamples=("brix_value", "count"),
        physical_fruits=("fruit_id", "nunique"),
        mean_brix=("brix_value", "mean"),
        median_brix=("brix_value", "median"),
        std_brix=("brix_value", "std"),
        minimum=("brix_value", "min"),
        maximum=("brix_value", "max")
    )
    .reset_index()
    .round(3)
)

print("\nSUBSAMPLE-LEVEL STATISTICS")
print(subsample_summary.to_string(index=False))

subsample_summary.to_csv(
    OUTPUT_DIR / "brix_summary_subsample_level.csv",
    index=False
)

# --------------------------------------------------
# 2. PHYSICAL FRUIT-LEVEL STATISTICS
# --------------------------------------------------

fruit_level = (
    df.groupby(fruit_groups, as_index=False)
    .agg(
        mean_fruit_brix=("brix_value", "mean"),
        number_of_subsamples=("brix_value", "count")
    )
)

fruit_summary = (
    fruit_level.groupby(["fruit_type", "harmonised_variety"])
    .agg(
        physical_fruits=("mean_fruit_brix", "count"),
        mean_brix=("mean_fruit_brix", "mean"),
        median_brix=("mean_fruit_brix", "median"),
        std_brix=("mean_fruit_brix", "std"),
        minimum=("mean_fruit_brix", "min"),
        maximum=("mean_fruit_brix", "max")
    )
    .reset_index()
    .round(3)
)

print("\nPHYSICAL FRUIT-LEVEL STATISTICS")
print(fruit_summary.to_string(index=False))

fruit_summary.to_csv(
    OUTPUT_DIR / "brix_summary_fruit_level.csv",
    index=False
)

# --------------------------------------------------
# 3. DISTRIBUTION BY FRUIT TYPE
# --------------------------------------------------

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, fruit_type in zip(axes, ["Guava", "Mango"]):

    subset = df[df["fruit_type"] == fruit_type]

    sns.histplot(
        data=subset,
        x="brix_value",
        bins=20,
        kde=True,
        ax=ax
    )

    ax.axvline(
        subset["brix_value"].mean(),
        linestyle="--",
        label="Mean"
    )

    ax.set_title(f"{fruit_type} Brix Distribution")
    ax.set_xlabel("Brix (°Brix)")
    ax.set_ylabel("Number of subsamples")
    ax.legend()

fig.suptitle("Brix Distribution by Fruit Type")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "brix_distribution_by_fruit_type.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# --------------------------------------------------
# 4. COMPARISON BY VARIETY
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for ax, fruit_type in zip(axes, ["Guava", "Mango"]):

    subset = df[df["fruit_type"] == fruit_type]

    order = sorted(subset["harmonised_variety"].unique())

    sns.boxplot(
        data=subset,
        x="harmonised_variety",
        y="brix_value",
        order=order,
        ax=ax
    )

    sns.stripplot(
        data=subset,
        x="harmonised_variety",
        y="brix_value",
        order=order,
        color="black",
        alpha=0.35,
        size=2.5,
        ax=ax
    )

    ax.set_title(f"{fruit_type} Brix by Variety")
    ax.set_xlabel("Variety")
    ax.set_ylabel("Brix (°Brix)")
    ax.tick_params(axis="x", rotation=25)

fig.suptitle("Brix Variation Across Fruit Varieties")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "brix_comparison_by_variety.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nEDA FILES GENERATED")
print("brix_summary_subsample_level.csv")
print("brix_summary_fruit_level.csv")
print("brix_distribution_by_fruit_type.png")
print("brix_comparison_by_variety.png")

print("\nBrix analysis completed.")
