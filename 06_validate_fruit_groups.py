
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "subsample_raw_mean_spectra.csv"
)

df = pd.read_csv(DATA_PATH)

# Identify a physical fruit using its type,
# harmonised variety and anonymous fruit number.
GROUP_COLUMNS = [
    "fruit_type",
    "harmonised_variety",
    "fruit_id"
]

# One record per physical fruit
fruit_groups = df[GROUP_COLUMNS].drop_duplicates()

print("=" * 60)
print("PHYSICAL FRUIT VALIDATION")
print("=" * 60)

print("\nTotal subsample records:", len(df))
print("Unique physical fruit groups:", len(fruit_groups))

print("\nPhysical fruits by variety:")

fruit_counts = (
    fruit_groups
    .groupby(["fruit_type", "harmonised_variety"])
    .size()
)

print(fruit_counts.to_string())

print("\nSubsamples per physical fruit:")

subsample_counts = (
    df.groupby(GROUP_COLUMNS)
    .size()
)

print(subsample_counts.value_counts().sort_index().to_string())

print("\nFruits with more than two subsamples:")
print((subsample_counts > 2).sum())

print("\nFruit groups with only one subsample:")
print((subsample_counts == 1).sum())

print("\nExpected total physical fruits: 213")

print("\n" + "=" * 60)
