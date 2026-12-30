
import pandas as pd

df = pd.read_csv("data/processed/subsample_analysis_dataset.csv")

channels = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

features = channels + [f"A_W_{c}" for c in channels]

results = []

for fruit_type, group in df.groupby("fruit_type"):
    for feature in features:
        x = pd.to_numeric(group[feature], errors="coerce")
        y = pd.to_numeric(group["brix_value"], errors="coerce")

        results.append({
            "fruit_type": fruit_type,
            "feature": feature,
            "correlation": x.corr(y),
            "n": x.notna().sum()
        })

results_df = pd.DataFrame(results)

results_df["absolute_correlation"] = results_df["correlation"].abs()

results_df = results_df.sort_values(
    ["fruit_type", "absolute_correlation"],
    ascending=[True, False]
)

print(results_df.to_string(index=False))

results_df.to_csv(
    "data/processed/correlation_by_fruit_type.csv",
    index=False
)

print("\nSaved correlation_by_fruit_type.csv")
