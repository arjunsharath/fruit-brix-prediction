
import pandas as pd

df = pd.read_csv("data/processed/subsample_analysis_dataset.csv")

channels = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

features = channels + [f"A_W_{c}" for c in channels]

results = []

for (fruit_type, variety), group in df.groupby(
    ["fruit_type", "harmonised_variety"]
):
    for feature in features:
        x = pd.to_numeric(group[feature], errors="coerce")
        y = pd.to_numeric(group["brix_value"], errors="coerce")

        results.append({
            "fruit_type": fruit_type,
            "variety": variety,
            "feature": feature,
            "correlation": x.corr(y),
            "n": x.notna().sum(),
            "physical_fruits": group["fruit_id"].nunique()
        })

result_df = pd.DataFrame(results)
result_df["absolute_correlation"] = result_df["correlation"].abs()

result_df = result_df.sort_values(
    ["fruit_type", "variety", "absolute_correlation"],
    ascending=[True, True, False]
)

print(result_df.groupby(
    ["fruit_type", "variety"], sort=False
).head(8).to_string(index=False))

result_df.to_csv(
    "data/processed/correlation_by_variety.csv",
    index=False
)

print("\nSaved correlation_by_variety.csv")
