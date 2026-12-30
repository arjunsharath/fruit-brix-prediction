"""
25_residual_analysis_original_guava_mango.py

Residual diagnostics for the selected original-scope Guava + Mango model.
Uses the already-generated out-of-fold predictions from Script 23; it does
not refit the model or create new folds.

Selected model: "Spectral + fruit type + variety"
Residual convention: actual - predicted
    positive residual = underprediction
    negative residual = overprediction
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "original_guava_mango_oof_predictions.csv"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Spectral + fruit type + variety"
TARGET = "brix"
GROUP = "group_id"
FRUIT = "fruit_type"
VARIETY = "variety"
PREDICTION = "oof_prediction"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH}. Run Script 23 first."
    )

all_preds = pd.read_csv(DATA_PATH)
required = [TARGET, GROUP, FRUIT, VARIETY, "model", PREDICTION]
missing = [c for c in required if c not in all_preds.columns]
if missing:
    raise ValueError(f"Missing required columns in OOF file: {missing}")

df = all_preds.loc[all_preds["model"] == MODEL_NAME].copy()
if df.empty:
    raise ValueError(f"No rows found for model: {MODEL_NAME}")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df[PREDICTION] = pd.to_numeric(df[PREDICTION], errors="coerce")
df = df.dropna(subset=[TARGET, PREDICTION, GROUP, FRUIT, VARIETY]).copy()

# Positive residual means the model predicted too low.
df["residual"] = df[TARGET] - df[PREDICTION]
df["absolute_error"] = df["residual"].abs()
df["squared_error"] = df["residual"] ** 2
df["prediction_direction"] = np.select(
    [df["residual"] > 1e-9, df["residual"] < -1e-9],
    ["Underpredicted", "Overpredicted"],
    default="Exact"
)

def summarize(part):
    residual = part["residual"].to_numpy()
    absolute = np.abs(residual)
    actual = part[TARGET].to_numpy()
    predicted = part[PREDICTION].to_numpy()
    return {
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        "mean_residual_bias": float(np.mean(residual)),
        "median_residual": float(np.median(residual)),
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "median_absolute_error": float(np.median(absolute)),
        "underprediction_pct": float(np.mean(residual > 1e-9) * 100),
        "overprediction_pct": float(np.mean(residual < -1e-9) * 100),
        "within_1_brix_pct": float(np.mean(absolute <= 1.0) * 100),
        "residual_p05": float(np.quantile(residual, 0.05)),
        "residual_p95": float(np.quantile(residual, 0.95)),
    }

# Overall diagnostics.
overall = pd.DataFrame([{"scope": "All Guava + Mango", **summarize(df)}])

# Fruit and variety breakdowns.
fruit_rows = [
    {"fruit_type": fruit, **summarize(part)}
    for fruit, part in df.groupby(FRUIT)
]
variety_rows = [
    {"fruit_type": fruit, "variety": variety, **summarize(part)}
    for (fruit, variety), part in df.groupby([FRUIT, VARIETY])
]
fruit_metrics = pd.DataFrame(fruit_rows).sort_values("fruit_type")
variety_metrics = pd.DataFrame(variety_rows).sort_values(["fruit_type", "variety"])

# Brix-range diagnostics. Bins are descriptive and use actual Brix values.
bin_edges = [-np.inf, 8, 10, 12, 14, 16, 18, 22, 26, np.inf]
bin_labels = [
    "<=8", "8–10", "10–12", "12–14", "14–16",
    "16–18", "18–22", "22–26", ">26"
]
df["actual_brix_bin"] = pd.cut(
    df[TARGET], bins=bin_edges, labels=bin_labels,
    right=True, include_lowest=True
)
brix_bin_rows = [
    {"actual_brix_bin": str(label), **summarize(part)}
    for label, part in df.groupby("actual_brix_bin", observed=False)
    if len(part)
]
brix_bin_metrics = pd.DataFrame(brix_bin_rows)

# Group-level aggregation: average actual and predicted values within each
# physical-fruit group before calculating group-level errors.
grouped = (
    df.groupby([FRUIT, VARIETY, GROUP], as_index=False)
      .agg(
          number_of_subsamples=(TARGET, "size"),
          actual_brix=(TARGET, "mean"),
          predicted_brix=(PREDICTION, "mean"),
          mean_subsample_absolute_error=("absolute_error", "mean"),
      )
)
grouped["group_residual"] = grouped["actual_brix"] - grouped["predicted_brix"]
grouped["group_absolute_error"] = grouped["group_residual"].abs()
grouped["group_squared_error"] = grouped["group_residual"] ** 2
group_metrics = pd.DataFrame([{
    "groups": len(grouped),
    "mean_group_residual_bias": grouped["group_residual"].mean(),
    "group_level_mae": grouped["group_absolute_error"].mean(),
    "group_level_rmse": np.sqrt(grouped["group_squared_error"].mean()),
    "groups_within_1_brix_pct": (grouped["group_absolute_error"] <= 1).mean() * 100,
}])

# Largest residuals and group errors are flagged for inspection, not deletion.
worst_observations = df.sort_values("absolute_error", ascending=False).head(25)
worst_groups = grouped.sort_values("group_absolute_error", ascending=False).head(25)

# Save tables.
outputs = {
    "residual_overall_summary.csv": overall,
    "residual_metrics_by_fruit.csv": fruit_metrics,
    "residual_metrics_by_variety.csv": variety_metrics,
    "residual_metrics_by_actual_brix_bin.csv": brix_bin_metrics,
    "residual_group_level_summary.csv": group_metrics,
    "residual_group_level_errors.csv": grouped.sort_values(
        "group_absolute_error", ascending=False
    ),
    "residual_worst_25_observations.csv": worst_observations,
    "residual_worst_25_groups.csv": worst_groups,
    "residual_diagnostics_all_predictions.csv": df,
}
for filename, table in outputs.items():
    table.to_csv(OUT_DIR / filename, index=False)

# Figure 1: residual vs predicted Brix, with zero reference.
plt.figure(figsize=(8, 5))
for fruit, part in df.groupby(FRUIT):
    plt.scatter(part[PREDICTION], part["residual"], alpha=0.65, label=fruit)
plt.axhline(0, linestyle="--", linewidth=1)
plt.xlabel("Predicted Brix (°Brix)")
plt.ylabel("Residual: actual − predicted (°Brix)")
plt.title("Residuals vs predicted Brix")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "residuals_vs_predicted_brix.png", dpi=200)
plt.close()

# Figure 2: residual distribution.
plt.figure(figsize=(8, 5))
plt.hist(df["residual"], bins=25, edgecolor="black")
plt.axvline(0, linestyle="--", linewidth=1)
plt.xlabel("Residual: actual − predicted (°Brix)")
plt.ylabel("Number of observations")
plt.title("Distribution of out-of-fold residuals")
plt.tight_layout()
plt.savefig(FIG_DIR / "residual_distribution.png", dpi=200)
plt.close()

# Figure 3: absolute error by variety.
plot_data = [
    part["absolute_error"].to_numpy()
    for _, part in df.groupby([FRUIT, VARIETY], sort=True)
]
plot_labels = [
    f"{fruit}\n{variety}"
    for fruit, variety in df.groupby([FRUIT, VARIETY], sort=True).groups.keys()
]
plt.figure(figsize=(11, 6))
plt.boxplot(plot_data, tick_labels=plot_labels, showfliers=True)
plt.ylabel("Absolute error (°Brix)")
plt.title("Out-of-fold absolute error by fruit variety")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "absolute_error_by_variety.png", dpi=200)
plt.close()

# Figure 4: mean residual by actual Brix bin.
if not brix_bin_metrics.empty:
    plt.figure(figsize=(9, 5))
    plt.bar(
        brix_bin_metrics["actual_brix_bin"].astype(str),
        brix_bin_metrics["mean_residual_bias"]
    )
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("Actual Brix range (°Brix)")
    plt.ylabel("Mean residual: actual − predicted (°Brix)")
    plt.title("Prediction bias across actual Brix ranges")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "mean_residual_by_brix_range.png", dpi=200)
    plt.close()

print("\nRESIDUAL ANALYSIS — ORIGINAL GUAVA + MANGO")
print(f"Selected model: {MODEL_NAME}")
print(f"Observations: {len(df)} | Physical-fruit groups: {df[GROUP].nunique()}")
print("\nOverall summary:")
print(overall.round(4).to_string(index=False))
print("\nBy fruit:")
print(fruit_metrics.round(4).to_string(index=False))
print("\nBy variety:")
print(variety_metrics.round(4).to_string(index=False))
print("\nBy actual Brix range:")
print(brix_bin_metrics.round(4).to_string(index=False))
print("\nGroup-level summary:")
print(group_metrics.round(4).to_string(index=False))
print("\nLargest-error physical-fruit groups (inspect; do not automatically remove):")
print(worst_groups[
    [FRUIT, VARIETY, GROUP, "number_of_subsamples",
     "actual_brix", "predicted_brix", "group_residual", "group_absolute_error"]
].round(4).to_string(index=False))

print("\nSaved CSVs to data/processed/ and figures to figures/:")
for filename in outputs:
    print(f" - data/processed/{filename}")
print(" - figures/residuals_vs_predicted_brix.png")
print(" - figures/residual_distribution.png")
print(" - figures/absolute_error_by_variety.png")
print(" - figures/mean_residual_by_brix_range.png")

print("\nInterpretation reminder:")
print("- Positive residual = underprediction; negative residual = overprediction.")
print("- Group-level errors average subsample predictions within each group_id.")
print("- High-error rows/groups are diagnostic flags, not automatic exclusions.")
print("- These are diagnostics on Script 23 OOF predictions, not a new test set.")
