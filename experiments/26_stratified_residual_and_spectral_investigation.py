"""
26_stratified_residual_and_spectral_investigation.py

Investigates whether residual patterns persist within fruit varieties and
whether the largest-error physical-fruit groups have unusual spectra.

Inputs:
- data/processed/residual_diagnostics_all_predictions.csv (Script 25)
- data/processed/combined_fruit_dataset.csv (spectral features)

No model is fitted, no observations are removed, and no new predictions
are generated. Residual = actual Brix - OOF predicted Brix.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

RESIDUAL_PATH = PROCESSED / "residual_diagnostics_all_predictions.csv"
DATA_PATH = PROCESSED / "combined_fruit_dataset.csv"
FIGURES.mkdir(parents=True, exist_ok=True)

TARGET = "brix"
GROUP = "group_id"
FRUIT = "fruit_type"
VARIETY = "variety"
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R",
            "I", "S", "J", "T", "U", "V", "W", "K", "L"]

for path in [RESIDUAL_PATH, DATA_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

res = pd.read_csv(RESIDUAL_PATH)
spectra = pd.read_csv(DATA_PATH)

required_res = [TARGET, GROUP, FRUIT, VARIETY, "oof_prediction", "residual",
                "absolute_error"]
required_spec = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
for label, frame, required in [
    ("Residual file", res, required_res),
    ("Combined dataset", spectra, required_spec)
]:
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")

res = res[required_res].copy()
spectra = spectra[required_spec].copy()

for col in [TARGET, "oof_prediction", "residual", "absolute_error"]:
    res[col] = pd.to_numeric(res[col], errors="coerce")
for col in [TARGET] + CHANNELS:
    spectra[col] = pd.to_numeric(spectra[col], errors="coerce")

res = res.dropna(subset=[TARGET, GROUP, FRUIT, VARIETY, "residual"])
spectra = spectra.dropna(subset=[GROUP, FRUIT, VARIETY])

# Use the same fixed Brix bands as Script 25 for direct comparability.
edges = [-np.inf, 8, 10, 12, 14, 16, 18, 22, 26, np.inf]
labels = ["<=8", "8–10", "10–12", "12–14", "14–16",
          "16–18", "18–22", "22–26", ">26"]
res["brix_bin"] = pd.cut(
    res[TARGET], bins=edges, labels=labels,
    right=True, include_lowest=True
)

def residual_summary(part):
    r = part["residual"].to_numpy(dtype=float)
    ae = np.abs(r)
    return {
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        "mean_residual_bias": np.mean(r),
        "mae": np.mean(ae),
        "rmse": np.sqrt(np.mean(r ** 2)),
        "within_1_brix_pct": np.mean(ae <= 1) * 100,
        "underprediction_pct": np.mean(r > 0) * 100,
        "overprediction_pct": np.mean(r < 0) * 100,
    }

# A. Fruit × variety × actual Brix range.
strat_rows = []
for (fruit, variety, brix_bin), part in res.groupby(
    [FRUIT, VARIETY, "brix_bin"], observed=True
):
    strat_rows.append({
        FRUIT: fruit,
        VARIETY: variety,
        "actual_brix_bin": str(brix_bin),
        **residual_summary(part)
    })
stratified = pd.DataFrame(strat_rows)
if not stratified.empty:
    stratified = stratified.sort_values([FRUIT, VARIETY, "actual_brix_bin"])

# B. Variety-level overall residual metrics for context.
variety_rows = []
for (fruit, variety), part in res.groupby([FRUIT, VARIETY]):
    variety_rows.append({
        FRUIT: fruit,
        VARIETY: variety,
        **residual_summary(part)
    })
variety_summary = pd.DataFrame(variety_rows).sort_values([FRUIT, VARIETY])

# C. Aggregate spectra and predictions to physical-fruit group level.
# The original rows are subsample-level observations. Averaging within group
# avoids counting multiple subsamples as independent physical fruits.
group_pred = (
    res.groupby([FRUIT, VARIETY, GROUP], as_index=False)
       .agg(
           n_subsamples=(TARGET, "size"),
           actual_brix=(TARGET, "mean"),
           predicted_brix=("oof_prediction", "mean"),
           mean_subsample_abs_error=("absolute_error", "mean"),
       )
)
group_pred["group_residual"] = (
    group_pred["actual_brix"] - group_pred["predicted_brix"]
)
group_pred["group_absolute_error"] = group_pred["group_residual"].abs()

group_spectra = (
    spectra.groupby([FRUIT, VARIETY, GROUP], as_index=False)[CHANNELS]
           .mean()
)
group_data = group_pred.merge(
    group_spectra, on=[FRUIT, VARIETY, GROUP], how="left",
    validate="one_to_one"
)

if group_data[CHANNELS].isna().all(axis=None):
    raise ValueError("No spectral values could be joined to group predictions.")

# D. Identify high-error groups and compare each with same-variety peers
# in a broad +/- 2 °Brix neighbourhood. This is descriptive only.
group_data["brix_bin"] = pd.cut(
    group_data["actual_brix"], bins=edges, labels=labels,
    right=True, include_lowest=True
)
group_data = group_data.sort_values(
    "group_absolute_error", ascending=False
).reset_index(drop=True)
top_groups = group_data.head(25).copy()

peer_rows = []
for _, target_row in top_groups.iterrows():
    peers = group_data[
        (group_data[FRUIT] == target_row[FRUIT]) &
        (group_data[VARIETY] == target_row[VARIETY]) &
        (group_data[GROUP] != target_row[GROUP]) &
        ((group_data["actual_brix"] - target_row["actual_brix"]).abs() <= 2.0)
    ].copy()

    result = {
        FRUIT: target_row[FRUIT],
        VARIETY: target_row[VARIETY],
        GROUP: target_row[GROUP],
        "actual_brix": target_row["actual_brix"],
        "predicted_brix": target_row["predicted_brix"],
        "group_residual": target_row["group_residual"],
        "group_absolute_error": target_row["group_absolute_error"],
        "peer_groups_within_2_brix": len(peers),
    }

    if len(peers) >= 3:
        # Channel-wise peer z-scores. A value's sign indicates above/below
        # the peer mean; magnitude is measured in peer standard deviations.
        z_values = []
        for channel in CHANNELS:
            peer_mean = peers[channel].mean()
            peer_sd = peers[channel].std(ddof=1)
            if pd.notna(peer_sd) and peer_sd > 1e-12:
                z_values.append(
                    abs((target_row[channel] - peer_mean) / peer_sd)
                )
        result["mean_abs_channel_peer_z"] = (
            float(np.mean(z_values)) if z_values else np.nan
        )
        result["channels_abs_peer_z_gt_2"] = int(
            sum(z > 2 for z in z_values)
        )
        result["peer_comparison_status"] = "Compared: at least 3 peers"
    else:
        result["mean_abs_channel_peer_z"] = np.nan
        result["channels_abs_peer_z_gt_2"] = np.nan
        result["peer_comparison_status"] = "Insufficient same-variety peers"

    peer_rows.append(result)

peer_comparison = pd.DataFrame(peer_rows)

# E. For all groups, compute a same-variety spectral deviation summary.
# This helps see whether the worst errors are also spectrally unusual.
all_peer_rows = []
for (fruit, variety), part in group_data.groupby([FRUIT, VARIETY]):
    for idx, row in part.iterrows():
        peers = part[part[GROUP] != row[GROUP]]
        z_values = []
        for channel in CHANNELS:
            sd = peers[channel].std(ddof=1)
            if pd.notna(sd) and sd > 1e-12:
                z_values.append(abs((row[channel] - peers[channel].mean()) / sd))
        all_peer_rows.append({
            FRUIT: fruit,
            VARIETY: variety,
            GROUP: row[GROUP],
            "actual_brix": row["actual_brix"],
            "group_absolute_error": row["group_absolute_error"],
            "mean_abs_spectral_z_within_variety": (
                float(np.mean(z_values)) if z_values else np.nan
            ),
            "channels_abs_spectral_z_gt_2": int(sum(z > 2 for z in z_values)),
        })
spectral_deviation = pd.DataFrame(all_peer_rows)

# F. Correlation is not used as a causal claim; this is a descriptive check
# of whether larger group errors tend to accompany spectral unusualness.
valid_corr = spectral_deviation.dropna(
    subset=["group_absolute_error", "mean_abs_spectral_z_within_variety"]
)
if len(valid_corr) >= 3:
    error_spectral_spearman = valid_corr[
        ["group_absolute_error", "mean_abs_spectral_z_within_variety"]
    ].corr(method="spearman").iloc[0, 1]
else:
    error_spectral_spearman = np.nan

# Save outputs.
tables = {
    "stratified_residuals_fruit_variety_brix.csv": stratified,
    "stratified_residuals_variety_summary.csv": variety_summary,
    "stratified_residuals_group_level.csv": group_data,
    "stratified_residuals_top_25_group_peer_comparison.csv": peer_comparison,
    "stratified_residuals_spectral_deviation_all_groups.csv": spectral_deviation,
}
for filename, table in tables.items():
    table.to_csv(PROCESSED / filename, index=False)

# Plot 1: heatmap-like grid of mean residual by variety and Brix band.
if not stratified.empty:
    pivot = stratified.pivot_table(
        index=[FRUIT, VARIETY],
        columns="actual_brix_bin",
        values="mean_residual_bias",
        observed=False
    )
    plt.figure(figsize=(12, max(4, 0.65 * len(pivot))))
    image = plt.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="coolwarm")
    plt.colorbar(image, label="Mean residual (actual − predicted), °Brix")
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    plt.yticks(
        range(len(pivot.index)),
        [f"{fruit} — {variety}" for fruit, variety in pivot.index]
    )
    plt.title("Mean residual by fruit variety and actual Brix range")
    plt.tight_layout()
    plt.savefig(FIGURES / "stratified_residual_bias_heatmap.png", dpi=200)
    plt.close()

# Plot 2: group absolute error against spectral deviation within variety.
plt.figure(figsize=(8, 5))
plt.scatter(
    spectral_deviation["mean_abs_spectral_z_within_variety"],
    spectral_deviation["group_absolute_error"],
    alpha=0.7
)
plt.xlabel("Mean absolute spectral z-score within variety")
plt.ylabel("Group-level absolute prediction error (°Brix)")
plt.title("Group prediction error vs within-variety spectral deviation")
plt.tight_layout()
plt.savefig(FIGURES / "group_error_vs_spectral_deviation.png", dpi=200)
plt.close()

# Plot 3: group-level error distribution by fruit and variety.
plot_parts, plot_labels = [], []
for (fruit, variety), part in group_data.groupby([FRUIT, VARIETY], sort=True):
    plot_parts.append(part["group_absolute_error"].to_numpy())
    plot_labels.append(f"{fruit}\n{variety}")
plt.figure(figsize=(11, 6))
plt.boxplot(plot_parts, tick_labels=plot_labels, showfliers=True)
plt.ylabel("Group-level absolute error (°Brix)")
plt.title("Physical-fruit group errors by variety")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(FIGURES / "group_absolute_error_by_variety.png", dpi=200)
plt.close()

print("\nSCRIPT 26 — STRATIFIED RESIDUAL AND SPECTRAL INVESTIGATION")
print(f"Residual observations: {len(res)}")
print(f"Physical-fruit groups: {group_data[GROUP].nunique()}")
print("\nA. Residual metrics by fruit × variety × actual Brix range")
if stratified.empty:
    print("No stratified groups were available.")
else:
    print(stratified.round(4).to_string(index=False))

print("\nB. Overall metrics by variety")
print(variety_summary.round(4).to_string(index=False))

print("\nC. Top 25 group errors and same-variety, +/-2 Brix peer comparison")
print(peer_comparison.round(4).to_string(index=False))

print("\nD. Spectral deviation vs group error")
print(f"Spearman correlation (descriptive): {error_spectral_spearman:.4f}")
print("This association is descriptive and does not establish causation.")

print("\nSaved tables:")
for filename in tables:
    print(f" - data/processed/{filename}")
print("\nSaved figures:")
print(" - figures/stratified_residual_bias_heatmap.png")
print(" - figures/group_error_vs_spectral_deviation.png")
print(" - figures/group_absolute_error_by_variety.png")

print("\nInterpretation cautions:")
print("- Small variety/Brix segments are unstable; always check counts.")
print("- Spectral peer comparisons are within the same named variety.")
print("- A high spectral deviation is a review flag, not proof of bad data.")
print("- No samples were removed, reweighted, or relabelled.")
print("- All prediction errors still come from Script 23 cross-validation.")
