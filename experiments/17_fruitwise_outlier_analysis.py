"""
Script 17: Fruit-wise spectral outlier investigation.

Uses robust Z-scores calculated separately within Apple, Guava and Mango.
This is an investigation tool only: it does not remove or modify samples.

Outputs:
- fruitwise_spectral_outlier_flags.csv
- fruitwise_outlier_summary.csv
- fruitwise_channel_outlier_summary.csv
- figures/fruitwise_outlier_counts.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L",
]
ROBUST_Z_THRESHOLD = 3.5


def robust_z_scores(frame):
    """Calculate channel-wise median/MAD robust Z-scores."""
    median = frame.median()
    mad = (frame - median).abs().median()
    scale = 1.4826 * mad
    scale = scale.replace(0, np.nan)
    return (frame - median) / scale


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing {DATA_FILE}. Run Script 15 before Script 17."
        )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATA_FILE)

    required = ["fruit_type", "variety", "brix", "group_id"] + CHANNELS
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for channel in CHANNELS:
        data[channel] = pd.to_numeric(data[channel], errors="coerce")

    flags = data[
        [
            "fruit_type", "variety", "brix", "group_id",
            "grouping_confidence", "grouping_review_required",
        ]
    ].copy()

    flags["global_flagged_channels"] = 0
    flags["global_outlier_flag"] = False
    flags["fruitwise_flagged_channels"] = 0
    flags["fruitwise_outlier_flag"] = False
    flags["fruitwise_flagged_channels_list"] = ""

    channel_summary_rows = []
    summary_rows = []

    # Global detector, reproduced for comparison.
    global_z = robust_z_scores(data[CHANNELS])
    global_channel_flags = global_z.abs() > ROBUST_Z_THRESHOLD
    flags["global_flagged_channels"] = global_channel_flags.sum(axis=1)
    flags["global_outlier_flag"] = flags["global_flagged_channels"] > 0

    # Fruit-wise detector.
    for fruit, index in data.groupby("fruit_type").groups.items():
        fruit_spectra = data.loc[index, CHANNELS]
        z = robust_z_scores(fruit_spectra)
        channel_flags = z.abs() > ROBUST_Z_THRESHOLD

        flags.loc[index, "fruitwise_flagged_channels"] = (
            channel_flags.sum(axis=1).astype(int)
        )
        flags.loc[index, "fruitwise_outlier_flag"] = (
            channel_flags.any(axis=1).values
        )

        flagged_lists = []
        for _, row in channel_flags.iterrows():
            flagged_lists.append(", ".join(row.index[row.values].tolist()))
        flags.loc[index, "fruitwise_flagged_channels_list"] = flagged_lists

        flagged_rows = channel_flags.any(axis=1)
        summary_rows.append(
            {
                "fruit_type": fruit,
                "observations": len(fruit_spectra),
                "fruitwise_flagged_observations": int(flagged_rows.sum()),
                "fruitwise_flagged_percent": float(flagged_rows.mean() * 100),
                "global_flagged_observations": int(
                    flags.loc[index, "global_outlier_flag"].sum()
                ),
                "global_flagged_percent": float(
                    flags.loc[index, "global_outlier_flag"].mean() * 100
                ),
            }
        )

        for channel in CHANNELS:
            channel_summary_rows.append(
                {
                    "fruit_type": fruit,
                    "channel": channel,
                    "flagged_observations": int(channel_flags[channel].sum()),
                    "observations": len(channel_flags),
                    "flagged_percent": float(
                        channel_flags[channel].mean() * 100
                    ),
                }
            )

    # Save observation-level flags.
    flags["global_only_flag"] = (
        flags["global_outlier_flag"] & ~flags["fruitwise_outlier_flag"]
    )
    flags["fruitwise_only_flag"] = (
        flags["fruitwise_outlier_flag"] & ~flags["global_outlier_flag"]
    )
    flags.to_csv(
        PROCESSED / "fruitwise_spectral_outlier_flags.csv",
        index=False,
    )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        PROCESSED / "fruitwise_outlier_summary.csv",
        index=False,
    )

    channel_summary = pd.DataFrame(channel_summary_rows)
    channel_summary.to_csv(
        PROCESSED / "fruitwise_channel_outlier_summary.csv",
        index=False,
    )

    # Plot global versus fruit-wise percentages.
    x = np.arange(len(summary))
    width = 0.36

    plt.figure()
    plt.bar(
        x - width / 2,
        summary["global_flagged_percent"],
        width,
        label="Global",
    )
    plt.bar(
        x + width / 2,
        summary["fruitwise_flagged_percent"],
        width,
        label="Fruit-wise",
    )
    plt.xticks(x, summary["fruit_type"])
    plt.ylabel("Flagged observations (%)")
    plt.title("Global vs Fruit-wise Spectral Outlier Detection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "fruitwise_outlier_counts.png", dpi=200)
    plt.close()

    print("\nScript 17 completed: fruit-wise outlier investigation.")
    print(f"Robust Z-score threshold: {ROBUST_Z_THRESHOLD}")
    print("\nGlobal vs fruit-wise outlier summary:")
    print(summary.round(2).to_string(index=False))

    print("\nMost frequently flagged channels within each fruit:")
    for fruit in summary["fruit_type"]:
        subset = channel_summary[
            channel_summary["fruit_type"] == fruit
        ].sort_values("flagged_observations", ascending=False)
        print(f"\n{fruit}:")
        print(
            subset.head(6)[
                ["channel", "flagged_observations", "flagged_percent"]
            ].round(2).to_string(index=False)
        )

    print("\nSaved:")
    print(" - data/processed/fruitwise_spectral_outlier_flags.csv")
    print(" - data/processed/fruitwise_outlier_summary.csv")
    print(" - data/processed/fruitwise_channel_outlier_summary.csv")
    print(" - figures/fruitwise_outlier_counts.png")

    print(
        "\nNOTE: Flags indicate unusual channel values within a fruit type. "
        "They are not automatic grounds for deleting observations."
    )


if __name__ == "__main__":
    main()
