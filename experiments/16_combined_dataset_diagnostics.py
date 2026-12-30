"""
Script 16: Combined fruit dataset diagnostics.

This script is exploratory only. It does not remove observations, alter
features, or modify the combined dataset.

Outputs:
- combined_brix_summary.csv
- combined_brix_bins.csv
- combined_spectral_outlier_flags.csv
- combined_diagnostics_report.txt
- figures/combined_brix_distribution.png
- figures/combined_brix_by_fruit.png
- figures/combined_spectral_pca.png
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L",
]


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Combined dataset not found: {DATA_FILE}\n"
            "Run Script 15 first."
        )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATA_FILE)

    required = ["fruit_type", "variety", "brix", "group_id"] + CHANNELS
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data["brix"] = pd.to_numeric(data["brix"], errors="coerce")
    for channel in CHANNELS:
        data[channel] = pd.to_numeric(data[channel], errors="coerce")

    # ---------------------------------------------------------------
    # 1. Brix descriptive statistics
    # ---------------------------------------------------------------
    overall = data["brix"].describe()
    by_fruit = (
        data.groupby("fruit_type")["brix"]
        .agg(["count", "mean", "std", "min", "median", "max"])
    )
    by_variety = (
        data.groupby(["fruit_type", "variety"])["brix"]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reset_index()
    )

    brix_summary_file = PROCESSED / "combined_brix_summary.csv"
    by_variety.to_csv(brix_summary_file, index=False)

    # Use common, fixed Brix bins so fruit distributions can be compared.
    bin_edges = [-np.inf, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, np.inf]
    bin_labels = [
        "<=6", "6-8", "8-10", "10-12", "12-14", "14-16",
        "16-18", "18-20", "20-22", "22-24", "24-26", "26-28", ">28"
    ]
    data["brix_bin"] = pd.cut(
        data["brix"], bins=bin_edges, labels=bin_labels, right=True
    )
    brix_bins = (
        data.groupby(["fruit_type", "brix_bin"], observed=False)
        .size()
        .rename("observations")
        .reset_index()
    )
    brix_bins.to_csv(PROCESSED / "combined_brix_bins.csv", index=False)

    # ---------------------------------------------------------------
    # 2. Spectral diagnostics and robust outlier flags
    # ---------------------------------------------------------------
    X = data[CHANNELS].copy()
    medians = X.median()
    mad = (X - medians).abs().median()
    robust_scale = 1.4826 * mad.replace(0, np.nan)
    robust_z = (X - medians) / robust_scale

    # Flag an observation if any channel has |robust z| > 3.5.
    # This is a review flag, not an automatic exclusion criterion.
    channel_flags = robust_z.abs() > 3.5
    outlier_count = channel_flags.sum(axis=1)
    outlier_flags = data[
        [
            "fruit_type", "variety", "brix", "group_id",
            "grouping_confidence", "grouping_review_required",
        ]
    ].copy()
    outlier_flags["channels_flagged"] = outlier_count
    outlier_flags["outlier_flag"] = outlier_count > 0
    outlier_flags["flagged_channels"] = [
        ", ".join(channel_flags.columns[row].tolist())
        for row in channel_flags.to_numpy()
    ]

    outlier_file = PROCESSED / "combined_spectral_outlier_flags.csv"
    outlier_flags.to_csv(outlier_file, index=False)

    # ---------------------------------------------------------------
    # 3. PCA overview of spectral separation
    # ---------------------------------------------------------------
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)
    X_scaled = StandardScaler().fit_transform(X_imputed)
    pca = PCA(n_components=2, random_state=42)
    scores = pca.fit_transform(X_scaled)

    pca_data = pd.DataFrame({
        "PC1": scores[:, 0],
        "PC2": scores[:, 1],
        "fruit_type": data["fruit_type"].values,
    })

    # ---------------------------------------------------------------
    # 4. Figures
    # ---------------------------------------------------------------
    plt.figure()
    plt.hist(data["brix"].dropna(), bins=25)
    plt.xlabel("Brix")
    plt.ylabel("Number of observations")
    plt.title("Combined Brix Distribution")
    plt.tight_layout()
    plt.savefig(FIGURES / "combined_brix_distribution.png", dpi=200)
    plt.close()

    plt.figure()
    fruits = sorted(data["fruit_type"].dropna().unique())
    values = [
        data.loc[data["fruit_type"] == fruit, "brix"].dropna().values
        for fruit in fruits
    ]
    plt.boxplot(values, tick_labels=fruits)
    plt.xlabel("Fruit type")
    plt.ylabel("Brix")
    plt.title("Brix Distribution by Fruit")
    plt.tight_layout()
    plt.savefig(FIGURES / "combined_brix_by_fruit.png", dpi=200)
    plt.close()

    plt.figure()
    for fruit in fruits:
        subset = pca_data[pca_data["fruit_type"] == fruit]
        plt.scatter(subset["PC1"], subset["PC2"], label=fruit, alpha=0.75)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    plt.title("PCA of 18 Spectral Channels")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "combined_spectral_pca.png", dpi=200)
    plt.close()

    # ---------------------------------------------------------------
    # 5. Text report
    # ---------------------------------------------------------------
    fruit_outliers = (
        outlier_flags.groupby("fruit_type")["outlier_flag"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "flagged", "count": "observations"})
    )
    fruit_outliers["flagged_percent"] = (
        fruit_outliers["flagged"] / fruit_outliers["observations"] * 100
    )

    report_lines = [
        "COMBINED FRUIT DATASET DIAGNOSTICS",
        "=" * 42,
        "",
        f"Observations: {len(data)}",
        f"Unique groups: {data['group_id'].nunique()}",
        f"Spectral channels: {len(CHANNELS)}",
        f"Missing Brix values: {int(data['brix'].isna().sum())}",
        f"Missing spectral cells: {int(data[CHANNELS].isna().sum().sum())}",
        "",
        "OVERALL BRIX SUMMARY",
        overall.round(3).to_string(),
        "",
        "BRIX SUMMARY BY FRUIT",
        by_fruit.round(3).to_string(),
        "",
        "BRIX SUMMARY BY VARIETY",
        by_variety.round(3).to_string(index=False),
        "",
        "SPECTRAL OUTLIER FLAGS (ROBUST Z > 3.5)",
        fruit_outliers.round(2).to_string(),
        "",
        "PCA EXPLAINED VARIANCE",
        f"PC1: {pca.explained_variance_ratio_[0] * 100:.2f}%",
        f"PC2: {pca.explained_variance_ratio_[1] * 100:.2f}%",
        f"Combined: {pca.explained_variance_ratio_[:2].sum() * 100:.2f}%",
        "",
        "Interpretation note: outlier flags are for investigation only.",
        "No observations were removed or modified by this script.",
        "PCA is descriptive and is not a predictive model.",
        "Apple group IDs remain provisional.",
    ]

    report_file = PROCESSED / "combined_diagnostics_report.txt"
    report_file.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nScript 16 completed: combined dataset diagnostics.")
    print(f"Observations: {len(data)}")
    print(f"Unique groups: {data['group_id'].nunique()}")
    print("\nBrix summary by fruit:")
    print(by_fruit.round(3).to_string())
    print("\nOutlier flags by fruit:")
    print(fruit_outliers.round(2).to_string())
    print(
        "\nPCA explained variance: "
        f"PC1={pca.explained_variance_ratio_[0] * 100:.2f}%, "
        f"PC2={pca.explained_variance_ratio_[1] * 100:.2f}%"
    )
    print("\nSaved:")
    print(f" - {brix_summary_file.relative_to(ROOT)}")
    print(f" - {(PROCESSED / 'combined_brix_bins.csv').relative_to(ROOT)}")
    print(f" - {outlier_file.relative_to(ROOT)}")
    print(f" - {report_file.relative_to(ROOT)}")
    print(" - figures/combined_brix_distribution.png")
    print(" - figures/combined_brix_by_fruit.png")
    print(" - figures/combined_spectral_pca.png")


if __name__ == "__main__":
    main()
