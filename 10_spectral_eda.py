"""Summarise and plot raw and white-referenced spectra."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "subsample_analysis_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
WAVELENGTHS = {"A":410,"B":435,"C":460,"D":485,"E":510,"F":535,"G":560,"H":585,"R":610,"I":645,"S":680,"J":705,"T":730,"U":760,"V":810,"W":860,"K":900,"L":940}


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Corrected dataset not found: {DATA_PATH}. Run 09_spectral_reference_correction.py first.")
    df = pd.read_csv(DATA_PATH)
    raw_cols = CHANNELS
    corr_cols = [f"A_W_{c}" for c in CHANNELS]
    rows = []
    for label, cols in [("raw_mean_intensity", raw_cols), ("white_referenced_AW", corr_cols)]:
        for ch, col in zip(CHANNELS, cols):
            vals = pd.to_numeric(df[col], errors="coerce")
            rows.append({"feature_set": label, "channel": ch, "wavelength_nm": WAVELENGTHS[ch],
                         "valid_values": int(vals.notna().sum()), "missing_values": int(vals.isna().sum()),
                         "mean": vals.mean(), "std": vals.std(), "minimum": vals.min(), "maximum": vals.max(),
                         "negative_values": int((vals < 0).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "spectral_channel_summary.csv", index=False)

    # Plot mean spectrum across subsamples, separately by fruit type.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, feature_set, cols, title in [
        (axes[0], "raw", raw_cols, "Raw mean intensity"),
        (axes[1], "white-referenced", corr_cols, "White-referenced optical density")]:
        for fruit_type, group in df.groupby("fruit_type"):
            means = [pd.to_numeric(group[c], errors="coerce").mean() for c in cols]
            ax.plot([WAVELENGTHS[c] for c in CHANNELS], means, marker="o", label=fruit_type)
        ax.set_title(title)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Mean feature value")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "raw_vs_white_referenced_spectra.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Channel-wise association with Brix. Descriptive only, not a feature-selection step.
    corr_rows = []
    for label, cols in [("raw_mean_intensity", raw_cols), ("white_referenced_AW", corr_cols)]:
        for ch, col in zip(CHANNELS, cols):
            pair = df[[col, "brix_value"]].apply(pd.to_numeric, errors="coerce").dropna()
            corr = pair[col].corr(pair["brix_value"]) if len(pair) > 2 else np.nan
            corr_rows.append({"feature_set": label, "channel": ch, "wavelength_nm": WAVELENGTHS[ch], "pearson_r_with_brix": corr, "n": len(pair)})
    pd.DataFrame(corr_rows).to_csv(OUTPUT_DIR / "spectral_brix_correlations.csv", index=False)
    print("Saved spectral_channel_summary.csv")
    print("Saved spectral_brix_correlations.csv")
    print("Saved figures/raw_vs_white_referenced_spectra.png")
    print("Rows in analysis dataset:", len(df))
    print("Rows with at least one missing white-referenced channel:", int(df[corr_cols].isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
