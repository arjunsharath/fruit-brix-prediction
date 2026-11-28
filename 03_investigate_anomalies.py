
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent

CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

ANOMALIES = [
    ("Guava", "Indian__fruit_0160__subsample_01.csv"),
    ("Guava", "Indian__fruit_0160__subsample_02.csv"),
    ("Mango", "Neelam__fruit_0044__subsample_02.csv")
]

for folder, filename in ANOMALIES:

    file_path = DATA_ROOT / folder / filename
    df = pd.read_csv(file_path)

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    print(f"Dataset: {folder}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    if "brix_value" in df.columns:
        print("\nBrix values:")
        print(df["brix_value"].value_counts(dropna=False))

    # Inspect reading identifiers and acquisition metadata
    metadata_columns = [
        "row_number", "reading_id", "received_at",
        "device_id", "channel_id", "brix_value"
    ]

    available = [
        c for c in metadata_columns if c in df.columns
    ]

    print("\nReading metadata:")
    print(df[available].to_string(index=False))

    # Inspect spectral measurements
    spectra = df[CHANNELS].apply(pd.to_numeric, errors="coerce")

    zeros = (spectra == 0).sum().sum()
    negatives = (spectra < 0).sum().sum()

    print("\nSpectral quality:")
    print(f"Zero readings: {zeros}")
    print(f"Negative readings: {negatives}")

    print("\nPer-channel statistics:")
    print(
        spectra.describe().round(4).to_string()
    )

    if zeros + negatives > 0:

        print("\nExact nonpositive readings:")

        for row_idx, channel_idx in zip(
            *np.where(spectra.to_numpy() <= 0)
        ):
            channel = CHANNELS[channel_idx]
            value = spectra.iloc[row_idx, channel_idx]

            row_number = (
                df.iloc[row_idx]["row_number"]
                if "row_number" in df.columns
                else row_idx
            )

            print(
                f"Row {row_number}, "
                f"Channel {channel}, "
                f"Value {value}"
            )

    # Check row identifier continuity
    if "row_number" in df.columns:
        print("\nRow number checks:")
        print(df["row_number"].tolist())

    if "reading_id" in df.columns:
        print(
            "Unique reading IDs:",
            df["reading_id"].nunique()
        )

print("\nAnomaly investigation completed.")
