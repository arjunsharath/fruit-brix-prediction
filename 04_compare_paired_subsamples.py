
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent

files = [
    (
        "Guava",
        "Indian__fruit_0160__subsample_01.csv"
    ),
    (
        "Guava",
        "Indian__fruit_0160__subsample_02.csv"
    ),
    (
        "Mango",
        "Neelam__fruit_0044__subsample_01.csv"
    ),
    (
        "Mango",
        "Neelam__fruit_0044__subsample_02.csv"
    )
]

for folder, filename in files:

    path = DATA_ROOT / folder / filename

    print("\n" + "=" * 65)
    print(filename)
    print("=" * 65)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path)

    print(f"Rows: {len(df)}")
    print(f"Unique Brix values: {df['brix_value'].nunique()}")
    print(f"Brix: {df['brix_value'].unique()}")

    print(
        "Device IDs:",
        df["device_id"].unique()
    )

    print(
        "Channel IDs:",
        df["channel_id"].unique()
    )

    print(
        "Acquisition time:",
        df["received_at"].unique()
    )

    print(
        "Reading ID range:",
        df["reading_id"].min(),
        "to",
        df["reading_id"].max()
    )

    print(
        "Row numbers:",
        df["row_number"].tolist()
    )

    # Additional investigation of Guava channel D
    if folder == "Guava":

        channel_d = pd.to_numeric(
            df["D"], errors="coerce"
        )

        print("\nChannel D analysis:")
        print("Zero readings:", (channel_d == 0).sum())
        print("Positive readings:", (channel_d > 0).sum())
        print("Mean including zeros:", channel_d.mean())
        print(
            "Mean excluding zeros (diagnostic only):",
            channel_d[channel_d > 0].mean()
        )

print("\nPaired subsample comparison completed.")
