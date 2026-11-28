
from pathlib import Path
import pandas as pd

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Original datasets are in the parent directory
DATA_ROOT = PROJECT_ROOT.parent

folders = ["Guava", "Mango", "reference"]

total_files = 0

print("=" * 65)
print("FRUIT BRIX PREDICTION - DATASET INVENTORY")
print("=" * 65)

print(f"\nDataset location: {DATA_ROOT}")

for folder in folders:

    folder_path = DATA_ROOT / folder

    print(f"\n{'=' * 50}")
    print(f"{folder.upper()} DATASET")
    print("=" * 50)

    csv_files = sorted(folder_path.rglob("*.csv"))

    print(f"Total CSV files: {len(csv_files)}")

    total_files += len(csv_files)

    print("\nFirst 5 filenames:")

    for file in csv_files[:5]:
        print(f"  {file.name}")

    if csv_files:
        df = pd.read_csv(csv_files[0])

        print("\nSample CSV structure:")
        print(f"Filename: {csv_files[0].name}")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")

        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

print("\n" + "=" * 65)
print(f"TOTAL CSV FILES: {total_files}")
print("=" * 65)
