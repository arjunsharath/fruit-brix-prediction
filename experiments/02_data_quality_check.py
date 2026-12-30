
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_FOLDERS = ["Guava", "Mango", "reference"]

# Spectral channel order specified in the project brief
SPECTRAL_CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

# --------------------------------------------------
# 2. INSPECT INDIVIDUAL CSV FILES
# --------------------------------------------------

file_records = []
missing_records = []

for folder_name in DATA_FOLDERS:

    folder_path = DATA_ROOT / folder_name
    csv_files = sorted(folder_path.rglob("*.csv"))

    print(f"\nInspecting {folder_name}: {len(csv_files)} files")

    for file_path in csv_files:

        try:
            df = pd.read_csv(file_path)

            # Basic file information
            record = {
                "dataset": folder_name,
                "filename": file_path.name,
                "rows": len(df),
                "columns": len(df.columns),
                "missing_values": int(df.isna().sum().sum()),
                "duplicate_rows": int(df.duplicated().sum()),
            }

            # Record missing values by column
            missing_counts = df.isna().sum()

            for column, count in missing_counts.items():
                if count > 0:
                    missing_records.append({
                        "dataset": folder_name,
                        "filename": file_path.name,
                        "column": column,
                        "missing_count": int(count)
                    })

            # Check required spectral channels
            missing_channels = [
                col for col in SPECTRAL_CHANNELS
                if col not in df.columns
            ]

            record["missing_spectral_channels"] = ", ".join(
                missing_channels
            )

            # Initialise spectral quality counts
            record["non_numeric_spectral_values"] = 0
            record["nonpositive_spectral_values"] = 0
            record["infinite_spectral_values"] = 0

            if not missing_channels:

                original_spectra = df[SPECTRAL_CHANNELS]

                numeric_spectra = original_spectra.apply(
                    pd.to_numeric, errors="coerce"
                )

                # Values that cannot be interpreted as numbers
                non_numeric = (
                    original_spectra.notna() &
                    numeric_spectra.isna()
                )

                record["non_numeric_spectral_values"] = int(
                    non_numeric.sum().sum()
                )

                # Zero and negative measurements
                record["nonpositive_spectral_values"] = int(
                    (numeric_spectra.le(0)).sum().sum()
                )

                # Infinite readings
                record["infinite_spectral_values"] = int(
                    np.isinf(
                        numeric_spectra.to_numpy(dtype=float)
                    ).sum()
                )

            # Check Brix consistency for fruit samples
            if folder_name in ["Guava", "Mango"]:

                if "brix_value" in df.columns:

                    brix = pd.to_numeric(
                        df["brix_value"], errors="coerce"
                    )

                    unique_brix = brix.dropna().nunique()

                    record["brix_unique_values"] = unique_brix
                    record["brix_missing_values"] = int(brix.isna().sum())

                    record["brix_constant"] = (
                        unique_brix == 1 and brix.notna().all()
                    )

                else:
                    record["brix_unique_values"] = None
                    record["brix_missing_values"] = None
                    record["brix_constant"] = None

            else:
                record["brix_unique_values"] = None
                record["brix_missing_values"] = None
                record["brix_constant"] = None

            file_records.append(record)

        except Exception as error:

            file_records.append({
                "dataset": folder_name,
                "filename": file_path.name,
                "read_error": str(error)
            })

# --------------------------------------------------
# 3. CREATE AUDIT REPORTS
# --------------------------------------------------

quality_df = pd.DataFrame(file_records)
missing_df = pd.DataFrame(missing_records)

quality_path = OUTPUT_DIR / "file_quality_report.csv"
missing_path = OUTPUT_DIR / "missing_values_report.csv"

quality_df.to_csv(quality_path, index=False)
missing_df.to_csv(missing_path, index=False)

# --------------------------------------------------
# 4. DISPLAY SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("DATA QUALITY ASSESSMENT SUMMARY")
print("=" * 65)

print(f"\nTotal CSV files inspected: {len(quality_df)}")

for folder_name in DATA_FOLDERS:

    subset = quality_df[
        quality_df["dataset"] == folder_name
    ]

    print(f"\n{folder_name.upper()}")
    print("-" * 40)

    print(f"Files inspected: {len(subset)}")

    if "read_error" in subset.columns:
        print(
            f"Files with read errors: "
            f"{subset['read_error'].notna().sum()}"
        )

    print(
        f"Files with missing values: "
        f"{(subset['missing_values'] > 0).sum()}"
    )

    print(
        f"Files with duplicate rows: "
        f"{(subset['duplicate_rows'] > 0).sum()}"
    )

    print(
        f"Files not containing 30 rows: "
        f"{(subset['rows'] != 30).sum()}"
    )

    print(
        f"Files with missing spectral channels: "
        f"{subset['missing_spectral_channels'].fillna('').ne('').sum()}"
    )

    print(
        f"Files with nonpositive spectral values: "
        f"{(subset['nonpositive_spectral_values'] > 0).sum()}"
    )

    if folder_name in ["Guava", "Mango"]:

        print(
            f"Files with inconsistent Brix: "
            f"{(subset['brix_constant'] == False).sum()}"
        )

        print(
            f"Files with missing Brix readings: "
            f"{(subset['brix_missing_values'] > 0).sum()}"
        )

print("\n" + "=" * 65)
print("REPORTS SAVED")
print("=" * 65)

print(quality_path)
print(missing_path)
