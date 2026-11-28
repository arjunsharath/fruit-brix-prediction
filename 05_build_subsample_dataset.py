
from pathlib import Path
import re
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FRUIT_FOLDERS = ["Guava", "Mango"]

CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H",
    "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"
]

FILENAME_PATTERN = re.compile(
    r"^(?P<variety>.+?)__fruit_(?P<fruit_id>\d+)"
    r"__subsample_(?P<subsample_id>\d+)\.csv$",
    re.IGNORECASE
)

# Variety harmonisation based on project instructions
VARIETY_MAP = {
    "white": "White guava",
    "white guava": "White guava",
    "thailand": "Thai guava",
    "thailand guava": "Thai guava",
    "thai guava": "Thai guava",
    "totapuri-3": "Totapuri",
    "totapuri 3": "Totapuri"
}


def harmonise_variety(name):
    cleaned = " ".join(name.replace("_", " ").split())
    return VARIETY_MAP.get(cleaned.lower(), cleaned)


def get_single_value(series):
    values = series.dropna().unique()

    if len(values) == 1:
        return values[0]

    if len(values) == 0:
        return pd.NA

    return pd.NA


# --------------------------------------------------
# 2. PROCESS EACH SUBSAMPLE
# --------------------------------------------------

records = []
errors = []

for fruit_type in FRUIT_FOLDERS:

    folder = DATA_ROOT / fruit_type
    files = sorted(folder.rglob("*.csv"))

    print(f"\nProcessing {fruit_type}: {len(files)} files")

    for file_path in files:

        try:
            match = FILENAME_PATTERN.match(file_path.name)

            if not match:
                errors.append({
                    "filename": file_path.name,
                    "reason": "Filename does not match expected format"
                })
                continue

            df = pd.read_csv(file_path)

            # Extract identifiers from filename
            filename_variety = match.group("variety")
            fruit_id = match.group("fruit_id")
            subsample_id = match.group("subsample_id")

            # Extract original variety metadata
            original_variants = (
                df["variant"].dropna().astype(str).unique()
                if "variant" in df.columns
                else []
            )

            original_variety = " | ".join(original_variants)

            # Harmonised variety
            variety = harmonise_variety(filename_variety)

            # --------------------------------------
            # Target validation
            # --------------------------------------

            if "brix_value" in df.columns:
                brix = pd.to_numeric(
                    df["brix_value"], errors="coerce"
                )
            else:
                brix = pd.Series(np.nan, index=df.index)

            unique_brix = brix.dropna().unique()

            brix_constant = (
                len(unique_brix) == 1 and brix.notna().all()
            )

            brix_value = (
                float(unique_brix[0])
                if brix_constant
                else np.nan
            )

            # --------------------------------------
            # Spectral processing
            # --------------------------------------

            available_channels = [
                ch for ch in CHANNELS if ch in df.columns
            ]

            raw_spectra = df[available_channels]

            numeric_spectra = raw_spectra.apply(
                pd.to_numeric, errors="coerce"
            )

            # Count values that cannot be converted
            non_numeric_count = int(
                (
                    raw_spectra.notna() &
                    numeric_spectra.isna()
                ).sum().sum()
            )

            zero_count = int(
                (numeric_spectra == 0).sum().sum()
            )

            negative_count = int(
                (numeric_spectra < 0).sum().sum()
            )

            missing_count = (
                int(numeric_spectra.isna().sum().sum())
                + len(df) * (len(CHANNELS) - len(available_channels))
            )

            # Average each available channel across readings.
            # Zeros are deliberately retained.
            spectral_means = numeric_spectra.mean()

            features = {}

            for channel in CHANNELS:
                features[channel] = (
                    spectral_means[channel]
                    if channel in spectral_means.index
                    else np.nan
                )

            # --------------------------------------
            # Acquisition metadata
            # --------------------------------------

            if "received_at" in df.columns:

                times = pd.to_datetime(
                    df["received_at"],
                    errors="coerce",
                    utc=True
                )

                start_time = (
                    times.min().isoformat()
                    if times.notna().any()
                    else pd.NA
                )

                end_time = (
                    times.max().isoformat()
                    if times.notna().any()
                    else pd.NA
                )

            else:
                start_time = pd.NA
                end_time = pd.NA

            # --------------------------------------
            # Quality flags
            # --------------------------------------

            flags = []

            if len(df) != 30:
                flags.append("reading_count_not_30")

            if not brix_constant:
                flags.append("brix_missing_or_inconsistent")

            if zero_count > 0:
                flags.append("zero_spectral_values")

            if negative_count > 0:
                flags.append("negative_spectral_values")

            if non_numeric_count > 0:
                flags.append("non_numeric_spectral_values")

            if missing_count > 0:
                flags.append("missing_spectral_values")

            # --------------------------------------
            # Construct one subsample record
            # --------------------------------------

            record = {
                "fruit_type": fruit_type,
                "filename_variety": filename_variety,
                "harmonised_variety": variety,
                "original_variety": original_variety,
                "fruit_id": fruit_id,
                "subsample_id": subsample_id,
                "source_filename": file_path.name,
                "source_sample_id": get_single_value(
                    df["sample_id"]
                ) if "sample_id" in df.columns else pd.NA,

                "brix_value": brix_value,
                "brix_constant": brix_constant,

                "number_of_readings": len(df),

                "device_id": get_single_value(
                    df["device_id"]
                ) if "device_id" in df.columns else pd.NA,

                "channel_id": get_single_value(
                    df["channel_id"]
                ) if "channel_id" in df.columns else pd.NA,

                "acquisition_start_utc": start_time,
                "acquisition_end_utc": end_time,

                "zero_spectral_values": zero_count,
                "negative_spectral_values": negative_count,
                "non_numeric_spectral_values": non_numeric_count,
                "missing_spectral_values": missing_count,

                "quality_flags": "; ".join(flags)
            }

            record.update(features)

            records.append(record)

        except Exception as error:

            errors.append({
                "filename": file_path.name,
                "reason": str(error)
            })


# --------------------------------------------------
# 3. CREATE MASTER DATASET
# --------------------------------------------------

master_df = pd.DataFrame(records)

master_path = OUTPUT_DIR / "subsample_raw_mean_spectra.csv"

master_df.to_csv(
    master_path,
    index=False,
    float_format="%.8f"
)

# Save unexpected file-processing errors separately
if errors:

    errors_df = pd.DataFrame(errors)

    errors_df.to_csv(
        OUTPUT_DIR / "processing_errors.csv",
        index=False
    )


# --------------------------------------------------
# 4. SUMMARY AND VALIDATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("MASTER SUBSAMPLE DATASET SUMMARY")
print("=" * 65)

print(f"\nTotal subsample rows: {len(master_df)}")
print(f"Expected subsample rows: 442")

print("\nRows by fruit type:")
print(master_df["fruit_type"].value_counts())

print("\nRows by variety:")
print(
    master_df.groupby(
        ["fruit_type", "harmonised_variety"]
    ).size().to_string()
)

print("\nReading count distribution:")
print(
    master_df["number_of_readings"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nRows with quality flags:")
print(
    (master_df["quality_flags"] != "").sum()
)

print("\nRows with invalid Brix:")
print((~master_df["brix_constant"]).sum())

print("\nProcessing errors:")
print(len(errors))

print("\nFinal dataset shape:")
print(master_df.shape)

print("\nSaved to:")
print(master_path)

print("\n" + "=" * 65)
print("MASTER DATASET CREATED")
print("=" * 65)
