"""
Script 15: Build the combined Guava, Mango and Apple dataset.

Guava/Mango rows are subsample-level observations with existing fruit IDs.
Apple rows are provisional measurement-group observations; their IDs are not
verified physical apple identifiers.
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

GM_INPUT = PROCESSED_DIR / "subsample_analysis_dataset.csv"
APPLE_INPUT = PROCESSED_DIR / "apple_physical_fruit_dataset.csv"

COMBINED_OUTPUT = PROCESSED_DIR / "combined_fruit_dataset.csv"
SUMMARY_OUTPUT = PROCESSED_DIR / "combined_fruit_dataset_summary.csv"

WAVELENGTH_TO_CHANNEL = {
    "410": "A", "435": "B", "460": "C", "485": "D",
    "510": "E", "535": "F", "560": "G", "585": "H",
    "610": "R", "645": "I", "680": "S", "705": "J",
    "730": "T", "760": "U", "810": "V", "860": "W",
    "900": "K", "940": "L",
}
CHANNELS = list(WAVELENGTH_TO_CHANNEL.values())


def load_guava_mango():
    if not GM_INPUT.exists():
        raise FileNotFoundError(f"Missing input file: {GM_INPUT}")

    data = pd.read_csv(GM_INPUT)
    required = [
        "fruit_type", "harmonised_variety", "fruit_id",
        "brix_value", "number_of_readings", "source_filename",
    ] + CHANNELS
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Guava/Mango dataset is missing columns: {missing}")

    result = pd.DataFrame({
        "fruit_type": data["fruit_type"].astype(str),
        "variety": data["harmonised_variety"].astype(str),
        "brix": pd.to_numeric(data["brix_value"], errors="coerce"),
        "group_id": data["fruit_type"].astype(str) + "_" + data["fruit_id"].astype(str),
        "grouping_source": "verified_existing_fruit_id",
        "grouping_confidence": "verified_source_identifier",
        "grouping_review_required": False,
        "number_of_readings": pd.to_numeric(data["number_of_readings"], errors="coerce"),
        "source_observation_id": data["source_filename"].astype(str),
        "source_block_id": pd.NA,
    })
    for channel in CHANNELS:
        result[channel] = pd.to_numeric(data[channel], errors="coerce")
    return result


def load_apple():
    if not APPLE_INPUT.exists():
        raise FileNotFoundError(f"Missing input file: {APPLE_INPUT}")

    data = pd.read_csv(APPLE_INPUT)
    # CSV headers are strings, even though Excel wavelength headers were numeric.
    required = list(WAVELENGTH_TO_CHANNEL) + [
        "brix", "Updated class", "provisional_fruit_group_id",
        "number_of_readings", "grouping_confidence",
        "grouping_review_required", "source_block_id",
    ]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Apple dataset is missing columns: {missing}")

    result = pd.DataFrame({
        "fruit_type": "Apple",
        "variety": data["Updated class"].astype(str),
        "brix": pd.to_numeric(data["brix"], errors="coerce"),
        "group_id": data["provisional_fruit_group_id"].astype(str),
        "grouping_source": "provisional_consecutive_reading_group",
        "grouping_confidence": data["grouping_confidence"].astype(str),
        "grouping_review_required": (
            data["grouping_review_required"].astype(str).str.lower().isin(["true", "1"])
        ),
        "number_of_readings": pd.to_numeric(data["number_of_readings"], errors="coerce"),
        "source_observation_id": data["provisional_fruit_group_id"].astype(str),
        "source_block_id": data["source_block_id"],
    })
    for wavelength, channel in WAVELENGTH_TO_CHANNEL.items():
        result[channel] = pd.to_numeric(data[wavelength], errors="coerce")
    return result


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    guava_mango = load_guava_mango()
    apple = load_apple()

    metadata = [
        "fruit_type", "variety", "brix", "group_id", "grouping_source",
        "grouping_confidence", "grouping_review_required",
        "number_of_readings", "source_observation_id", "source_block_id",
    ]
    combined = pd.concat([guava_mango, apple], ignore_index=True, sort=False)
    combined = combined[metadata + CHANNELS]

    combined["brix"] = pd.to_numeric(combined["brix"], errors="coerce")
    for channel in CHANNELS:
        combined[channel] = pd.to_numeric(combined[channel], errors="coerce")

    if combined["brix"].isna().any():
        raise ValueError(f"Missing Brix targets: {int(combined['brix'].isna().sum())}")
    if combined["group_id"].isna().any():
        raise ValueError("Missing group IDs found.")

    combined.to_csv(COMBINED_OUTPUT, index=False)

    summary = (
        combined.assign(
            missing_spectral_cells=combined[CHANNELS].isna().sum(axis=1)
        )
        .groupby(["fruit_type", "variety"], dropna=False)
        .agg(
            observations=("brix", "size"),
            unique_groups=("group_id", "nunique"),
            mean_brix=("brix", "mean"),
            std_brix=("brix", "std"),
            min_brix=("brix", "min"),
            median_brix=("brix", "median"),
            max_brix=("brix", "max"),
            missing_spectral_cells=("missing_spectral_cells", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\nCombined dataset created successfully.")
    print(f"Guava/Mango observations: {len(guava_mango)}")
    print(f"Apple provisional groups: {len(apple)}")
    print(f"Total observations: {len(combined)}")
    print(f"Unique group IDs: {combined['group_id'].nunique()}")
    print(f"Spectral channels: {len(CHANNELS)}")
    print(f"Missing Brix values: {int(combined['brix'].isna().sum())}")
    print(f"Missing spectral cells: {int(combined[CHANNELS].isna().sum().sum())}")
    print(
        "Apple groups flagged for review: "
        f"{int(apple['grouping_review_required'].sum())}"
    )
    print("\nFruit-type summary:")
    print(
        combined.groupby("fruit_type")
        .agg(
            observations=("brix", "size"),
            unique_groups=("group_id", "nunique"),
            mean_brix=("brix", "mean"),
            min_brix=("brix", "min"),
            max_brix=("brix", "max"),
        )
        .round(2)
        .to_string()
    )
    print("\nSaved:")
    print(f" - {COMBINED_OUTPUT.relative_to(PROJECT_ROOT)}")
    print(f" - {SUMMARY_OUTPUT.relative_to(PROJECT_ROOT)}")
    print(
        "\nNOTE: Apple group IDs are provisional measurement-group IDs, "
        "not verified physical apple identifiers."
    )


if __name__ == "__main__":
    main()
