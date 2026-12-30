"""
Script 14: Prepare Apple readings and create provisional measurement groups.

Important:
- The Excel file does not contain verified physical-apple identifiers.
- Group IDs created here are provisional measurement-group IDs, not confirmed
  physical fruit IDs.
- Blocks of 19 consecutive readings are treated as one provisional group.
- A block of 38 readings is split into two consecutive groups of 19.
- Any other block size is retained as one group and flagged for review.
- All original readings are preserved in the mapping output.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_ROOT / "apple_to_Class.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MAPPING_FILE = PROCESSED_DIR / "apple_reading_to_fruit_id_mapping.csv"
GROUP_DATA_FILE = PROCESSED_DIR / "apple_physical_fruit_dataset.csv"
AUDIT_FILE = PROCESSED_DIR / "apple_grouping_audit.csv"

EXPECTED_GROUP_SIZE = 19
SPLITTABLE_BLOCK_SIZE = 38

SPECTRAL_COLUMNS = [
    410, 435, 460, 485, 510, 535, 560, 585, 610,
    645, 680, 705, 730, 760, 810, 860, 900, 940
]
TARGET_COLUMN = "brix"
CLASS_COLUMN = "Updated class"


def make_slug(value):
    """Create a filesystem-friendly identifier from a variety name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_").upper()


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE.name} in the project root: {PROJECT_ROOT}"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_excel(INPUT_FILE)

    required_columns = SPECTRAL_COLUMNS + [TARGET_COLUMN, CLASS_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in Excel file: {missing_columns}")

    # Preserve the original Excel row number (header is row 1).
    data.insert(0, "excel_row_number", np.arange(2, len(data) + 2))
    data.insert(0, "apple_reading_id", np.arange(1, len(data) + 1))

    # Convert spectral and target columns to numeric values.
    for column in SPECTRAL_COLUMNS + [TARGET_COLUMN]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[SPECTRAL_COLUMNS].isna().any().any():
        missing_count = int(data[SPECTRAL_COLUMNS].isna().sum().sum())
        print(
            f"WARNING: {missing_count} missing spectral value(s) found. "
            "They will be retained and handled during later preprocessing."
        )

    # A source block is a consecutive run with the same variety and Brix.
    # This is a batch boundary, not proof of physical fruit identity.
    new_block = (
        data[TARGET_COLUMN].ne(data[TARGET_COLUMN].shift())
        | data[CLASS_COLUMN].ne(data[CLASS_COLUMN].shift())
    )
    data["source_block_id"] = new_block.cumsum().astype(int)

    # Assign provisional groups within each source block.
    mapping_parts = []
    audit_rows = []
    group_counter_by_class = {}

    for block_id, block in data.groupby("source_block_id", sort=True):
        block = block.copy()
        variety = str(block[CLASS_COLUMN].iloc[0])
        brix_value = block[TARGET_COLUMN].iloc[0]
        block_size = len(block)

        if block_size == EXPECTED_GROUP_SIZE:
            chunks = [block]
            decision = "one_group_of_19"
            confidence = "higher_provisional_confidence"
            review_required = False

        elif block_size == SPLITTABLE_BLOCK_SIZE:
            chunks = [
                block.iloc[:EXPECTED_GROUP_SIZE],
                block.iloc[EXPECTED_GROUP_SIZE:],
            ]
            decision = "split_into_two_groups_of_19_assumed"
            confidence = "moderate_provisional_confidence"
            review_required = True

        else:
            chunks = [block]
            decision = "retained_as_one_irregular_group"
            confidence = "uncertain_provisional_grouping"
            review_required = True

        assigned_group_ids = []

        for chunk_number, chunk in enumerate(chunks, start=1):
            class_slug = make_slug(variety)
            group_counter_by_class[class_slug] = (
                group_counter_by_class.get(class_slug, 0) + 1
            )
            group_number = group_counter_by_class[class_slug]
            group_id = f"APPLE_{class_slug}_{group_number:03d}"

            assigned_group_ids.append(group_id)

            chunk = chunk.copy()
            chunk["provisional_fruit_group_id"] = group_id
            chunk["grouping_confidence"] = confidence
            chunk["grouping_review_required"] = review_required
            chunk["grouping_decision"] = decision
            chunk["group_number_within_source_block"] = chunk_number
            mapping_parts.append(chunk)

        audit_rows.append(
            {
                "source_block_id": int(block_id),
                "variety": variety,
                "brix": brix_value,
                "first_excel_row": int(block["excel_row_number"].min()),
                "last_excel_row": int(block["excel_row_number"].max()),
                "readings_in_source_block": int(block_size),
                "provisional_group_count": len(chunks),
                "assigned_group_ids": ";".join(assigned_group_ids),
                "grouping_decision": decision,
                "grouping_confidence": confidence,
                "review_required": review_required,
                "is_multiple_of_19": block_size % EXPECTED_GROUP_SIZE == 0,
            }
        )

    mapping = pd.concat(mapping_parts, ignore_index=True)
    audit = pd.DataFrame(audit_rows)

    # Aggregate one mean spectrum per provisional measurement group.
    # Brix and variety are constant within each source block by construction.
    aggregation = {
        column: "mean" for column in SPECTRAL_COLUMNS
    }
    aggregation.update(
        {
            TARGET_COLUMN: "median",
            CLASS_COLUMN: "first",
            "apple_reading_id": "count",
            "source_block_id": "first",
            "grouping_confidence": "first",
            "grouping_review_required": "first",
            "grouping_decision": "first",
        }
    )

    grouped = (
        mapping.groupby("provisional_fruit_group_id", sort=False)
        .agg(aggregation)
        .reset_index()
        .rename(columns={"apple_reading_id": "number_of_readings"})
    )

    # Count exact duplicate spectral/label rows within each provisional group.
    duplicate_keys = SPECTRAL_COLUMNS + [TARGET_COLUMN, CLASS_COLUMN]
    duplicate_counts = (
        mapping.groupby("provisional_fruit_group_id", sort=False)
        .apply(
            lambda group: int(
                group.duplicated(subset=duplicate_keys, keep="first").sum()
            ),
            include_groups=False,
        )
    )
    grouped["exact_duplicate_readings_after_first"] = (
        grouped["provisional_fruit_group_id"].map(duplicate_counts).astype(int)
    )

    # Save all outputs.
    mapping.to_csv(MAPPING_FILE, index=False)
    grouped.to_csv(GROUP_DATA_FILE, index=False)
    audit.to_csv(AUDIT_FILE, index=False)

    print("\nApple grouping completed.")
    print(f"Input readings: {len(data)}")
    print(f"Source blocks: {len(audit)}")
    print(f"Provisional measurement groups: {len(grouped)}")
    print(f"Varieties: {data[CLASS_COLUMN].nunique()}")
    print(
        "Groups requiring review: "
        f"{int(grouped['grouping_review_required'].sum())}"
    )
    print("\nGrouping decisions:")
    print(audit["grouping_decision"].value_counts().to_string())

    print("\nSaved:")
    print(f" - {MAPPING_FILE.relative_to(PROJECT_ROOT)}")
    print(f" - {GROUP_DATA_FILE.relative_to(PROJECT_ROOT)}")
    print(f" - {AUDIT_FILE.relative_to(PROJECT_ROOT)}")

    print(
        "\nNOTE: Group IDs are provisional measurement-group IDs. "
        "They are not verified physical apple identifiers."
    )


if __name__ == "__main__":
    main()
