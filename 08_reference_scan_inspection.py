"""Inspect the supplied white and dark reference scans.

Expected layout:
    project-parent/
        Guava/ ...
        Mango/ ...
        reference/ ...
        fruit-brix-prediction/
            08_reference_scan_inspection.py

Run from the repository root: python 08_reference_scan_inspection.py
"""
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent
REFERENCE_DIR = DATA_ROOT / "reference"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]


def one_value(df, column):
    if column not in df.columns:
        return pd.NA
    values = df[column].dropna().astype(str).unique()
    return values[0] if len(values) == 1 else ("MULTIPLE" if len(values) > 1 else pd.NA)


def main():
    if not REFERENCE_DIR.exists():
        raise FileNotFoundError(f"Reference folder not found: {REFERENCE_DIR}")
    files = sorted(REFERENCE_DIR.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {REFERENCE_DIR}")

    rows, errors = [], []
    for path in files:
        try:
            df = pd.read_csv(path)
            numeric = df.reindex(columns=CHANNELS).apply(pd.to_numeric, errors="coerce")
            prefix = path.name.lower().split("_", 1)[0]
            ref_type = prefix if prefix in {"white", "dark"} else "unknown"
            times = pd.to_datetime(df.get("received_at", pd.Series(dtype=object)), errors="coerce", utc=True)
            row = {
                "reference_filename": path.name,
                "reference_type": ref_type,
                "device_id": one_value(df, "device_id"),
                "channel_id": one_value(df, "channel_id"),
                "received_at_start_utc": times.min().isoformat() if times.notna().any() else pd.NA,
                "received_at_end_utc": times.max().isoformat() if times.notna().any() else pd.NA,
                "number_of_readings": len(df),
                "missing_spectral_values": int(numeric.isna().sum().sum()),
                "zero_spectral_values": int((numeric == 0).sum().sum()),
                "negative_spectral_values": int((numeric < 0).sum().sum()),
            }
            for ch in CHANNELS:
                row[f"mean_{ch}"] = numeric[ch].mean()
            rows.append(row)
        except Exception as exc:
            errors.append({"reference_filename": path.name, "error": str(exc)})

    summary = pd.DataFrame(rows)
    out = OUTPUT_DIR / "reference_scan_summary.csv"
    summary.to_csv(out, index=False)
    if errors:
        pd.DataFrame(errors).to_csv(OUTPUT_DIR / "reference_scan_read_errors.csv", index=False)

    print("REFERENCE SCAN INSPECTION")
    print("Files found:", len(files))
    print("Files processed:", len(summary))
    print("Read errors:", len(errors))
    if not summary.empty:
        print("\nReference counts:")
        print(summary["reference_type"].value_counts(dropna=False).to_string())
        print("\nDevice/channel combinations:")
        print(summary.groupby(["device_id", "channel_id"], dropna=False).size().to_string())
        print("\nReading counts:")
        print(summary["number_of_readings"].value_counts().sort_index().to_string())
    print("\nSaved:", out)


if __name__ == "__main__":
    main()
