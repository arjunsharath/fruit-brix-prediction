"""Match each subsample to its latest preceding white reference and calculate A(W).

Primary project-brief feature:
    A(W) = -log10(mean sample intensity / mean matched white intensity)

Only same-device, same-channel references at or before the subsample acquisition
start are eligible. If no eligible reference exists, the row is retained and its
corrected features remain missing. Non-positive sample/white pairs are not logged;
they are counted and left missing. Negative A(W) values are retained.
"""
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent
REFERENCE_DIR = DATA_ROOT / "reference"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_PATH = PROCESSED_DIR / "subsample_raw_mean_spectra.csv"
OUTPUT_PATH = PROCESSED_DIR / "subsample_analysis_dataset.csv"
MATCH_AUDIT_PATH = PROCESSED_DIR / "reference_match_audit.csv"
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]


def norm_id(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def read_reference(path):
    df = pd.read_csv(path)
    if "device_id" not in df or "channel_id" not in df or "received_at" not in df:
        raise ValueError("Missing one of required fields: device_id, channel_id, received_at")
    devices = df["device_id"].dropna().map(norm_id).unique()
    channels = df["channel_id"].dropna().map(norm_id).unique()
    times = pd.to_datetime(df["received_at"], errors="coerce", utc=True)
    if len(devices) != 1 or len(channels) != 1 or not times.notna().any():
        raise ValueError("Reference must have one device_id, one channel_id and a valid received_at")
    spectral = df.reindex(columns=CHANNELS).apply(pd.to_numeric, errors="coerce")
    means = spectral.mean()
    kind = path.name.lower().split("_", 1)[0]
    return {
        "filename": path.name,
        "kind": kind,
        "device_id": devices[0],
        "channel_id": channels[0],
        "time": times.min(),
        "means": means.to_dict(),
    }


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Master dataset not found: {INPUT_PATH}\nRun 05_build_subsample_dataset.py first.")
    if not REFERENCE_DIR.exists():
        raise FileNotFoundError(f"Reference folder not found: {REFERENCE_DIR}")

    samples = pd.read_csv(INPUT_PATH)
    required = {"device_id", "channel_id", "acquisition_start_utc", *CHANNELS}
    missing = required.difference(samples.columns)
    if missing:
        raise ValueError(f"Master dataset is missing required columns: {sorted(missing)}")

    references, ref_errors = [], []
    for path in sorted(REFERENCE_DIR.rglob("*.csv")):
        try:
            ref = read_reference(path)
            if ref["kind"] in {"white", "dark"}:
                references.append(ref)
        except Exception as exc:
            ref_errors.append({"reference_filename": path.name, "error": str(exc)})

    white_refs = [r for r in references if r["kind"] == "white"]
    if not white_refs:
        raise ValueError("No usable white reference scans found. Check reference CSV metadata and filenames.")

    samples["_sample_time"] = pd.to_datetime(samples["acquisition_start_utc"], errors="coerce", utc=True)
    for ch in CHANNELS:
        samples[f"A_W_{ch}"] = np.nan

    audit = []
    for idx, sample in samples.iterrows():
        device = norm_id(sample["device_id"])
        channel = norm_id(sample["channel_id"])
        sample_time = sample["_sample_time"]
        candidates = [r for r in white_refs if r["device_id"] == device and r["channel_id"] == channel and pd.notna(sample_time) and r["time"] <= sample_time]
        chosen = max(candidates, key=lambda r: r["time"]) if candidates else None
        audit_row = {
            "source_filename": sample.get("source_filename", pd.NA),
            "fruit_type": sample.get("fruit_type", pd.NA),
            "harmonised_variety": sample.get("harmonised_variety", pd.NA),
            "fruit_id": sample.get("fruit_id", pd.NA),
            "subsample_id": sample.get("subsample_id", pd.NA),
            "device_id": sample.get("device_id", pd.NA),
            "channel_id": sample.get("channel_id", pd.NA),
            "acquisition_start_utc": sample.get("acquisition_start_utc", pd.NA),
            "matched_white_filename": chosen["filename"] if chosen else pd.NA,
            "matched_white_time_utc": chosen["time"].isoformat() if chosen else pd.NA,
            "reference_gap_hours": (sample_time - chosen["time"]).total_seconds() / 3600 if chosen else np.nan,
            "valid_channel_pairs": 0,
            "nonpositive_channel_pairs": 0,
        }
        if chosen:
            valid, invalid = 0, 0
            for ch in CHANNELS:
                sample_value = pd.to_numeric(pd.Series([sample[ch]]), errors="coerce").iloc[0]
                white_value = pd.to_numeric(pd.Series([chosen["means"].get(ch)]), errors="coerce").iloc[0]
                if pd.notna(sample_value) and pd.notna(white_value) and sample_value > 0 and white_value > 0:
                    # Keep negative optical density values; do not clip.
                    samples.at[idx, f"A_W_{ch}"] = -np.log10(sample_value / white_value)
                    valid += 1
                else:
                    invalid += 1
            audit_row["valid_channel_pairs"] = valid
            audit_row["nonpositive_channel_pairs"] = invalid
            audit_row["reference_status"] = "matched"
        else:
            audit_row["reference_status"] = "no_preceding_same_device_channel_white"
        audit.append(audit_row)

    samples.drop(columns=["_sample_time"], inplace=True)
    samples.to_csv(OUTPUT_PATH, index=False, float_format="%.10g")
    audit_df = pd.DataFrame(audit)
    audit_df.to_csv(MATCH_AUDIT_PATH, index=False)
    if ref_errors:
        pd.DataFrame(ref_errors).to_csv(PROCESSED_DIR / "reference_scan_read_errors.csv", index=False)

    unmatched = int((audit_df["reference_status"] != "matched").sum())
    invalid_pairs = int(audit_df["nonpositive_channel_pairs"].sum())
    negative_od = int((samples[[f"A_W_{c}" for c in CHANNELS]] < 0).sum().sum())
    print("SPECTRAL WHITE-REFERENCE CORRECTION")
    print("Subsamples:", len(samples))
    print("Usable white references:", len(white_refs))
    print("Matched subsamples:", len(samples) - unmatched)
    print("Unmatched subsamples:", unmatched)
    print("Non-positive sample/reference channel pairs excluded:", invalid_pairs)
    print("Negative optical-density values retained:", negative_od)
    print("Saved corrected dataset:", OUTPUT_PATH)
    print("Saved match audit:", MATCH_AUDIT_PATH)


if __name__ == "__main__":
    main()
