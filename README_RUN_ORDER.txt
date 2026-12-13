FRUIT BRIX PROJECT - NEXT SCRIPTS

Place these four scripts in the repository root, beside 07_eda_brix_distribution.py.
Expected data layout:
  C:\Users\...\organized_fruit_csvs\
      Guava\
      Mango\
      reference\
      fruit-brix-prediction\
          05_build_subsample_dataset.py
          07_eda_brix_distribution.py
          08_reference_scan_inspection.py
          09_spectral_reference_correction.py
          10_spectral_eda.py
          11_basic_regression.py
          data\processed\subsample_raw_mean_spectra.csv

Install dependencies in the VS Code terminal:
  python -m pip install pandas numpy matplotlib scikit-learn

Run from the repository root, one command at a time:
  python 08_reference_scan_inspection.py
  python 09_spectral_reference_correction.py
  python 10_spectral_eda.py
  python 11_basic_regression.py

Outputs are written under data/processed/ and figures/.
The scripts do not modify the original fruit or reference CSV files.

IMPORTANT VALIDATION:
- 09 uses only the latest preceding white scan with matching device_id and channel_id.
- Samples without an eligible reference are retained and flagged in reference_match_audit.csv.
- Optical density is computed only when sample and white means are both positive.
- Negative optical-density values are retained, as required by the project brief.
- 11 uses GroupKFold by fruit_type + harmonised_variety + fruit_id.
- Imputation and scaling are fitted inside each training fold.
- The baseline predictions use training-fold means only.
- 11 is a first benchmark, not the tuned/final model.

Before interpreting outputs, inspect reference_scan_summary.csv and reference_match_audit.csv.
If the reference files do not have the expected metadata columns, stop and inspect their actual headers rather than changing matching rules blindly.
