"""
21_tune_extra_trees.py

Tunes an Extra Trees regressor with spectral channels + fruit type.
Uses a fixed 5-fold GroupKFold split and pooled out-of-fold predictions.
The current Script 20 result (R2=0.8311, RMSE=2.0496, MAE=1.5429) is retained
as the reference baseline; this script writes separate tuning outputs.

No sample weighting or sample removal is used.
"""

from pathlib import Path
import itertools
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "brix"
GROUP = "group_id"
FRUIT = "fruit_type"
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R",
            "I", "S", "J", "T", "U", "V", "W", "K", "L"]

df = pd.read_csv(DATA_PATH)

required = [TARGET, GROUP, FRUIT] + CHANNELS
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
for col in CHANNELS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[TARGET].isna().any() or df[GROUP].isna().any():
    raise ValueError("Missing Brix or group_id values found.")

X = df[CHANNELS + [FRUIT]].copy()
y = df[TARGET].to_numpy()
groups = df[GROUP].astype(str).to_numpy()

n_splits = min(5, pd.Series(groups).nunique())
if n_splits != 5:
    raise ValueError(f"Expected 5 folds, found {n_splits}.")

# Fixed fold assignments, reused for every parameter combination.
cv = GroupKFold(n_splits=5)
folds = list(cv.split(X, y, groups))

preprocessor = ColumnTransformer([
    ("spectral", SimpleImputer(strategy="median"), CHANNELS),
    ("fruit", OneHotEncoder(handle_unknown="ignore"), [FRUIT])
])

# Compact, purposeful grid: 3 x 3 x 3 x 2 = 54 configurations.
grid = list(itertools.product(
    [300, 600, 900],          # n_estimators
    [None, 12, 20],           # max_depth
    [1, 2, 4],                # min_samples_leaf
    [0.7, 1.0]                # max_features
))

results = []
best_predictions = None
best_rmse = np.inf
best_params = None

print("Starting Extra Trees hyperparameter tuning...")
print(f"Observations: {len(df)}")
print(f"Unique groups: {pd.Series(groups).nunique()}")
print(f"Fixed GroupKFold folds: {len(folds)}")
print(f"Configurations: {len(grid)}")
print("Features: 18 spectral channels + fruit type")
print("Sample weighting: none")

for config_number, (n_estimators, max_depth, min_leaf, max_features) in enumerate(grid, start=1):
    oof = np.full(len(df), np.nan, dtype=float)

    for train_idx, valid_idx in folds:
        model = Pipeline([
            ("preprocess", preprocessor),
            ("model", ExtraTreesRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                max_features=max_features,
                random_state=42,
                n_jobs=-1
            ))
        ])

        model.fit(X.iloc[train_idx], y[train_idx])
        oof[valid_idx] = np.asarray(
            model.predict(X.iloc[valid_idx])
        ).reshape(-1)

    if np.isnan(oof).any():
        raise RuntimeError(f"Incomplete predictions in configuration {config_number}.")

    rmse = np.sqrt(mean_squared_error(y, oof))
    mae = mean_absolute_error(y, oof)
    r2 = r2_score(y, oof)

    row = {
        "configuration": config_number,
        "n_estimators": n_estimators,
        "max_depth": "None" if max_depth is None else max_depth,
        "min_samples_leaf": min_leaf,
        "max_features": max_features,
        "oof_rmse": rmse,
        "oof_mae": mae,
        "oof_r2": r2
    }
    results.append(row)

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = row.copy()
        best_predictions = oof.copy()

    if config_number % 9 == 0 or config_number == len(grid):
        print(f"Completed {config_number}/{len(grid)} configurations; "
              f"best RMSE so far={best_rmse:.4f}")

results_df = pd.DataFrame(results).sort_values("oof_rmse").reset_index(drop=True)
pred_df = df[[FRUIT, GROUP, TARGET]].copy()
pred_df["oof_prediction"] = best_predictions
pred_df["oof_residual"] = y - best_predictions

fruit_rows = []
for fruit, part in pred_df.groupby(FRUIT):
    actual = part[TARGET].to_numpy()
    predicted = part["oof_prediction"].to_numpy()
    fruit_rows.append({
        "fruit_type": fruit,
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted) if len(actual) > 1 else np.nan
    })
fruit_metrics = pd.DataFrame(fruit_rows)

results_df.to_csv(OUT_DIR / "extra_trees_tuning_results.csv", index=False)
pred_df.to_csv(OUT_DIR / "extra_trees_tuned_oof_predictions.csv", index=False)
fruit_metrics.to_csv(OUT_DIR / "extra_trees_tuned_fruitwise_metrics.csv", index=False)

print("\nTop 10 configurations:")
print(results_df.head(10).round(4).to_string(index=False))

print("\nBest configuration:")
for key, value in best_params.items():
    print(f"{key}: {value}")

print("\nBest tuned fruit-wise metrics:")
print(fruit_metrics.round(4).to_string(index=False))

print("\nReference Script 20 baseline:")
print("RMSE=2.0496 | MAE=1.5429 | R2=0.8311")

print("\nSaved:")
print(" - data/processed/extra_trees_tuning_results.csv")
print(" - data/processed/extra_trees_tuned_oof_predictions.csv")
print(" - data/processed/extra_trees_tuned_fruitwise_metrics.csv")

print("\nNOTE: This is a model-selection experiment on the same grouped CV data.")
print("Use nested CV or a separate untouched test set for an unbiased final performance estimate.")
print("Apple group IDs remain provisional measurement groups.")
