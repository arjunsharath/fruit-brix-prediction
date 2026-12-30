"""
19_baseline_model_comparison.py

Unweighted baseline regression comparison for the combined fruit dataset.
Uses GroupKFold so observations sharing a group_id remain in the same fold.
No samples are removed and no sample weights are applied.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "brix"
GROUP = "group_id"
FRUIT = "fruit_type"
VARIETY = "variety"
CHANNELS = list("ABCDEFGHIJKLMNOPQR")  # replaced below by explicit project channels
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R",
            "I", "S", "J", "T", "U", "V", "W", "K", "L"]

df = pd.read_csv(DATA_PATH)

required = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns in combined dataset: {missing}")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
for col in CHANNELS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[TARGET].isna().any():
    raise ValueError("Target column contains missing or non-numeric Brix values.")
if df[GROUP].isna().any():
    raise ValueError("group_id contains missing values.")

X = df[CHANNELS]
y = df[TARGET].to_numpy()
groups = df[GROUP].astype(str).to_numpy()

n_groups = pd.Series(groups).nunique()
n_splits = min(5, n_groups)
if n_splits < 2:
    raise ValueError("At least two distinct groups are required for GroupKFold.")

models = {
    "Dummy mean": DummyRegressor(strategy="mean"),
    "Ridge": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),
    "PLS": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", PLSRegression(n_components=5, scale=False))
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2,
            max_features=0.8, random_state=42, n_jobs=-1
        ))
    ]),
    "Extra Trees": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2,
            max_features=0.8, random_state=42, n_jobs=-1
        ))
    ]),
    "Hist Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05,
            max_leaf_nodes=15, l2_regularization=1.0,
            random_state=42
        ))
    ])
}

cv = GroupKFold(n_splits=n_splits)
all_predictions = []
summary_rows = []

print("Starting unweighted baseline comparison...")
print(f"Observations: {len(df)}")
print(f"Unique groups: {n_groups}")
print(f"GroupKFold splits: {n_splits}")
print(f"Spectral channels: {len(CHANNELS)}")
print("Sample weighting: none")

for model_name, estimator in models.items():
    oof = np.full(len(df), np.nan, dtype=float)

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y, groups), start=1):
        fitted = clone(estimator)
        fitted.fit(X.iloc[train_idx], y[train_idx])
        pred = np.asarray(fitted.predict(X.iloc[valid_idx])).reshape(-1)
        oof[valid_idx] = pred

    if np.isnan(oof).any():
        raise RuntimeError(f"OOF predictions incomplete for {model_name}.")

    rmse = np.sqrt(mean_squared_error(y, oof))
    mae = mean_absolute_error(y, oof)
    r2 = r2_score(y, oof)

    summary_rows.append({
        "model": model_name,
        "observations": len(y),
        "groups": n_groups,
        "oof_rmse": rmse,
        "oof_mae": mae,
        "oof_r2": r2
    })

    pred_frame = df[[FRUIT, VARIETY, GROUP, TARGET]].copy()
    pred_frame["model"] = model_name
    pred_frame["oof_prediction"] = oof
    pred_frame["oof_residual"] = y - oof
    all_predictions.append(pred_frame)

    print(f"{model_name:24s} RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f}")

summary = pd.DataFrame(summary_rows).sort_values("oof_rmse")
predictions = pd.concat(all_predictions, ignore_index=True)

# Fruit-wise metrics for each model, using the same pooled OOF predictions
fruit_rows = []
for model_name, part in predictions.groupby("model"):
    for fruit, fruit_part in part.groupby(FRUIT):
        actual = fruit_part[TARGET].to_numpy()
        predicted = fruit_part["oof_prediction"].to_numpy()
        fruit_rows.append({
            "model": model_name,
            "fruit_type": fruit,
            "observations": len(fruit_part),
            "groups": fruit_part[GROUP].nunique(),
            "rmse": np.sqrt(mean_squared_error(actual, predicted)),
            "mae": mean_absolute_error(actual, predicted),
            "r2": r2_score(actual, predicted) if len(actual) > 1 else np.nan
        })

fruit_metrics = pd.DataFrame(fruit_rows)

summary_path = OUT_DIR / "baseline_model_comparison.csv"
pred_path = OUT_DIR / "baseline_oof_predictions.csv"
fruit_path = OUT_DIR / "baseline_fruitwise_metrics.csv"

summary.to_csv(summary_path, index=False)
predictions.to_csv(pred_path, index=False)
fruit_metrics.to_csv(fruit_path, index=False)

print("\nOverall baseline ranking (pooled out-of-fold predictions):")
print(summary.round(4).to_string(index=False))

print("\nFruit-wise OOF metrics:")
print(fruit_metrics.sort_values(["model", "fruit_type"]).round(4).to_string(index=False))

print("\nSaved:")
print(f" - {summary_path.relative_to(ROOT)}")
print(f" - {pred_path.relative_to(ROOT)}")
print(f" - {fruit_path.relative_to(ROOT)}")
print("\nNOTE: These are unweighted baseline results, not final tuned results.")
print("Apple group IDs are provisional measurement groups, not verified physical-fruit IDs.")
