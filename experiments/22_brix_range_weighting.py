"""
22_brix_range_weighting.py

Tests whether Brix-range sample weighting improves the tuned Extra Trees model.

Weights are calculated separately within each fruit type and only from each
training fold. Fixed 2-Brix bins are used. This avoids using validation-target
frequencies to construct training weights.

Unweighted and weighted models use identical GroupKFold splits and identical
Extra Trees hyperparameters. No observations are removed.
"""

from pathlib import Path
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

# Fixed edges: 2-Brix-wide bins spanning the observed project range.
BIN_EDGES = np.arange(4.0, 34.0, 2.0)
WEIGHT_POWER = 0.5       # square-root inverse frequency, less aggressive than 1/count
MAX_WEIGHT = 3.0         # cap to avoid a few rare bins dominating training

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

def make_model():
    preprocessor = ColumnTransformer([
        ("spectral", SimpleImputer(strategy="median"), CHANNELS),
        ("fruit", OneHotEncoder(handle_unknown="ignore"), [FRUIT])
    ])
    return Pipeline([
        ("preprocess", preprocessor),
        ("model", ExtraTreesRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=42,
            n_jobs=-1
        ))
    ])

def make_training_weights(train_frame):
    """Return mean-normalized weights based only on this training fold."""
    brix_bins = pd.cut(
        train_frame[TARGET],
        bins=BIN_EDGES,
        right=False,
        include_lowest=True
    )
    strata = pd.DataFrame({
        "fruit": train_frame[FRUIT].astype(str).to_numpy(),
        "brix_bin": brix_bins.astype(str).to_numpy()
    }, index=train_frame.index)

    counts = strata.groupby(["fruit", "brix_bin"], observed=True)["fruit"].transform("size")
    weights = (counts.max() / counts) ** WEIGHT_POWER
    weights = weights.clip(upper=MAX_WEIGHT)
    weights = weights / weights.mean()
    return weights.to_numpy(), strata.assign(weight=weights)

def metrics(actual, predicted):
    return {
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted)
    }

n_splits = min(5, pd.Series(groups).nunique())
if n_splits != 5:
    raise ValueError(f"Expected 5 GroupKFold splits, found {n_splits}.")
cv = GroupKFold(n_splits=5)
folds = list(cv.split(X, y, groups))

unweighted_oof = np.full(len(df), np.nan)
weighted_oof = np.full(len(df), np.nan)
weight_records = []

print("Starting Brix-range weighting experiment...")
print(f"Observations: {len(df)}")
print(f"Unique groups: {pd.Series(groups).nunique()}")
print("Model: Extra Trees (300 trees, depth 20, leaf 2, max_features 0.7)")
print("Weighting: square-root inverse frequency within fruit × 2-Brix bin")
print(f"Weight cap: {MAX_WEIGHT}")
print("Weights are calculated from training folds only.")

for fold_number, (train_idx, valid_idx) in enumerate(folds, start=1):
    train_frame = df.iloc[train_idx]
    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]
    y_train = y[train_idx]

    # Unweighted fit
    unweighted_model = make_model()
    unweighted_model.fit(X_train, y_train)
    unweighted_oof[valid_idx] = np.asarray(
        unweighted_model.predict(X_valid)
    ).reshape(-1)

    # Weighted fit
    train_weights, strata = make_training_weights(train_frame)
    weighted_model = make_model()
    weighted_model.fit(
        X_train, y_train,
        model__sample_weight=train_weights
    )
    weighted_oof[valid_idx] = np.asarray(
        weighted_model.predict(X_valid)
    ).reshape(-1)

    fold_record = strata.copy()
    fold_record["fold"] = fold_number
    weight_records.append(fold_record)

    print(
        f"Fold {fold_number}/5 complete | "
        f"training weight range={train_weights.min():.3f}–{train_weights.max():.3f}"
    )

if np.isnan(unweighted_oof).any() or np.isnan(weighted_oof).any():
    raise RuntimeError("OOF predictions are incomplete.")

comparison_rows = []
for name, pred in [
    ("Unweighted tuned Extra Trees", unweighted_oof),
    ("Brix-range weighted Extra Trees", weighted_oof)
]:
    comparison_rows.append({"model": name, **metrics(y, pred)})

comparison = pd.DataFrame(comparison_rows)

prediction_frame = df[[FRUIT, "variety", GROUP, TARGET]].copy()
prediction_frame["unweighted_prediction"] = unweighted_oof
prediction_frame["weighted_prediction"] = weighted_oof
prediction_frame["unweighted_residual"] = y - unweighted_oof
prediction_frame["weighted_residual"] = y - weighted_oof

fruit_rows = []
for fruit, part in prediction_frame.groupby(FRUIT):
    for name, column in [
        ("Unweighted tuned Extra Trees", "unweighted_prediction"),
        ("Brix-range weighted Extra Trees", "weighted_prediction")
    ]:
        actual = part[TARGET].to_numpy()
        predicted = part[column].to_numpy()
        fruit_rows.append({
            "model": name,
            "fruit_type": fruit,
            "observations": len(part),
            "groups": part[GROUP].nunique(),
            **metrics(actual, predicted)
        })
fruit_metrics = pd.DataFrame(fruit_rows)

# Summarise the training weights that were actually assigned across folds.
all_weight_records = pd.concat(weight_records, ignore_index=True)
weight_summary = (
    all_weight_records.groupby(["fruit", "brix_bin"], dropna=False)
    .agg(
        mean_weight=("weight", "mean"),
        min_weight=("weight", "min"),
        max_weight=("weight", "max"),
        fold_assignments=("weight", "size")
    )
    .reset_index()
)

comparison.to_csv(OUT_DIR / "brix_weighting_comparison.csv", index=False)
prediction_frame.to_csv(OUT_DIR / "brix_weighting_oof_predictions.csv", index=False)
fruit_metrics.to_csv(OUT_DIR / "brix_weighting_fruitwise_metrics.csv", index=False)
weight_summary.to_csv(OUT_DIR / "brix_weighting_weight_summary.csv", index=False)

print("\nOverall comparison:")
print(comparison.round(4).to_string(index=False))

print("\nFruit-wise comparison:")
print(fruit_metrics.round(4).to_string(index=False))

print("\nAverage training weights by fruit and Brix bin:")
print(weight_summary.round(3).to_string(index=False))

print("\nReference tuned unweighted result from Script 21:")
print("RMSE=2.0397 | MAE=1.5382 | R2=0.8327")

print("\nSaved:")
print(" - data/processed/brix_weighting_comparison.csv")
print(" - data/processed/brix_weighting_oof_predictions.csv")
print(" - data/processed/brix_weighting_fruitwise_metrics.csv")
print(" - data/processed/brix_weighting_weight_summary.csv")

print("\nNOTE: No samples were removed. Weighting is based only on training-fold")
print("fruit × Brix-bin frequencies. Apple groups remain provisional.")
