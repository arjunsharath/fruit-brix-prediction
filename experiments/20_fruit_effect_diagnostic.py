"""
20_fruit_effect_diagnostic.py

Controlled Extra Trees comparison:
1. Combined model using spectral channels only.
2. Combined model using spectral channels + fruit type.
3. Separate Extra Trees model for each fruit type.

All evaluations use GroupKFold. No sample weighting, sample removal, or hyperparameter
search is performed. The same Extra Trees settings are used throughout.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.base import clone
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
VARIETY = "variety"
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R",
            "I", "S", "J", "T", "U", "V", "W", "K", "L"]

df = pd.read_csv(DATA_PATH)

required = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
for col in CHANNELS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[TARGET].isna().any():
    raise ValueError("Missing or non-numeric Brix targets found.")
if df[GROUP].isna().any():
    raise ValueError("Missing group_id values found.")

# Match Script 19's Extra Trees configuration.
def make_extra_trees():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        ))
    ])

def make_fruit_aware_model():
    spectral_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    preprocess = ColumnTransformer([
        ("spectral", spectral_pipe, CHANNELS),
        ("fruit", OneHotEncoder(handle_unknown="ignore"), [FRUIT])
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("model", ExtraTreesRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        ))
    ])

def calculate_metrics(actual, predicted):
    return {
        "observations": len(actual),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted) if len(actual) > 1 else np.nan
    }

y = df[TARGET].to_numpy()
groups = df[GROUP].astype(str).to_numpy()

# Combined spectral-only and combined fruit-aware OOF predictions
combined_predictions = []
combined_metrics = []

combined_configs = {
    "Combined spectral only": (df[CHANNELS], make_extra_trees()),
    "Combined spectral + fruit type": (
        df[CHANNELS + [FRUIT]], make_fruit_aware_model()
    )
}

n_splits = min(5, pd.Series(groups).nunique())
cv = GroupKFold(n_splits=n_splits)

print("Starting fruit-effect diagnostic...")
print(f"Combined observations: {len(df)}")
print(f"Combined unique groups: {pd.Series(groups).nunique()}")
print(f"Combined GroupKFold splits: {n_splits}")
print("Extra Trees settings match Script 19.")

for model_name, (X, estimator) in combined_configs.items():
    oof = np.full(len(df), np.nan)

    for train_idx, valid_idx in cv.split(X, y, groups):
        fitted = clone(estimator)
        fitted.fit(X.iloc[train_idx], y[train_idx])
        oof[valid_idx] = np.asarray(
            fitted.predict(X.iloc[valid_idx])
        ).reshape(-1)

    if np.isnan(oof).any():
        raise RuntimeError(f"Incomplete OOF predictions for {model_name}.")

    metrics = calculate_metrics(y, oof)
    combined_metrics.append({"model": model_name, **metrics})

    out = df[[FRUIT, VARIETY, GROUP, TARGET]].copy()
    out["model"] = model_name
    out["oof_prediction"] = oof
    out["oof_residual"] = y - oof
    combined_predictions.append(out)

    print(
        f"{model_name}: RMSE={metrics['rmse']:.4f} | "
        f"MAE={metrics['mae']:.4f} | R2={metrics['r2']:.4f}"
    )

# Separate model for each fruit type
separate_predictions = []
separate_metrics = []

for fruit in sorted(df[FRUIT].unique()):
    subset = df.loc[df[FRUIT] == fruit].copy()
    X_fruit = subset[CHANNELS]
    y_fruit = subset[TARGET].to_numpy()
    groups_fruit = subset[GROUP].astype(str).to_numpy()
    unique_groups = pd.Series(groups_fruit).nunique()
    fruit_splits = min(5, unique_groups)

    if fruit_splits < 2:
        print(f"Skipping {fruit}: fewer than two groups.")
        continue

    fruit_cv = GroupKFold(n_splits=fruit_splits)
    oof = np.full(len(subset), np.nan)

    for train_idx, valid_idx in fruit_cv.split(
        X_fruit, y_fruit, groups_fruit
    ):
        fitted = make_extra_trees()
        fitted.fit(X_fruit.iloc[train_idx], y_fruit[train_idx])
        oof[valid_idx] = np.asarray(
            fitted.predict(X_fruit.iloc[valid_idx])
        ).reshape(-1)

    if np.isnan(oof).any():
        raise RuntimeError(f"Incomplete OOF predictions for {fruit}.")

    metrics = calculate_metrics(y_fruit, oof)
    separate_metrics.append({
        "model": f"Separate {fruit}",
        "fruit_type": fruit,
        "groups": unique_groups,
        **metrics
    })

    out = subset[[FRUIT, VARIETY, GROUP, TARGET]].copy()
    out["model"] = f"Separate {fruit}"
    out["oof_prediction"] = oof
    out["oof_residual"] = y_fruit - oof
    separate_predictions.append(out)

    print(
        f"Separate {fruit}: groups={unique_groups}, "
        f"RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f} | "
        f"R2={metrics['r2']:.4f}"
    )

combined_metrics_df = pd.DataFrame(combined_metrics)
separate_metrics_df = pd.DataFrame(separate_metrics)
all_predictions_df = pd.concat(
    combined_predictions + separate_predictions, ignore_index=True
)

# Fruit-wise metrics for the two combined models, plus separate-model results.
fruitwise_rows = []
for model_name, part in all_predictions_df.groupby("model"):
    for fruit, fruit_part in part.groupby(FRUIT):
        actual = fruit_part[TARGET].to_numpy()
        predicted = fruit_part["oof_prediction"].to_numpy()
        fruitwise_rows.append({
            "model": model_name,
            "fruit_type": fruit,
            **calculate_metrics(actual, predicted)
        })

fruitwise_df = pd.DataFrame(fruitwise_rows)

combined_metrics_df.to_csv(
    OUT_DIR / "fruit_effect_combined_model_metrics.csv", index=False
)
separate_metrics_df.to_csv(
    OUT_DIR / "fruit_effect_separate_model_metrics.csv", index=False
)
fruitwise_df.to_csv(
    OUT_DIR / "fruit_effect_fruitwise_metrics.csv", index=False
)
all_predictions_df.to_csv(
    OUT_DIR / "fruit_effect_oof_predictions.csv", index=False
)

print("\nCombined model comparison:")
print(combined_metrics_df.round(4).to_string(index=False))

print("\nFruit-wise metrics for all configurations:")
print(fruitwise_df.sort_values(["model", "fruit_type"]).round(4).to_string(index=False))

print("\nSaved:")
print(" - data/processed/fruit_effect_combined_model_metrics.csv")
print(" - data/processed/fruit_effect_separate_model_metrics.csv")
print(" - data/processed/fruit_effect_fruitwise_metrics.csv")
print(" - data/processed/fruit_effect_oof_predictions.csv")

print("\nInterpretation note:")
print("- Compare combined spectral-only against combined spectral + fruit type.")
print("- Compare separate fruit models with the combined model's fruit-wise metrics.")
print("- Separate-model scores use fruit-specific GroupKFold splits; they are diagnostic,")
print("  and should not be treated as directly identical to the pooled combined score.")
print("- Apple groups remain provisional measurement groups, not verified fruit IDs.")
