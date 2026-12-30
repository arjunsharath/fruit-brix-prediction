"""
23_original_guava_mango_evaluation.py

Primary-scope evaluation using only the original Guava and Mango observations.
Compares spectral-only, spectral + fruit type, and spectral + fruit type + variety.
Uses identical five-fold GroupKFold splits and tuned Extra Trees settings.
No weighting, sample removal, or hyperparameter tuning.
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

TARGET, GROUP, FRUIT, VARIETY = "brix", "group_id", "fruit_type", "variety"
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R",
            "I", "S", "J", "T", "U", "V", "W", "K", "L"]

all_df = pd.read_csv(DATA_PATH)
required = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
missing = [c for c in required if c not in all_df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = all_df[all_df[FRUIT].isin(["Guava", "Mango"])].copy().reset_index(drop=True)
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
for c in CHANNELS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
if df[TARGET].isna().any() or df[GROUP].isna().any():
    raise ValueError("Missing Brix or group_id values.")
if set(df[FRUIT].unique()) != {"Guava", "Mango"}:
    raise ValueError("Both Guava and Mango must be present.")

y = df[TARGET].to_numpy()
groups = df[GROUP].astype(str).to_numpy()
n_groups = pd.Series(groups).nunique()
if n_groups < 5:
    raise ValueError("At least five unique groups are required.")
folds = list(GroupKFold(n_splits=5).split(df, y, groups))

def make_model(categorical):
    transformers = [
        ("spectral", SimpleImputer(strategy="median"), CHANNELS)
    ]
    if categorical:
        transformers.append((
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        ))
    prep = ColumnTransformer(transformers)
    return Pipeline([
        ("preprocess", prep),
        ("model", ExtraTreesRegressor(
            n_estimators=300, max_depth=20, min_samples_leaf=2,
            max_features=0.7, random_state=42, n_jobs=-1
        ))
    ])

def calc(y_true, y_pred):
    return {
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan
    }

configs = [
    ("Spectral only", []),
    ("Spectral + fruit type", [FRUIT]),
    ("Spectral + fruit type + variety", [FRUIT, VARIETY])
]

pred_frames, overall_rows = [], []
print("Starting original Guava–Mango evaluation...")
print(f"Observations: {len(df)}")
print(f"Unique groups: {n_groups}")
print("GroupKFold splits: 5")
print("Fruit types: Guava and Mango only")
print("Extra Trees: 300 trees, depth 20, leaf 2, max_features 0.7")
print("Sample weighting: none")

for name, categorical in configs:
    feature_cols = CHANNELS + categorical
    X = df[feature_cols].copy()
    oof = np.full(len(df), np.nan)

    for train_idx, valid_idx in folds:
        model = make_model(categorical)
        model.fit(X.iloc[train_idx], y[train_idx])
        oof[valid_idx] = np.asarray(
            model.predict(X.iloc[valid_idx])
        ).reshape(-1)

    if np.isnan(oof).any():
        raise RuntimeError(f"Incomplete OOF predictions: {name}")

    overall_rows.append({
        "model": name, "observations": len(df), "groups": n_groups,
        **calc(y, oof)
    })
    out = df[[FRUIT, VARIETY, GROUP, TARGET]].copy()
    out["model"] = name
    out["oof_prediction"] = oof
    out["oof_residual"] = y - oof
    pred_frames.append(out)
    print(f"{name}: RMSE={overall_rows[-1]['rmse']:.4f} | "
          f"MAE={overall_rows[-1]['mae']:.4f} | R2={overall_rows[-1]['r2']:.4f}")

overall = pd.DataFrame(overall_rows).sort_values("rmse")
preds = pd.concat(pred_frames, ignore_index=True)

fruit_rows, variety_rows = [], []
for (model_name, fruit), part in preds.groupby(["model", FRUIT]):
    fruit_rows.append({
        "model": model_name, "fruit_type": fruit,
        "observations": len(part), "groups": part[GROUP].nunique(),
        **calc(part[TARGET].to_numpy(), part["oof_prediction"].to_numpy())
    })
for (model_name, fruit, variety), part in preds.groupby(["model", FRUIT, VARIETY]):
    variety_rows.append({
        "model": model_name, "fruit_type": fruit, "variety": variety,
        "observations": len(part), "groups": part[GROUP].nunique(),
        **calc(part[TARGET].to_numpy(), part["oof_prediction"].to_numpy())
    })

fruit_metrics = pd.DataFrame(fruit_rows)
variety_metrics = pd.DataFrame(variety_rows)
overall.to_csv(OUT_DIR / "original_guava_mango_model_comparison.csv", index=False)
fruit_metrics.to_csv(OUT_DIR / "original_guava_mango_fruitwise_metrics.csv", index=False)
variety_metrics.to_csv(OUT_DIR / "original_guava_mango_variety_metrics.csv", index=False)
preds.to_csv(OUT_DIR / "original_guava_mango_oof_predictions.csv", index=False)

print("\nOverall Guava–Mango comparison:")
print(overall.round(4).to_string(index=False))
print("\nFruit-wise metrics:")
print(fruit_metrics.sort_values(["model", "fruit_type"]).round(4).to_string(index=False))
print("\nVariety-wise metrics:")
print(variety_metrics.sort_values(["model", "fruit_type", "variety"]).round(4).to_string(index=False))
print("\nVariety observation counts:")
print(df.groupby([FRUIT, VARIETY]).agg(
    observations=(TARGET, "size"), groups=(GROUP, "nunique")
).reset_index().to_string(index=False))

print("\nSaved:")
print(" - data/processed/original_guava_mango_model_comparison.csv")
print(" - data/processed/original_guava_mango_fruitwise_metrics.csv")
print(" - data/processed/original_guava_mango_variety_metrics.csv")
print(" - data/processed/original_guava_mango_oof_predictions.csv")
print("\nNOTE: Variety features evaluate known varieties, not unseen-variety generalisation.")
print("GroupKFold keeps each group_id within one fold. Apple is excluded.")
