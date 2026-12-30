"""
24_variety_generalisation.py

Leave-One-Variety-Out (LOVO) evaluation on the original Guava + Mango dataset.

Each iteration holds out every observation from one named variety. The model is
trained on the other varieties and evaluated on the unseen variety. This tests
generalisation to a variety absent from training, rather than merely to new
physical fruits from known varieties.

Compares:
1. Spectral channels only.
2. Spectral channels + fruit type.
3. Spectral channels + fruit type + variety label.

For model 3, OneHotEncoder(handle_unknown="ignore") means the held-out variety
has no learned category effect at prediction time. It is included as a
diagnostic comparison, not as a claim that the model knows the unseen variety.

Uses the fixed Extra Trees settings from Script 21. No weighting or tuning.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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

df_all = pd.read_csv(DATA_PATH)
required = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
missing = [c for c in required if c not in df_all.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df_all[df_all[FRUIT].isin(["Guava", "Mango"])].copy().reset_index(drop=True)
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
for col in CHANNELS:
    df[col] = pd.to_numeric(df[col], errors="coerce")
if df[TARGET].isna().any() or df[GROUP].isna().any():
    raise ValueError("Missing Brix or group_id values.")
if df[[FRUIT, VARIETY]].isna().any().any():
    raise ValueError("Missing fruit type or variety labels.")

def make_model(categorical_features):
    transformers = [
        ("spectral", SimpleImputer(strategy="median"), CHANNELS)
    ]
    if categorical_features:
        transformers.append((
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ))
    preprocessor = ColumnTransformer(transformers)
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

def metric_values(actual, predicted):
    return {
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted) if len(actual) > 1 else np.nan
    }

configs = [
    ("Spectral only", []),
    ("Spectral + fruit type", [FRUIT]),
    ("Spectral + fruit type + variety", [FRUIT, VARIETY])
]

varieties = sorted(df[VARIETY].unique())
prediction_frames = []
variety_rows = []
fold_rows = []

print("Starting Leave-One-Variety-Out evaluation...")
print(f"Observations: {len(df)}")
print(f"Unique physical groups: {df[GROUP].nunique()}")
print(f"Named varieties: {len(varieties)}")
print("Each variety is held out completely in turn.")
print("Extra Trees: 300 trees, depth 20, leaf 2, max_features 0.7")
print("Sample weighting: none")

for model_name, categorical in configs:
    feature_cols = CHANNELS + categorical
    X = df[feature_cols].copy()
    oof = np.full(len(df), np.nan)
    heldout_name = np.full(len(df), "", dtype=object)

    for variety in varieties:
        test_mask = df[VARIETY].eq(variety).to_numpy()
        train_idx = np.flatnonzero(~test_mask)
        test_idx = np.flatnonzero(test_mask)

        if len(test_idx) == 0 or len(train_idx) == 0:
            continue

        # Ensure no physical group is split between train and test.
        train_groups = set(df.iloc[train_idx][GROUP].astype(str))
        test_groups = set(df.iloc[test_idx][GROUP].astype(str))
        overlap = train_groups.intersection(test_groups)
        if overlap:
            raise RuntimeError(
                f"Group leakage while holding out {variety}: {len(overlap)} groups overlap."
            )

        model = make_model(categorical)
        model.fit(X.iloc[train_idx], df.iloc[train_idx][TARGET].to_numpy())
        pred = np.asarray(model.predict(X.iloc[test_idx])).reshape(-1)

        oof[test_idx] = pred
        heldout_name[test_idx] = variety

        actual = df.iloc[test_idx][TARGET].to_numpy()
        variety_rows.append({
            "model": model_name,
            "held_out_variety": variety,
            "fruit_type": df.iloc[test_idx][FRUIT].iloc[0],
            "observations": len(test_idx),
            "groups": df.iloc[test_idx][GROUP].nunique(),
            **metric_values(actual, pred)
        })
        fold_rows.append({
            "model": model_name,
            "held_out_variety": variety,
            "training_observations": len(train_idx),
            "training_groups": len(train_groups),
            "test_observations": len(test_idx),
            "test_groups": len(test_groups)
        })

    if np.isnan(oof).any():
        raise RuntimeError(f"Incomplete held-out predictions for {model_name}.")

    out = df[[FRUIT, VARIETY, GROUP, TARGET]].copy()
    out["model"] = model_name
    out["held_out_variety"] = heldout_name
    out["oof_prediction"] = oof
    out["oof_residual"] = out[TARGET].to_numpy() - oof
    prediction_frames.append(out)

    overall = metric_values(df[TARGET].to_numpy(), oof)
    print(
        f"{model_name}: RMSE={overall['rmse']:.4f} | "
        f"MAE={overall['mae']:.4f} | R2={overall['r2']:.4f}"
    )

predictions = pd.concat(prediction_frames, ignore_index=True)
variety_metrics = pd.DataFrame(variety_rows)
fold_info = pd.DataFrame(fold_rows)

overall_rows = []
for model_name, part in predictions.groupby("model"):
    overall_rows.append({
        "model": model_name,
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        **metric_values(part[TARGET].to_numpy(), part["oof_prediction"].to_numpy())
    })
overall_metrics = pd.DataFrame(overall_rows).sort_values("rmse")

fruit_rows = []
for (model_name, fruit), part in predictions.groupby(["model", FRUIT]):
    fruit_rows.append({
        "model": model_name,
        "fruit_type": fruit,
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        **metric_values(part[TARGET].to_numpy(), part["oof_prediction"].to_numpy())
    })
fruit_metrics = pd.DataFrame(fruit_rows)

overall_metrics.to_csv(OUT_DIR / "variety_generalisation_overall_metrics.csv", index=False)
variety_metrics.to_csv(OUT_DIR / "variety_generalisation_by_heldout_variety.csv", index=False)
fruit_metrics.to_csv(OUT_DIR / "variety_generalisation_fruitwise_metrics.csv", index=False)
predictions.to_csv(OUT_DIR / "variety_generalisation_oof_predictions.csv", index=False)
fold_info.to_csv(OUT_DIR / "variety_generalisation_fold_details.csv", index=False)

print("\nOverall Leave-One-Variety-Out metrics:")
print(overall_metrics.round(4).to_string(index=False))
print("\nMetrics for each held-out variety:")
print(variety_metrics.sort_values(["model", "held_out_variety"]).round(4).to_string(index=False))
print("\nFruit-wise metrics:")
print(fruit_metrics.sort_values(["model", "fruit_type"]).round(4).to_string(index=False))
print("\nHeld-out variety sizes:")
print(
    df.groupby([FRUIT, VARIETY])
      .agg(observations=(TARGET, "size"), groups=(GROUP, "nunique"))
      .reset_index()
      .to_string(index=False)
)

print("\nSaved:")
print(" - data/processed/variety_generalisation_overall_metrics.csv")
print(" - data/processed/variety_generalisation_by_heldout_variety.csv")
print(" - data/processed/variety_generalisation_fruitwise_metrics.csv")
print(" - data/processed/variety_generalisation_oof_predictions.csv")
print(" - data/processed/variety_generalisation_fold_details.csv")

print("\nCritical interpretation:")
print("- This is a stricter test than GroupKFold over known varieties.")
print("- The held-out variety is absent from training in each iteration.")
print("- Indian Guava has only one physical group; its result is highly uncertain.")
print("- The pooled score is influenced by differences in Brix between varieties.")
print("- This evaluates unseen varieties within Guava/Mango, not unseen fruit species.")
