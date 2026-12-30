"""
Train the final Guava + Mango Brix regression model.

This fits the selected Script 23 Extra Trees pipeline on all available
original-scope observations after the modelling/validation experiments.
The saved artifact includes median imputation, categorical encoding, and
the Extra Trees regressor, so inference uses the same preprocessing.

Run from the repository root:
    python .\train_final_model.py
"""

from pathlib import Path
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "final_model.joblib"
METADATA_PATH = MODEL_DIR / "final_model_metadata.json"

TARGET = "brix"
GROUP = "group_id"
FRUIT = "fruit_type"
VARIETY = "variety"
CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]
CATEGORICAL = [FRUIT, VARIETY]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    source = pd.read_csv(DATA_PATH)
    required = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
    missing = [column for column in required if column not in source.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Match Script 23's original-scope filtering and column preparation.
    df = source[source[FRUIT].isin(["Guava", "Mango"])].copy().reset_index(drop=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for column in CHANNELS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing or non-numeric Brix values.")
    if df[GROUP].isna().any():
        raise ValueError("Physical-fruit group_id contains missing values.")
    if df[CATEGORICAL].isna().any().any():
        raise ValueError("Fruit type or variety contains missing values.")
    if set(df[FRUIT].unique()) != {"Guava", "Mango"}:
        raise ValueError("Expected both Guava and Mango in the training data.")

    X = df[CHANNELS + CATEGORICAL].copy()
    y = df[TARGET].to_numpy(float)

    preprocess = ColumnTransformer([
        ("spectral", SimpleImputer(strategy="median"), CHANNELS),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL
        )
    ])

    model = Pipeline([
        ("preprocess", preprocess),
        ("model", ExtraTreesRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("Training final Guava + Mango Brix model...")
    print(f"Observations: {len(df)}")
    print(f"Physical-fruit groups: {df[GROUP].nunique()}")
    print(f"Guava observations: {(df[FRUIT] == 'Guava').sum()}")
    print(f"Mango observations: {(df[FRUIT] == 'Mango').sum()}")
    print("Features: 18 spectral channels + fruit type + variety")

    model.fit(X, y)
    joblib.dump(model, MODEL_PATH, compress=3)

    metadata = {
        "model_name": "Final Extra Trees Brix Regressor",
        "target": TARGET,
        "scope": ["Guava", "Mango"],
        "training_observations": int(len(df)),
        "physical_fruit_groups": int(df[GROUP].nunique()),
        "fruit_counts": {
            str(k): int(v) for k, v in df[FRUIT].value_counts().items()
        },
        "variety_counts": {
            f"{fruit} | {variety}": int(count)
            for (fruit, variety), count in
            df.groupby([FRUIT, VARIETY]).size().items()
        },
        "spectral_features": CHANNELS,
        "categorical_features": CATEGORICAL,
        "target": TARGET,
        "preprocessing": {
            "spectral_missing_values": "Median imputation fitted on training data",
            "categorical_encoding": "OneHotEncoder(handle_unknown='ignore')"
        },
        "estimator": "sklearn.ensemble.ExtraTreesRegressor",
        "hyperparameters": {
            "n_estimators": 300,
            "max_depth": 20,
            "min_samples_leaf": 2,
            "max_features": 0.7,
            "random_state": 42
        },
        "validation_reference": {
            "method": "5-fold GroupKFold by physical-fruit group_id",
            "observations": 442,
            "groups": 213,
            "rmse_brix": 1.7889,
            "mae_brix": 1.3496,
            "r2": 0.8911,
            "note": (
                "These are Script 23 out-of-fold validation results, "
                "not training-set metrics for the final full-data fit."
            )
        },
        "software": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__
        }
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    # Reload once to verify the artifact is readable and produces predictions.
    reloaded = joblib.load(MODEL_PATH)
    sample_predictions = reloaded.predict(X.iloc[:5])
    if len(sample_predictions) != 5 or not np.isfinite(sample_predictions).all():
        raise RuntimeError("Saved model verification failed.")

    print("\nFinal model trained and verified.")
    print(f"Model: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Metadata: {METADATA_PATH.relative_to(ROOT)}")
    print(f"Model size: {MODEL_PATH.stat().st_size / 1024:.1f} KB")
    print("Sample predictions:", np.round(sample_predictions, 3).tolist())
    print(
        "\nNote: the saved model is fitted on all 442 original-scope "
        "observations. Report the Script 23 GroupKFold metrics as "
        "validation performance; do not report training fit as test performance."
    )


if __name__ == "__main__":
    main()
