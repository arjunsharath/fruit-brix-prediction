"""First grouped-CV regression experiment on raw and white-referenced spectra.

Compares training-fold mean baselines, PLS regression and Ridge regression.
All preprocessing is inside each fold. Grouping uses physical fruit identity.
This is a baseline experiment, not a tuned final model.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "subsample_analysis_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]


def metrics(y_true, y_pred):
    return {"n": len(y_true), "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan}


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Analysis dataset not found: {DATA_PATH}. Run 09_spectral_reference_correction.py first.")
    df = pd.read_csv(DATA_PATH)
    required = ["fruit_type", "harmonised_variety", "fruit_id", "brix_value", *CHANNELS]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["brix_value"] = pd.to_numeric(df["brix_value"], errors="coerce")
    df = df.dropna(subset=["fruit_type", "harmonised_variety", "fruit_id", "brix_value"]).copy()
    df["fruit_group"] = (df["fruit_type"].astype(str) + "|" + df["harmonised_variety"].astype(str) + "|" + df["fruit_id"].astype(str))
    groups = df["fruit_group"]
    n_groups = groups.nunique()
    n_splits = min(5, n_groups)
    if n_splits < 2:
        raise ValueError("At least two physical fruit groups are required for grouped CV.")
    splitter = GroupKFold(n_splits=n_splits)

    feature_sets = {"raw_mean_intensity": CHANNELS}
    aw_cols = [f"A_W_{c}" for c in CHANNELS]
    if set(aw_cols).issubset(df.columns):
        feature_sets["white_referenced_AW"] = aw_cols

    prediction_rows, result_rows = [], []
    for feature_name, feature_cols in feature_sets.items():
        X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
        y = df["brix_value"].to_numpy(dtype=float)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            train_meta, test_meta = df.iloc[train_idx], df.iloc[test_idx]

            # Baselines are calculated from training data only.
            type_means = train_meta.groupby("fruit_type")["brix_value"].mean()
            variety_means = train_meta.groupby(["fruit_type", "harmonised_variety"])["brix_value"].mean()
            pred_type = test_meta["fruit_type"].map(type_means).to_numpy(dtype=float)
            pred_variety = np.array([
                variety_means.get((r.fruit_type, r.harmonised_variety), type_means.get(r.fruit_type, np.nan))
                for r in test_meta.itertuples()
            ], dtype=float)
            for model_name, pred in [("fruit_type_mean_baseline", pred_type), ("variety_mean_baseline", pred_variety)]:
                for i, row_idx in enumerate(test_idx):
                    prediction_rows.append({"feature_set": feature_name, "model": model_name, "fold": fold,
                        "row_index": int(row_idx), "fruit_type": df.iloc[row_idx]["fruit_type"],
                        "variety": df.iloc[row_idx]["harmonised_variety"], "fruit_id": df.iloc[row_idx]["fruit_id"],
                        "actual_brix": y_test[i], "predicted_brix": pred[i]})

            models = {
                "PLS_3_components": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", PLSRegression(n_components=3, scale=False))]),
                "Ridge_alpha_1": Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=1.0))])
            }
            for model_name, model in models.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_train, y_train)
                    pred = np.asarray(model.predict(X_test)).reshape(-1)
                for i, row_idx in enumerate(test_idx):
                    prediction_rows.append({"feature_set": feature_name, "model": model_name, "fold": fold,
                        "row_index": int(row_idx), "fruit_type": df.iloc[row_idx]["fruit_type"],
                        "variety": df.iloc[row_idx]["harmonised_variety"], "fruit_id": df.iloc[row_idx]["fruit_id"],
                        "actual_brix": y_test[i], "predicted_brix": pred[i]})

    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(OUTPUT_DIR / "basic_model_heldout_predictions.csv", index=False)
    for (feature_set, model_name), part in predictions.groupby(["feature_set", "model"]):
        result_rows.append({"feature_set": feature_set, "model": model_name, **metrics(part["actual_brix"], part["predicted_brix"])})
        for fruit_type, sub in part.groupby("fruit_type"):
            result_rows.append({"feature_set": feature_set, "model": model_name, "fruit_type": fruit_type,
                                **metrics(sub["actual_brix"], sub["predicted_brix"])})
    results = pd.DataFrame(result_rows)
    results.to_csv(OUTPUT_DIR / "basic_model_metrics.csv", index=False)
    print("BASIC GROUPED REGRESSION EXPERIMENT")
    print("Subsamples evaluated:", len(df))
    print("Physical fruit groups:", n_groups)
    print("Outer folds:", n_splits)
    print("\nOverall results:")
    print(results[results["fruit_type"].isna() if "fruit_type" in results else results.index == results.index].to_string(index=False))
    print("\nSaved data/processed/basic_model_metrics.csv")
    print("Saved data/processed/basic_model_heldout_predictions.csv")


if __name__ == "__main__":
    main()
