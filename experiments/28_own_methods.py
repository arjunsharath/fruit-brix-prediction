"""
28_own_methods.py

Controlled comparison of feature engineering and model variants against
the exact Script 23 Guava + Mango baseline.

Primary data, row order, target, groups, categorical columns, preprocessing,
Extra Trees settings, and original GroupKFold split are inherited from
23_original_guava_mango_evaluation.py.

All candidates are evaluated on the same physical-fruit folds.
Five additional shuffled grouped splits are reported separately.
No pretrained models, sample removal, or sample weighting are used.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "brix"
GROUP = "group_id"
FRUIT = "fruit_type"
VARIETY = "variety"
CHANNELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "R",
    "I", "S", "J", "T", "U", "V", "W", "K", "L"
]
CATEGORICAL = [FRUIT, VARIETY]
ET_PARAMS = dict(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=2,
    max_features=0.7,
    random_state=42,
    n_jobs=-1
)


def calculate_metrics(y_true, y_pred, df):
    group_frame = pd.DataFrame({
        "group": df[GROUP].astype(str).to_numpy(),
        "actual": y_true,
        "predicted": y_pred
    }).groupby("group", sort=False)[["actual", "predicted"]].mean()

    result = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "fruit_level_mae": float(mean_absolute_error(
            group_frame["actual"], group_frame["predicted"]
        ))
    }

    for fruit in ["Guava", "Mango"]:
        mask = df[FRUIT].to_numpy() == fruit
        result[f"r2_{fruit.lower()}"] = float(
            r2_score(y_true[mask], y_pred[mask])
        )
    return result


def make_et_pipeline(numeric_columns, categorical_columns=CATEGORICAL):
    transformers = [
        ("numeric", SimpleImputer(strategy="median"), numeric_columns)
    ]
    if categorical_columns:
        transformers.append((
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ))

    preprocess = ColumnTransformer(transformers)
    return Pipeline([
        ("preprocess", preprocess),
        ("model", ExtraTreesRegressor(**ET_PARAMS))
    ])


def fit_predict_et(train_df, valid_df, numeric_columns):
    model = make_et_pipeline(numeric_columns)
    model.fit(train_df, train_df[TARGET].to_numpy(float))
    return model.predict(valid_df)


def shuffled_group_folds(groups, seed, n_splits=5):
    unique_groups = np.unique(groups)
    shuffled = np.random.default_rng(seed).permutation(unique_groups)
    for test_groups in np.array_split(shuffled, n_splits):
        test_mask = np.isin(groups, test_groups)
        yield np.where(~test_mask)[0], np.where(test_mask)[0]


def make_feature_frames(df):
    raw = df[CHANNELS].apply(pd.to_numeric, errors="coerce")
    features = {}

    # Candidate 1: exactly the Script 23 feature columns.
    features["1_baseline"] = df[CHANNELS + CATEGORICAL].copy()

    # Candidate 2: raw spectra plus row-wise SNV spectra.
    row_mean = raw.mean(axis=1)
    row_std = raw.std(axis=1).replace(0, np.nan)
    snv = raw.sub(row_mean, axis=0).div(row_std, axis=0)
    snv.columns = [f"snv_{c}" for c in CHANNELS]
    features["2_plus_snv"] = pd.concat(
        [df[CHANNELS + CATEGORICAL].copy(), snv], axis=1
    )

    # Candidate 3: raw spectra plus log differences between adjacent channels.
    log_raw = np.log(raw.where(raw > 0))
    log_ratios = log_raw.diff(axis=1).iloc[:, 1:]
    log_ratios.columns = [
        f"log_ratio_{CHANNELS[i]}_{CHANNELS[i + 1]}"
        for i in range(len(CHANNELS) - 1)
    ]
    features["3_plus_neighbour_ratios"] = pd.concat(
        [df[CHANNELS + CATEGORICAL].copy(), log_ratios], axis=1
    )

    # Candidate 4: raw spectra plus Script 09 white-referenced channels.
    white_columns = [f"A_W_{c}" for c in CHANNELS]
    if set(white_columns).issubset(df.columns):
        white = df[white_columns].apply(pd.to_numeric, errors="coerce").copy()
        features["4_plus_white_referenced"] = pd.concat(
            [df[CHANNELS + CATEGORICAL].copy(), white], axis=1
        )
    else:
        print(
            "Candidate 4 skipped: expected Script 09 columns "
            f"not found: {white_columns}"
        )

    # Candidate 5: only use precomputed per-observation reading-spread
    # columns if they are actually present in the Script 23 dataset.
    # Do not infer or fabricate spread from the averaged spectrum.
    spread_columns = [
        c for c in df.columns
        if c.startswith("reading_cv_") or c.startswith("cv_")
    ]
    if spread_columns:
        spread = df[spread_columns].apply(pd.to_numeric, errors="coerce")
        features["5_plus_reading_spread"] = pd.concat(
            [df[CHANNELS + CATEGORICAL].copy(), spread], axis=1
        )
    else:
        print(
            "Candidate 5 skipped: combined_fruit_dataset.csv does not "
            "contain verified per-observation repeated-reading spread "
            "columns. No substitute feature will be fabricated."
        )

    return raw, features


def predict_variety_centred(train_df, valid_df, raw):
    """
    Candidate 6.

    For each training observation, calculate its variety Brix and spectral
    centres without using any observation from the same physical-fruit group.
    Validation observations use centres calculated from the full training fold.
    """
    train_groups = train_df[GROUP].astype(str).to_numpy()
    train_varieties = train_df[VARIETY].astype(str).to_numpy()
    valid_varieties = valid_df[VARIETY].astype(str).to_numpy()
    y_train = train_df[TARGET].to_numpy(float)

    train_raw = raw.loc[train_df.index]
    valid_raw = raw.loc[valid_df.index]

    # Full training-fold centres for validation.
    full_y_means = train_df.groupby(VARIETY)[TARGET].mean()
    full_x_means = train_raw.groupby(train_varieties).mean()
    global_y_mean = float(np.mean(y_train))
    global_x_mean = train_raw.mean(axis=0)

    valid_y_base = np.array([
        full_y_means.get(v, global_y_mean) for v in valid_varieties
    ])
    valid_x_base = np.vstack([
        full_x_means.loc[v].to_numpy() if v in full_x_means.index
        else global_x_mean.to_numpy()
        for v in valid_varieties
    ])
    valid_deviation = valid_raw.to_numpy() - valid_x_base

    # Leave-one-physical-fruit-group-out centres for training residuals.
    train_y_base = np.empty(len(train_df), dtype=float)
    train_x_base = np.empty((len(train_df), len(CHANNELS)), dtype=float)

    for group in np.unique(train_groups):
        held_mask = train_groups == group
        keep_mask = ~held_mask
        if not keep_mask.any():
            # Defensive fallback; with 5-fold CV this should not occur.
            remaining_y = global_y_mean
            remaining_x = global_x_mean.to_numpy()
            group_varieties = np.unique(train_varieties[held_mask])
            for v in group_varieties:
                train_y_base[held_mask & (train_varieties == v)] = remaining_y
                train_x_base[held_mask & (train_varieties == v)] = remaining_x
            continue

        remaining = train_df.iloc[np.where(keep_mask)[0]]
        remaining_raw = train_raw.iloc[np.where(keep_mask)[0]]
        y_means = remaining.groupby(VARIETY)[TARGET].mean()
        x_means = remaining_raw.groupby(remaining[VARIETY].astype(str)).mean()

        for v in np.unique(train_varieties[held_mask]):
            local_mask = held_mask & (train_varieties == v)
            train_y_base[local_mask] = float(y_means.get(v, global_y_mean))
            centre = (
                x_means.loc[v].to_numpy()
                if v in x_means.index else global_x_mean.to_numpy()
            )
            train_x_base[local_mask] = centre

    train_deviation = train_raw.to_numpy() - train_x_base
    train_residual = y_train - train_y_base

    train_features = pd.DataFrame(
        train_deviation,
        columns=[f"centred_{c}" for c in CHANNELS],
        index=train_df.index
    )
    valid_features = pd.DataFrame(
        valid_deviation,
        columns=[f"centred_{c}" for c in CHANNELS],
        index=valid_df.index
    )

    train_features[FRUIT] = train_df[FRUIT].to_numpy()
    train_features[VARIETY] = train_df[VARIETY].to_numpy()
    valid_features[FRUIT] = valid_df[FRUIT].to_numpy()
    valid_features[VARIETY] = valid_df[VARIETY].to_numpy()

    model = make_et_pipeline(
        [f"centred_{c}" for c in CHANNELS],
        CATEGORICAL
    )
    model.fit(train_features, train_residual)
    return valid_y_base + model.predict(valid_features)


def predict_per_variety(train_df, valid_df, raw, baseline_predictions):
    """
    Candidate 7: fit separate spectral-only Extra Trees models for varieties
    with at least 15 distinct training physical-fruit groups. For smaller
    varieties, retain the exact baseline prediction.
    """
    predictions = baseline_predictions.copy()
    train_varieties = train_df[VARIETY].astype(str).to_numpy()
    valid_varieties = valid_df[VARIETY].astype(str).to_numpy()
    train_groups = train_df[GROUP].astype(str).to_numpy()

    for variety in np.unique(valid_varieties):
        train_mask = train_varieties == variety
        valid_mask = valid_varieties == variety
        n_groups = len(np.unique(train_groups[train_mask]))

        if n_groups < 15 or not valid_mask.any():
            continue

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(**ET_PARAMS))
        ])
        X_train = raw.loc[train_df.index[train_mask]]
        X_valid = raw.loc[valid_df.index[valid_mask]]
        model.fit(X_train, train_df.loc[train_df.index[train_mask], TARGET])
        predictions[valid_mask] = model.predict(X_valid)

    return predictions


def predict_et_ridge_average(train_df, valid_df, ratio_features):
    """
    Candidate 8: equal-weight average of Extra Trees and Ridge using raw
    spectra, neighbouring-channel log ratios, fruit type and variety.
    """
    train_X = ratio_features.loc[train_df.index].copy()
    valid_X = ratio_features.loc[valid_df.index].copy()
    numeric = [c for c in train_X.columns if c not in CATEGORICAL]

    et = make_et_pipeline(numeric, CATEGORICAL)
    et.fit(train_X, train_df[TARGET].to_numpy(float))
    et_prediction = et.predict(valid_X)

    # Ridge uses fold-fitted median imputation, scaling, and one-hot encoding.
    numeric_pre = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pre = OneHotEncoder(handle_unknown="ignore")
    prep = ColumnTransformer([
        ("numeric", numeric_pre, numeric),
        ("categorical", categorical_pre, CATEGORICAL)
    ])
    ridge = Pipeline([
        ("preprocess", prep),
        ("model", Ridge(alpha=1.0))
    ])
    ridge.fit(train_X, train_df[TARGET].to_numpy(float))
    ridge_prediction = ridge.predict(valid_X)

    return (et_prediction + ridge_prediction) / 2.0


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run the existing dataset preparation scripts first."
        )

    all_df = pd.read_csv(DATA_PATH)
    required = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
    missing = [c for c in required if c not in all_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Match Script 23 exactly: filter, copy, reset row index, target conversion.
    df = all_df[all_df[FRUIT].isin(["Guava", "Mango"])].copy().reset_index(drop=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for channel in CHANNELS:
        df[channel] = pd.to_numeric(df[channel], errors="coerce")

    if df[TARGET].isna().any() or df[GROUP].isna().any():
        raise ValueError("Missing Brix or group_id values.")
    if set(df[FRUIT].unique()) != {"Guava", "Mango"}:
        raise ValueError("Both Guava and Mango must be present.")

    df[VARIETY] = df[VARIETY].astype(str)
    df[FRUIT] = df[FRUIT].astype(str)
    y = df[TARGET].to_numpy(float)
    groups = df[GROUP].astype(str).to_numpy()

    if len(df) != 442 or pd.Series(groups).nunique() != 213:
        warnings.warn(
            "Dataset dimensions differ from the recorded Script 23 run: "
            f"{len(df)} observations, {pd.Series(groups).nunique()} groups."
        )

    raw, feature_sets = make_feature_frames(df)

    # Exact Script 23 original folds.
    original_folds = list(
        GroupKFold(n_splits=5).split(df, y, groups)
    )

    split_definitions = {"original": original_folds}
    for seed in range(5):
        split_definitions[f"shuffle_{seed}"] = list(
            shuffled_group_folds(groups, seed, n_splits=5)
        )

    print("Script 28: controlled own-method comparison")
    print(f"Observations: {len(df)}")
    print(f"Physical-fruit groups: {pd.Series(groups).nunique()}")
    print("Target: brix | Fruits: Guava and Mango")
    print("Original split: exact Script 23 GroupKFold construction")
    print("Additional splits: five shuffled grouped five-fold splits")
    print("Extra Trees parameters:", ET_PARAMS)
    print()

    all_rows = []
    prediction_rows = []

    for split_name, folds in split_definitions.items():
        oof = {}
        for model_name in feature_sets:
            oof[model_name] = np.full(len(df), np.nan)
        for model_name in [
            "6_variety_centred",
            "7_per_variety",
            "8_trees_ridge_average"
        ]:
            oof[model_name] = np.full(len(df), np.nan)

        for train_idx, valid_idx in folds:
            train_df = df.iloc[train_idx].copy()
            valid_df = df.iloc[valid_idx].copy()

            # Candidates 1–5.
            for model_name, feature_df in feature_sets.items():
                numeric = [
                    c for c in feature_df.columns if c not in CATEGORICAL
                ]
                train_features = feature_df.iloc[train_idx].copy()
                valid_features = feature_df.iloc[valid_idx].copy()
                model = make_et_pipeline(numeric, CATEGORICAL)
                model.fit(train_features, y[train_idx])
                oof[model_name][valid_idx] = model.predict(valid_features)

            # Candidate 6: group-excluded variety centring.
            oof["6_variety_centred"][valid_idx] = predict_variety_centred(
                train_df, valid_df, raw
            )

            # Candidate 7: variety-specific models, baseline fallback.
            oof["7_per_variety"][valid_idx] = predict_per_variety(
                train_df,
                valid_df,
                raw,
                oof["1_baseline"][valid_idx]
            )

            # Candidate 8: Extra Trees + Ridge average.
            oof["8_trees_ridge_average"][valid_idx] = predict_et_ridge_average(
                train_df,
                valid_df,
                feature_sets["3_plus_neighbour_ratios"]
            )

        for model_name, predictions in oof.items():
            if np.isnan(predictions).any():
                raise RuntimeError(
                    f"Incomplete OOF predictions: {split_name}, {model_name}"
                )
            metrics = calculate_metrics(y, predictions, df)
            all_rows.append({
                "split": split_name,
                "model": model_name,
                **metrics
            })
            if split_name == "original":
                for i in range(len(df)):
                    prediction_rows.append({
                        "model": model_name,
                        "row_index": i,
                        GROUP: df.iloc[i][GROUP],
                        FRUIT: df.iloc[i][FRUIT],
                        VARIETY: df.iloc[i][VARIETY],
                        "actual_brix": y[i],
                        "predicted_brix": predictions[i],
                        "residual": y[i] - predictions[i]
                    })

        print(f"Finished {split_name}")

    results = pd.DataFrame(all_rows)
    original = results[results["split"] == "original"].copy()
    shuffled = results[results["split"] != "original"].copy()

    # Baseline check against the historical Script 23 result.
    baseline = original[original["model"] == "1_baseline"].iloc[0]
    print("\nORIGINAL SPLIT — baseline reproduction check")
    print(
        f"1_baseline: RMSE={baseline['rmse']:.4f}, "
        f"MAE={baseline['mae']:.4f}, R2={baseline['r2']:.4f}"
    )
    print("Historical Script 23 reference: RMSE=1.7889, MAE=1.3496, R2=0.8911")
    print(
        "Baseline RMSE difference from historical reference: "
        f"{baseline['rmse'] - 1.7889:+.4f}"
    )

    print("\nORIGINAL SPLIT — all candidates")
    print(
        original.drop(columns="split")
        .sort_values("rmse")
        .round(4)
        .to_string(index=False)
    )

    summary = shuffled.groupby("model").agg(
        mean_rmse=("rmse", "mean"),
        std_rmse=("rmse", "std"),
        mean_mae=("mae", "mean"),
        mean_r2=("r2", "mean"),
        mean_fruit_level_mae=("fruit_level_mae", "mean")
    )
    rmse_wide = shuffled.pivot(
        index="split", columns="model", values="rmse"
    )
    summary["shuffles_beating_baseline"] = (
        rmse_wide.lt(rmse_wide["1_baseline"], axis=0).sum()
    )
    summary["mean_rmse_improvement_vs_baseline"] = (
        summary.loc["1_baseline", "mean_rmse"] - summary["mean_rmse"]
    )
    summary = summary.sort_values("mean_rmse")

    print("\nMEAN OF FIVE SHUFFLED SPLITS")
    print(summary.round(4).to_string())

    results.to_csv(OUT_DIR / "28_own_methods_all_splits.csv", index=False)
    summary.to_csv(OUT_DIR / "28_own_methods_summary.csv")
    original.to_csv(OUT_DIR / "28_own_methods_original_split.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        OUT_DIR / "28_own_methods_original_oof_predictions.csv",
        index=False
    )

    print("\nSaved:")
    print(" - data/processed/28_own_methods_all_splits.csv")
    print(" - data/processed/28_own_methods_summary.csv")
    print(" - data/processed/28_own_methods_original_split.csv")
    print(" - data/processed/28_own_methods_original_oof_predictions.csv")
    print("\nInterpretation reminders:")
    print(" - Candidate 1 must reproduce Script 23 before comparing improvements.")
    print(" - Five shuffled splits are stability checks, not an independent test set.")
    print(" - Candidate 5 is included only if verified reading-spread columns exist.")
    print(" - Candidate 6 uses leave-one-physical-fruit-group-out training centres.")
    print(" - Candidate 7 uses the global baseline for varieties with <15 training groups.")
    print(" - No sample weighting or outlier removal is applied.")


if __name__ == "__main__":
    main()
