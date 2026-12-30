"""
27_controlled_regression_model_comparison.py

Controlled model comparison on the original Guava + Mango dataset.

Models:
1. Extra Trees (current baseline; fixed settings from Script 23)
2. Extra Trees with fold-safe linear calibration
3. Random Forest
4. HistGradientBoosting
5. RBF-SVR

Protocol:
- Original Guava + Mango scope only.
- Five-fold GroupKFold; the same outer folds are used for every model.
- All preprocessing is fitted inside each training fold.
- Extra Trees calibration is learned from inner GroupKFold OOF predictions
  generated only from the outer training partition.
- No sample removal or sample weighting.
- This is a controlled model comparison, not a final independent test.

Outputs are saved in data/processed/ and figures/.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "combined_fruit_dataset.csv"
OUT_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "brix"
GROUP = "group_id"
FRUIT = "fruit_type"
VARIETY = "variety"
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R",
            "I", "S", "J", "T", "U", "V", "W", "K", "L"]
CATEGORICAL = [FRUIT, VARIETY]
OUTER_SPLITS = 5
INNER_SPLITS = 4
RANDOM_STATE = 42

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Required dataset not found: {DATA_PATH}")

all_data = pd.read_csv(DATA_PATH)
required = [TARGET, GROUP, FRUIT, VARIETY] + CHANNELS
missing = [c for c in required if c not in all_data.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = all_data[all_data[FRUIT].isin(["Guava", "Mango"])].copy()
df = df.reset_index(drop=True)

for col in [TARGET] + CHANNELS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[[TARGET, GROUP, FRUIT, VARIETY]].isna().any().any():
    raise ValueError("Missing target, group, fruit type or variety values.")
if df[CHANNELS].isna().all(axis=None):
    raise ValueError("All spectral values are missing.")

X = df[CHANNELS + CATEGORICAL].copy()
y = df[TARGET].to_numpy(dtype=float)
groups = df[GROUP].astype(str).to_numpy()

if pd.Series(groups).nunique() < max(OUTER_SPLITS, INNER_SPLITS):
    raise ValueError("Not enough physical-fruit groups for grouped CV.")

outer_cv = GroupKFold(n_splits=OUTER_SPLITS)
outer_folds = list(outer_cv.split(X, y, groups))

def make_one_hot():
    # Compatibility with sklearn versions before and after sparse_output.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def make_pipeline(model_name):
    spectral_steps = [("imputer", SimpleImputer(strategy="median"))]
    categorical_steps = [("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", make_one_hot())]

    if model_name == "RBF-SVR":
        spectral_steps.append(("scale", StandardScaler()))
        categorical_steps.append(("scale", StandardScaler(with_mean=False)))

    transformers = [
        ("spectral", Pipeline(spectral_steps), CHANNELS),
        ("categorical", Pipeline(categorical_steps), CATEGORICAL),
    ]
    prep = ColumnTransformer(transformers, remainder="drop")

    if model_name in ["Extra Trees", "Extra Trees calibrated"]:
        estimator = ExtraTreesRegressor(
            n_estimators=300, max_depth=20, min_samples_leaf=2,
            max_features=0.7, random_state=RANDOM_STATE, n_jobs=-1
        )
    elif model_name == "Random Forest":
        estimator = RandomForestRegressor(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            max_features=0.7, random_state=RANDOM_STATE, n_jobs=-1
        )
    elif model_name == "Hist Gradient Boosting":
        estimator = HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=RANDOM_STATE
        )
    elif model_name == "RBF-SVR":
        estimator = SVR(C=10.0, epsilon=0.2, kernel="rbf", gamma="scale")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("preprocess", prep), ("model", estimator)])

def metrics(actual, predicted):
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "bias_actual_minus_predicted": float(np.mean(actual - predicted)),
        "within_1_brix_pct": float(np.mean(np.abs(actual - predicted) <= 1) * 100),
    }

def fit_predict_calibrated_extra_trees(X_train, y_train, groups_train, X_test):
    """
    Train Extra Trees on the full outer training partition.
    Learn a linear calibration map using inner GroupKFold OOF predictions
    from that outer training partition only.
    """
    n_inner = min(INNER_SPLITS, pd.Series(groups_train).nunique())
    if n_inner < 2:
        raise ValueError("Not enough training groups for inner calibration.")

    inner_cv = GroupKFold(n_splits=n_inner)
    inner_oof = np.full(len(X_train), np.nan)

    for inner_train, inner_valid in inner_cv.split(
        X_train, y_train, groups_train
    ):
        inner_model = make_pipeline("Extra Trees")
        inner_model.fit(X_train.iloc[inner_train], y_train[inner_train])
        inner_oof[inner_valid] = inner_model.predict(X_train.iloc[inner_valid])

    if np.isnan(inner_oof).any():
        raise RuntimeError("Incomplete inner OOF predictions for calibration.")

    calibrator = LinearRegression()
    calibrator.fit(inner_oof.reshape(-1, 1), y_train)

    final_model = make_pipeline("Extra Trees")
    final_model.fit(X_train, y_train)
    raw_test_prediction = final_model.predict(X_test)
    calibrated_test_prediction = calibrator.predict(
        np.asarray(raw_test_prediction).reshape(-1, 1)
    )
    return calibrated_test_prediction, float(calibrator.coef_[0]), float(calibrator.intercept_)

model_names = [
    "Extra Trees",
    "Extra Trees calibrated",
    "Random Forest",
    "Hist Gradient Boosting",
    "RBF-SVR",
]

prediction_rows = []
calibration_rows = []

print("Starting controlled model comparison...")
print(f"Observations: {len(df)}")
print(f"Physical-fruit groups: {pd.Series(groups).nunique()}")
print(f"Outer validation: {OUTER_SPLITS}-fold GroupKFold")
print(f"Models: {', '.join(model_names)}")
print("Features: 18 spectral channels + fruit type + variety")
print("No sample weighting or removal.")

for fold_number, (train_idx, valid_idx) in enumerate(outer_folds, start=1):
    X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
    y_train, y_valid = y[train_idx], y[valid_idx]
    groups_train = groups[train_idx]

    print(f"\nOuter fold {fold_number}/{OUTER_SPLITS}: "
          f"train={len(train_idx)}, validation={len(valid_idx)}, "
          f"train groups={pd.Series(groups_train).nunique()}, "
          f"validation groups={pd.Series(groups[valid_idx]).nunique()}")

    for model_name in model_names:
        if model_name == "Extra Trees calibrated":
            pred, slope, intercept = fit_predict_calibrated_extra_trees(
                X_train, y_train, groups_train, X_valid
            )
            calibration_rows.append({
                "fold": fold_number,
                "calibration_slope": slope,
                "calibration_intercept": intercept,
            })
        else:
            model = make_pipeline(model_name)
            model.fit(X_train, y_train)
            pred = model.predict(X_valid)

        for local_i, original_i in enumerate(valid_idx):
            prediction_rows.append({
                "model": model_name,
                "fold": fold_number,
                "row_index": int(original_i),
                FRUIT: df.iloc[original_i][FRUIT],
                VARIETY: df.iloc[original_i][VARIETY],
                GROUP: df.iloc[original_i][GROUP],
                "actual_brix": float(y_valid[local_i]),
                "predicted_brix": float(pred[local_i]),
                "residual": float(y_valid[local_i] - pred[local_i]),
            })

    print("  Completed all candidate models.")

predictions = pd.DataFrame(prediction_rows)
if predictions.empty:
    raise RuntimeError("No out-of-fold predictions were generated.")

# Overall pooled OOF metrics.
overall_rows = []
for model_name, part in predictions.groupby("model"):
    overall_rows.append({
        "model": model_name,
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        **metrics(part["actual_brix"].to_numpy(),
                  part["predicted_brix"].to_numpy())
    })
overall = pd.DataFrame(overall_rows).sort_values("rmse")

# Fruit-wise metrics.
fruit_rows = []
for (model_name, fruit), part in predictions.groupby(["model", FRUIT]):
    fruit_rows.append({
        "model": model_name,
        FRUIT: fruit,
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        **metrics(part["actual_brix"].to_numpy(),
                  part["predicted_brix"].to_numpy())
    })
fruit_metrics = pd.DataFrame(fruit_rows)

# Variety-wise metrics.
variety_rows = []
for (model_name, fruit, variety), part in predictions.groupby(
    ["model", FRUIT, VARIETY]
):
    variety_rows.append({
        "model": model_name,
        FRUIT: fruit,
        VARIETY: variety,
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        **metrics(part["actual_brix"].to_numpy(),
                  part["predicted_brix"].to_numpy())
    })
variety_metrics = pd.DataFrame(variety_rows)

# Brix-range metrics for all models.
bin_edges = [-np.inf, 8, 10, 12, 14, 16, 18, 22, 26, np.inf]
bin_labels = ["<=8", "8–10", "10–12", "12–14", "14–16",
              "16–18", "18–22", "22–26", ">26"]
predictions["actual_brix_bin"] = pd.cut(
    predictions["actual_brix"], bins=bin_edges, labels=bin_labels,
    right=True, include_lowest=True
)

brix_rows = []
for (model_name, brix_bin), part in predictions.groupby(
    ["model", "actual_brix_bin"], observed=True
):
    brix_rows.append({
        "model": model_name,
        "actual_brix_bin": str(brix_bin),
        "observations": len(part),
        "groups": part[GROUP].nunique(),
        **metrics(part["actual_brix"].to_numpy(),
                  part["predicted_brix"].to_numpy())
    })
brix_metrics = pd.DataFrame(brix_rows)

# Group-level metrics: average subsample actual and predicted values per group.
group_predictions = (
    predictions.groupby(["model", FRUIT, VARIETY, GROUP], as_index=False)
    .agg(
        n_subsamples=("actual_brix", "size"),
        actual_brix=("actual_brix", "mean"),
        predicted_brix=("predicted_brix", "mean"),
    )
)
group_predictions["residual"] = (
    group_predictions["actual_brix"] - group_predictions["predicted_brix"]
)
group_predictions["absolute_error"] = group_predictions["residual"].abs()

group_rows = []
for model_name, part in group_predictions.groupby("model"):
    group_rows.append({
        "model": model_name,
        "groups": len(part),
        "group_level_mae": part["absolute_error"].mean(),
        "group_level_rmse": np.sqrt(np.mean(part["residual"] ** 2)),
        "group_bias_actual_minus_predicted": part["residual"].mean(),
        "groups_within_1_brix_pct": (part["absolute_error"] <= 1).mean() * 100,
    })
group_metrics = pd.DataFrame(group_rows).sort_values("group_level_rmse")

# Save all outputs.
outputs = {
    "model_comparison_27_overall.csv": overall,
    "model_comparison_27_fruitwise.csv": fruit_metrics,
    "model_comparison_27_varietywise.csv": variety_metrics,
    "model_comparison_27_brix_range.csv": brix_metrics,
    "model_comparison_27_group_level.csv": group_metrics,
    "model_comparison_27_oof_predictions.csv": predictions,
    "model_comparison_27_group_predictions.csv": group_predictions,
    "model_comparison_27_calibration_parameters.csv": pd.DataFrame(calibration_rows),
}
for filename, table in outputs.items():
    table.to_csv(OUT_DIR / filename, index=False)

# Plot pooled OOF RMSE by model.
plot_overall = overall.sort_values("rmse")
plt.figure(figsize=(9, 5))
plt.bar(plot_overall["model"], plot_overall["rmse"])
plt.ylabel("Pooled OOF RMSE (°Brix)")
plt.title("Controlled model comparison — original Guava + Mango")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(FIG_DIR / "model_comparison_27_overall_rmse.png", dpi=200)
plt.close()

# Plot MAE by Brix range for each model.
plt.figure(figsize=(11, 6))
for model_name, part in brix_metrics.groupby("model"):
    part = part.set_index("actual_brix_bin").reindex(bin_labels).dropna(
        subset=["mae"]
    )
    plt.plot(part.index, part["mae"], marker="o", label=model_name)
plt.xlabel("Actual Brix range (°Brix)")
plt.ylabel("MAE (°Brix)")
plt.title("Model MAE across actual Brix ranges")
plt.xticks(rotation=25, ha="right")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "model_comparison_27_mae_by_brix_range.png", dpi=200)
plt.close()

# Plot actual vs predicted for each candidate model.
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
axes = axes.flatten()
for ax, model_name in zip(axes, model_names):
    part = predictions[predictions["model"] == model_name]
    ax.scatter(part["actual_brix"], part["predicted_brix"], alpha=0.55)
    low = min(part["actual_brix"].min(), part["predicted_brix"].min())
    high = max(part["actual_brix"].max(), part["predicted_brix"].max())
    ax.plot([low, high], [low, high], linestyle="--", linewidth=1)
    ax.set_title(model_name)
    ax.set_xlabel("Actual Brix")
    ax.set_ylabel("Predicted Brix")
axes[-1].axis("off")
fig.suptitle("Out-of-fold actual vs predicted Brix", y=1.01)
fig.tight_layout()
fig.savefig(FIG_DIR / "model_comparison_27_actual_vs_predicted.png",
            dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nOVERALL POOLED OOF METRICS")
print(overall.round(4).to_string(index=False))
print("\nFRUIT-WISE METRICS")
print(fruit_metrics.sort_values(["model", FRUIT]).round(4).to_string(index=False))
print("\nVARIETY-WISE METRICS")
print(variety_metrics.sort_values(["model", FRUIT, VARIETY]).round(4).to_string(index=False))
print("\nACTUAL BRIX-RANGE METRICS")
print(brix_metrics.sort_values(["model", "actual_brix_bin"]).round(4).to_string(index=False))
print("\nPHYSICAL-FRUIT GROUP-LEVEL METRICS")
print(group_metrics.round(4).to_string(index=False))
print("\nCALIBRATION PARAMETERS (inner GroupKFold only)")
if calibration_rows:
    print(pd.DataFrame(calibration_rows).round(4).to_string(index=False))

print("\nSaved CSV outputs:")
for filename in outputs:
    print(f" - data/processed/{filename}")
print("\nSaved figures:")
print(" - figures/model_comparison_27_overall_rmse.png")
print(" - figures/model_comparison_27_mae_by_brix_range.png")
print(" - figures/model_comparison_27_actual_vs_predicted.png")

print("\nInterpretation notes:")
print("- All candidate models use identical outer GroupKFold validation folds.")
print("- Calibration is trained only from inner OOF predictions within each outer training fold.")
print("- The reported metrics are pooled OOF estimates for model comparison.")
print("- The best result is not an independent final test result.")
print("- Do not select a model from R² alone; inspect MAE, RMSE, Brix ranges and fruit/variety metrics.")
