"""
Train the market-value model and compare it against two baselines.

Model: two HistGradientBoostingRegressors, combined by
features.predict_values():
- change model: predicts log(value) - log(previous value), i.e. how much
  the value moves from the last known one. Used whenever a previous value
  exists (almost always).
- level model: predicts log1p(value) directly, for the few players with no
  valuation history.

Why predict the change and not the value itself: a tree model predicts by
averaging training rows in a leaf, so it can never go above the values it
has seen in groups of min_samples_leaf players. With a level target that
pulled Haaland (200M) down to ~127M. Predicting the change relative to his
own previous value doesn't have that ceiling.

Gradient boosting handles NaN natively, so "unknown" (e.g. per-90 rates of
a player who barely played) stays unknown instead of being turned into a
fake zero.

Baselines, so the numbers mean something:
- naive: predict the previous market value as-is (log_prev_value). Market
  values are very persistent, so any model must beat this to be useful.
- ridge: linear model on the same features (median imputation + missing
  indicators), to see how much is the features vs. the model family.

Validation is by time, not a random split: train on older snapshots, test
on the most recent TEST_SNAPSHOTS (two years: two winter, two summer), and
report the error for each window separately. A random split lets the model see a player's
2024 row while being tested on his 2023 row, which flatters the score.
The saved model is then refit on every training snapshot.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, predict_values

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

TARGET = "market_value_in_eur"
TEST_SNAPSHOTS = 4  # two years of winter + summer snapshots
LOW_MINUTES = 900  # "barely played in the last 12 months" group, the Isak case


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "pl_player_snapshots.csv", parse_dates=["snapshot_date"])
    df = df.dropna(subset=["age", "position", TARGET])
    return df[df[TARGET] > 0]


def build_gbm() -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   encoded_missing_value=np.nan), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    n_num = len(NUMERIC_FEATURES)
    categorical_mask = [False] * n_num + [True] * len(CATEGORICAL_FEATURES)
    model = HistGradientBoostingRegressor(
        categorical_features=categorical_mask,
        learning_rate=0.05,
        max_iter=600,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=42,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def build_ridge() -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", Ridge(alpha=1.0))])


def fit_bundle(df: pd.DataFrame) -> dict:
    """Fit the change model (rows with a previous value) and the level model
    (all rows). Returns the dict that features.predict_values() expects."""
    with_prev = df[df["log_prev_value"].notna()]
    change_target = np.log1p(with_prev[TARGET]) - with_prev["log_prev_value"]
    return {
        "change_model": build_gbm().fit(with_prev[FEATURE_COLUMNS], change_target),
        "level_model": build_gbm().fit(df[FEATURE_COLUMNS], np.log1p(df[TARGET])),
        "features": FEATURE_COLUMNS,
    }


def report(name: str, y_true_log, y_pred_log, low_mask, windows) -> None:
    y_true_log, y_pred_log = np.asarray(y_true_log), np.asarray(y_pred_log)
    low_mask, windows = np.asarray(low_mask), np.asarray(windows)
    true_eur, pred_eur = np.expm1(y_true_log), np.expm1(y_pred_log)
    ape = np.abs(pred_eur - true_eur) / true_eur * 100
    per_window = "   ".join(
        f"{w}: {np.median(ape[windows == w]):5.1f}%" for w in ("summer", "winter")
    )
    print(f"{name:<7} R^2(log) {r2_score(y_true_log, y_pred_log):6.3f}   "
          f"MAE {mean_absolute_error(true_eur, pred_eur):>12,.0f} EUR   "
          f"median error {np.median(ape):5.1f}%   "
          f"<{LOW_MINUTES} min: {np.median(ape[low_mask]):5.1f}%   {per_window}")


def main():
    df = load_dataset()

    snapshots = sorted(df["snapshot_date"].unique())
    test_start = snapshots[-TEST_SNAPSHOTS]
    train_df, test_df = df[df["snapshot_date"] < test_start], df[df["snapshot_date"] >= test_start]
    y_train, y_test = np.log1p(train_df[TARGET]), np.log1p(test_df[TARGET])
    low = (test_df["minutes_12m"] < LOW_MINUTES).to_numpy()
    windows = test_df["window"].to_numpy()

    print(f"Train: snapshots {snapshots[0]:%Y-%m-%d} .. {train_df['snapshot_date'].max():%Y-%m-%d}, "
          f"{len(train_df)} rows")
    print(f"Test:  snapshots {test_start:%Y-%m-%d} .. {snapshots[-1]:%Y-%m-%d}, {len(test_df)} rows "
          f"({low.sum()} with <{LOW_MINUTES} min in the last 12 months)")
    print(f"Median value in test set: {np.median(test_df[TARGET]):,.0f} EUR\n")
    print("Median % error overall, for players with few minutes, and per window:")

    has_prev = test_df["log_prev_value"].notna().to_numpy()
    report("naive*", y_test[has_prev], test_df["log_prev_value"][has_prev], low[has_prev], windows[has_prev])

    ridge = build_ridge().fit(train_df[FEATURE_COLUMNS], y_train)
    report("ridge", y_test, ridge.predict(test_df[FEATURE_COLUMNS]), low, windows)

    bundle = fit_bundle(train_df)
    report("gbm", y_test, np.log1p(predict_values(bundle, test_df)), low, windows)
    print(f"\n* naive is only scored on the {has_prev.sum()} test rows that have a previous value.")

    final = fit_bundle(df)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "value_model.joblib"
    joblib.dump(final, model_path)
    print(f"Final model (all {len(df)} rows) saved to {model_path}")


if __name__ == "__main__":
    main()
