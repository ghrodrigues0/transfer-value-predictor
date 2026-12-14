"""Train the value model and check, window by window, that it beats the naive baseline."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, predict_values

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

TARGET = "market_value_in_eur"
BACKTEST_WINDOWS = 4  # two years, one window at a time
MIN_WINDOWS_WON = 3   # the model must beat naive on MAE in at least this many of them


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
    """Change model (vs previous value) and level model, as used by predict_values()."""
    with_prev = df[df["log_prev_value"].notna()]
    change_target = np.log1p(with_prev[TARGET]) - with_prev["log_prev_value"]
    return {
        "change_model": build_gbm().fit(with_prev[FEATURE_COLUMNS], change_target),
        "level_model": build_gbm().fit(df[FEATURE_COLUMNS], np.log1p(df[TARGET])),
        "features": FEATURE_COLUMNS,
    }


def errors(y_true, y_pred) -> dict:
    """Median % error and mean absolute error, both in EUR."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"median_pct": None, "mae_eur": None}
    return {
        "median_pct": float(np.median(np.abs(y_pred - y_true) / y_true * 100)),
        "mae_eur": float(np.mean(np.abs(y_pred - y_true))),
    }


def score_window(test_df: pd.DataFrame, predictions: dict) -> dict:
    """Every model scored on the same rows: the ones with a previous value, where naive exists.

    Rows without a previous value can only be predicted by the models, so they get their own line.
    """
    y = test_df[TARGET].to_numpy()
    has_prev = test_df["log_prev_value"].notna().to_numpy()
    preds = {"naive": np.expm1(test_df["log_prev_value"].to_numpy()), **predictions}

    result = {
        "rows": int(len(test_df)),
        "rows_with_prev": int(has_prev.sum()),
        "with_prev": {name: errors(y[has_prev], p[has_prev]) for name, p in preds.items()},
        "without_prev": {name: errors(y[~has_prev], p[~has_prev])
                         for name, p in predictions.items()},
    }
    gbm, naive = result["with_prev"]["gbm"], result["with_prev"]["naive"]
    result["gbm_beats_naive_mae"] = bool(has_prev.any() and gbm["mae_eur"] < naive["mae_eur"])
    return result


def quality_gate(windows: list) -> dict:
    won = sum(w["gbm_beats_naive_mae"] for w in windows)
    return {"windows_won": won, "windows": len(windows), "required": MIN_WINDOWS_WON,
            "passed": won >= MIN_WINDOWS_WON}


def backtest(df: pd.DataFrame, n_windows: int = BACKTEST_WINDOWS) -> list:
    """Train on every snapshot before the test window, test on that window only."""
    snapshots = sorted(df["snapshot_date"].unique())
    results = []
    for snapshot in snapshots[-n_windows:]:
        train_df, test_df = df[df["snapshot_date"] < snapshot], df[df["snapshot_date"] == snapshot]
        ridge = build_ridge().fit(train_df[FEATURE_COLUMNS], np.log1p(train_df[TARGET]))
        predictions = {
            "ridge": np.expm1(ridge.predict(test_df[FEATURE_COLUMNS])),
            "gbm": predict_values(fit_bundle(train_df), test_df).to_numpy(),
        }
        window = score_window(test_df, predictions)
        window["snapshot"] = f"{pd.Timestamp(snapshot):%Y-%m-%d}"
        window["window"] = test_df["window"].iloc[0]
        results.append(window)
    return results


def print_window(w: dict) -> None:
    cells = "   ".join(
        f"{name} {e['median_pct']:5.1f}% / {e['mae_eur'] / 1e6:5.2f}M"
        for name, e in w["with_prev"].items()
    )
    no_prev = w["without_prev"]["gbm"]["median_pct"]
    no_prev_text = f"{no_prev:5.1f}%" if no_prev is not None else "    -"
    verdict = "gbm wins" if w["gbm_beats_naive_mae"] else "NAIVE WINS"
    print(f"{w['snapshot']} {w['window']:<6} {w['rows_with_prev']:>4} rows   {cells}   "
          f"| no prev value: {w['rows'] - w['rows_with_prev']:>3} rows, gbm {no_prev_text}   {verdict}")


def main():
    df = load_dataset()
    print(f"{len(df)} rows, snapshots {df['snapshot_date'].min():%Y-%m-%d} .. "
          f"{df['snapshot_date'].max():%Y-%m-%d}")
    print(f"Backtest: last {BACKTEST_WINDOWS} windows, each trained only on the snapshots before it.")
    print("Median % error / MAE, all models on the same rows (players with a previous value):\n")

    windows = backtest(df)
    for w in windows:
        print_window(w)

    gate = quality_gate(windows)
    print(f"\nQuality gate: gbm beats naive on MAE in {gate['windows_won']}/{gate['windows']} windows "
          f"(needs {gate['required']}): {'PASSED' if gate['passed'] else 'FAILED'}")

    final = fit_bundle(df)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "value_model.joblib"
    joblib.dump(final, model_path)
    print(f"Final model (all {len(df)} rows) saved to {model_path}")

    metrics = {
        "trained_on_rows": int(len(df)),
        "last_snapshot": f"{df['snapshot_date'].max():%Y-%m-%d}",
        "quality_gate": gate,
        "backtest": windows,
    }
    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
