"""Train the value models and check, window by window, that they beat the naive baselines.

Two models:
- value model: Transfermarkt's value at a snapshot, from stats and value history at least
  180 days old (what the app shows today);
- forecast model: the value at the NEXT window, six months later, from everything known at the
  snapshot, including the latest value. Its naive baseline is "the value stays the same".
"""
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

from features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RECENT_VALUE_FEATURES,
    predict_next_values,
    predict_values,
)

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

TARGET = "market_value_in_eur"
BACKTEST_WINDOWS = 4  # two years, one window at a time
MIN_WINDOWS_WON = 3   # the model must beat naive on MAE in at least this many of them

FORECAST_TARGET = "next_value_in_eur"
FORECAST_NUMERIC = NUMERIC_FEATURES + RECENT_VALUE_FEATURES
FORECAST_COLUMNS = FORECAST_NUMERIC + CATEGORICAL_FEATURES
MOVE_THRESHOLD = 0.10  # a forecast "calls" a move when it is at least 10% away from today's value


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "pl_player_snapshots.csv", parse_dates=["snapshot_date"])
    df = df.dropna(subset=["age", "position", TARGET])
    return df[df[TARGET] > 0]


def build_gbm(numeric: list = NUMERIC_FEATURES) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   encoded_missing_value=np.nan), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    n_num = len(numeric)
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


def build_ridge(numeric: list = NUMERIC_FEATURES) -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), numeric),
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


def load_forecast_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with both today's value and the value at the next window."""
    df = df.dropna(subset=[FORECAST_TARGET, "value_now"])
    return df[(df[FORECAST_TARGET] > 0) & (df["value_now"] > 0)]


def forecast_change(df: pd.DataFrame) -> pd.Series:
    return np.log1p(df[FORECAST_TARGET]) - df["log_value_now"]


def fit_forecast(df: pd.DataFrame) -> dict:
    """How far the value moves by the next window, as used by predict_next_values()."""
    return {
        "change_model": build_gbm(FORECAST_NUMERIC).fit(df[FORECAST_COLUMNS], forecast_change(df)),
        "features": FORECAST_COLUMNS,
    }


def direction_scores(now, actual, predicted) -> dict:
    """When the forecast calls a move of MOVE_THRESHOLD or more, how often the value really moved
    that way, next to how often any player's value did (the hit rate of always guessing that way)."""
    now, actual, predicted = (np.asarray(a, dtype=float) for a in (now, actual, predicted))
    move = np.log(predicted / now)
    threshold = np.log1p(MOVE_THRESHOLD)
    out = {}
    for name, called, happened in (
        ("up", move >= threshold, actual > now),
        ("down", move <= -threshold, actual < now),
    ):
        out[f"{name}_calls"] = int(called.sum())
        out[f"{name}_hit_rate"] = float(happened[called].mean()) if called.any() else None
        out[f"{name}_base_rate"] = float(happened.mean()) if len(happened) else None
    return out


def score_forecast_window(test_df: pd.DataFrame, predictions: dict) -> dict:
    """Every model on the same rows; naive is today's value, unchanged."""
    y = test_df[FORECAST_TARGET].to_numpy()
    now = test_df["value_now"].to_numpy()
    preds = {"naive": now, **predictions}
    result = {
        "rows": int(len(test_df)),
        "errors": {name: errors(y, p) for name, p in preds.items()},
        "direction": direction_scores(now, y, predictions["gbm"]),
    }
    gbm, naive = result["errors"]["gbm"], result["errors"]["naive"]
    result["gbm_beats_naive_mae"] = bool(len(y) and gbm["mae_eur"] < naive["mae_eur"])
    return result


def forecast_backtest(df: pd.DataFrame, n_windows: int = BACKTEST_WINDOWS) -> list:
    """Forecast from each test snapshot to the next window, trained only on earlier snapshots
    (whose next window is at or before the test snapshot, so their targets were already known)."""
    snapshots = sorted(df["snapshot_date"].unique())
    results = []
    for snapshot in snapshots[-n_windows:]:
        train_df, test_df = df[df["snapshot_date"] < snapshot], df[df["snapshot_date"] == snapshot]
        ridge = build_ridge(FORECAST_NUMERIC).fit(train_df[FORECAST_COLUMNS], forecast_change(train_df))
        predictions = {
            "ridge": np.expm1(test_df["log_value_now"].to_numpy() + ridge.predict(test_df[FORECAST_COLUMNS])),
            "gbm": predict_next_values(fit_forecast(train_df), test_df).to_numpy(),
        }
        window = score_forecast_window(test_df, predictions)
        window["snapshot"] = f"{pd.Timestamp(snapshot):%Y-%m-%d}"
        window["window"] = test_df["window"].iloc[0]
        results.append(window)
    return results


def print_forecast_window(w: dict) -> None:
    cells = "   ".join(
        f"{name} {e['median_pct']:5.1f}% / {e['mae_eur'] / 1e6:5.2f}M" for name, e in w["errors"].items()
    )
    d = w["direction"]

    def calls(name):
        if not d[f"{name}_calls"]:
            return f"{name}: no calls"
        return (f"{name} {d[f'{name}_calls']}x, right {d[f'{name}_hit_rate']:.0%} "
                f"(any player {d[f'{name}_base_rate']:.0%})")

    verdict = "gbm wins" if w["gbm_beats_naive_mae"] else "NAIVE WINS"
    print(f"{w['snapshot']} {w['window']:<6} {w['rows']:>4} rows   {cells}   "
          f"| {calls('up')}; {calls('down')}   {verdict}")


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

    forecast_df = load_forecast_dataset(df)
    print(f"\nForecast: value at the next window, {len(forecast_df)} rows with one. Backtest, same rows "
          "for every model, naive = today's value unchanged.")
    print(f"Median % error / MAE, then how often a forecast move of {MOVE_THRESHOLD:.0%}+ went the right way:\n")
    forecast_windows = forecast_backtest(forecast_df)
    for w in forecast_windows:
        print_forecast_window(w)
    forecast_gate = quality_gate(forecast_windows)
    print(f"\nForecast quality gate: gbm beats naive on MAE in {forecast_gate['windows_won']}/"
          f"{forecast_gate['windows']} windows (needs {forecast_gate['required']}): "
          f"{'PASSED' if forecast_gate['passed'] else 'FAILED'}")

    forecast_path = MODELS_DIR / "forecast_model.joblib"
    joblib.dump(fit_forecast(forecast_df), forecast_path)
    print(f"Final forecast model (all {len(forecast_df)} rows) saved to {forecast_path}")

    metrics = {
        "trained_on_rows": int(len(df)),
        "last_snapshot": f"{df['snapshot_date'].max():%Y-%m-%d}",
        "quality_gate": gate,
        "backtest": windows,
        "forecast": {
            "trained_on_rows": int(len(forecast_df)),
            "move_threshold": MOVE_THRESHOLD,
            "quality_gate": forecast_gate,
            "backtest": forecast_windows,
        },
    }
    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
