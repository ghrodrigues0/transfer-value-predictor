"""
Train a linear regression model to predict a Premier League player's market
value from that season's on-pitch stats.

Real market value also depends on things not in this feature set: club
prestige, remaining contract length, nationality/marketability, transfer
hype, injury history. So the R^2 here won't be great. Natural next steps:
more features, and a non-linear model (RandomForestRegressor,
GradientBoostingRegressor) to see how much error is missing features versus
the wrong model family.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

NUMERIC_FEATURES = ["goals", "assists", "minutes_played", "matches_played", "age_at_season_end"]
CATEGORICAL_FEATURES = ["position"]
TARGET = "market_value_in_eur"


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "pl_player_seasons.csv")
    df = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])
    return df[df[TARGET] > 0]


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("model", LinearRegression()),
    ])


def main():
    df = load_dataset()

    # Split by player_id, not by row, so the same player never appears in
    # both train and test.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(df, groups=df["player_id"]))
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]

    # Market values are heavily right-skewed, so fit on log1p(value) and
    # undo it (expm1) when reporting/predicting.
    y_train = np.log1p(train_df[TARGET])
    y_test = np.log1p(test_df[TARGET])

    pipeline = build_pipeline()
    pipeline.fit(train_df, y_train)

    pred_test_log = pipeline.predict(test_df)
    pred_test_eur = np.expm1(pred_test_log)
    actual_test_eur = test_df[TARGET].to_numpy()

    rmse_eur = np.sqrt(mean_squared_error(actual_test_eur, pred_test_eur))

    print(f"Train rows: {len(train_df)}   Test rows: {len(test_df)}")
    print(f"R^2 (log scale):   {r2_score(y_test, pred_test_log):.3f}")
    print(f"MAE  (EUR):        {mean_absolute_error(actual_test_eur, pred_test_eur):,.0f}")
    print(f"RMSE (EUR):        {rmse_eur:,.0f}")
    print(f"Median value in test set: {np.median(actual_test_eur):,.0f} EUR")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "linear_regression.joblib"
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
