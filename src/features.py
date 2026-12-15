"""Feature engineering shared by training and lookup, computed as of a snapshot date."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

PREMIER_LEAGUE_ID = "GB1"

WINDOW_DAYS = 365
VALUE_LAG_DAYS = 180  # keeps the previous value away from the target
MIN_MINUTES_FOR_RATE = 270  # per-90 rates below this are NaN
MAX_DAYS_SINCE_MATCH = 730

NUMERIC_FEATURES = [
    "age",
    "minutes_12m",
    "matches_12m",
    "goals_p90_12m",
    "assists_p90_12m",
    "availability_12m",
    "minutes_prev_12m",
    "goals_p90_prev_12m",
    "assists_p90_prev_12m",
    "days_since_last_match",
    "log_prev_value",
    "log_max_value",
    "log_value_change_1y",
]
CATEGORICAL_FEATURES = ["position", "sub_position"]

# The latest valuations, with no lag. For forecasting the NEXT window's value only: at a snapshot
# the latest valuation is that snapshot's own target, so these must never be used to predict it.
RECENT_VALUE_FEATURES = [
    "log_value_now",
    "log_change_now_6m",
    "log_change_now_12m",
    "days_since_valuation",
]

# Reporting column only: as a feature it made the model slightly worse.
WINDOWS = {1: "winter", 7: "summer"}
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_raw():
    """Raw tables, club competitions only."""
    competitions = pd.read_csv(RAW_DIR / "competitions.csv", usecols=["competition_id", "type"])
    national = set(competitions.loc[competitions["type"] == "national_team_competition", "competition_id"])

    appearances = pd.read_csv(
        RAW_DIR / "appearances.csv",
        usecols=["player_id", "player_club_id", "date", "competition_id",
                 "goals", "assists", "minutes_played"],
        parse_dates=["date"],
    )
    appearances = appearances[~appearances["competition_id"].isin(national)]

    games = pd.read_csv(
        RAW_DIR / "games.csv",
        usecols=["game_id", "competition_id", "date", "home_club_id", "away_club_id"],
        parse_dates=["date"],
    )
    games = games[~games["competition_id"].isin(national)]
    club_games = pd.concat([
        games[["date", "home_club_id"]].rename(columns={"home_club_id": "club_id"}),
        games[["date", "away_club_id"]].rename(columns={"away_club_id": "club_id"}),
    ], ignore_index=True)

    valuations = pd.read_csv(RAW_DIR / "player_valuations.csv", parse_dates=["date"])
    players = pd.read_csv(RAW_DIR / "players.csv", parse_dates=["date_of_birth"])
    return players, appearances, club_games, valuations


def _window_stats(appearances, club_games, start, end, prefix):
    apps = appearances[(appearances["date"] > start) & (appearances["date"] <= end)]
    stats = apps.groupby("player_id").agg(
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        minutes=("minutes_played", "sum"),
        matches=("minutes_played", "size"),
    )

    # Uses the last club in the window; a mid-window transfer can push it over 1.
    last_club = apps.sort_values("date").groupby("player_id")["player_club_id"].last()
    games_in_window = club_games[(club_games["date"] > start) & (club_games["date"] <= end)]
    club_match_count = games_in_window.groupby("club_id").size()
    club_minutes = last_club.map(club_match_count).fillna(0) * 90

    enough = stats["minutes"] >= MIN_MINUTES_FOR_RATE
    out = pd.DataFrame(index=stats.index)
    out[f"minutes_{prefix}"] = stats["minutes"]
    out[f"matches_{prefix}"] = stats["matches"]
    out[f"goals_{prefix}"] = stats["goals"]
    out[f"assists_{prefix}"] = stats["assists"]
    out[f"goals_p90_{prefix}"] = (stats["goals"] / stats["minutes"] * 90).where(enough)
    out[f"assists_p90_{prefix}"] = (stats["assists"] / stats["minutes"] * 90).where(enough)
    out[f"availability_{prefix}"] = (stats["minutes"] / club_minutes.replace(0, np.nan)).clip(upper=1)
    return out


def _value_features(valuations, player_ids, snapshot):
    lag_cutoff = snapshot - pd.Timedelta(days=VALUE_LAG_DAYS)
    year_cutoff = lag_cutoff - pd.Timedelta(days=365)

    val = valuations[valuations["player_id"].isin(player_ids)].sort_values("date")
    before_lag = val[val["date"] <= lag_cutoff]
    before_year = val[val["date"] <= year_cutoff]

    prev_value = before_lag.groupby("player_id")["market_value_in_eur"].last()
    max_value = before_lag.groupby("player_id")["market_value_in_eur"].max()
    value_1y_earlier = before_year.groupby("player_id")["market_value_in_eur"].last()

    out = pd.DataFrame(index=pd.Index(player_ids, name="player_id"))
    out["prev_value"] = prev_value
    out["log_prev_value"] = np.log1p(prev_value)
    out["log_max_value"] = np.log1p(max_value)
    out["log_value_change_1y"] = np.log1p(prev_value) - np.log1p(value_1y_earlier)
    return out


def _recent_value_features(valuations, player_ids, snapshot):
    val = valuations[valuations["player_id"].isin(player_ids) & (valuations["date"] <= snapshot)]
    val = val.sort_values("date")
    latest = val.groupby("player_id").tail(1).set_index("player_id")
    value_6m_ago = val[val["date"] <= snapshot - pd.Timedelta(days=182)].groupby("player_id")["market_value_in_eur"].last()
    value_12m_ago = val[val["date"] <= snapshot - pd.Timedelta(days=365)].groupby("player_id")["market_value_in_eur"].last()

    out = pd.DataFrame(index=pd.Index(player_ids, name="player_id"))
    out["value_now"] = latest["market_value_in_eur"]
    out["log_value_now"] = np.log1p(out["value_now"])
    out["log_change_now_6m"] = out["log_value_now"] - np.log1p(value_6m_ago)
    out["log_change_now_12m"] = out["log_value_now"] - np.log1p(value_12m_ago)
    out["days_since_valuation"] = (snapshot - latest["date"]).dt.days
    return out


def build_features(snapshot_rows, players, appearances, club_games, valuations):
    """snapshot_rows needs player_id and snapshot_date; other columns are kept."""
    parts = []
    for snapshot, rows in snapshot_rows.groupby("snapshot_date"):
        snapshot = pd.Timestamp(snapshot)
        ids = rows["player_id"].unique()
        apps = appearances[appearances["player_id"].isin(ids)]

        last12 = _window_stats(apps, club_games, snapshot - pd.Timedelta(days=WINDOW_DAYS), snapshot, "12m")
        prev12 = _window_stats(
            apps, club_games,
            snapshot - pd.Timedelta(days=2 * WINDOW_DAYS), snapshot - pd.Timedelta(days=WINDOW_DAYS),
            "prev_12m",
        )
        last_match = apps[apps["date"] <= snapshot].groupby("player_id")["date"].max()
        days_since = ((snapshot - last_match).dt.days).clip(upper=MAX_DAYS_SINCE_MATCH).rename("days_since_last_match")
        values = _value_features(valuations, ids, snapshot)
        recent = _recent_value_features(valuations, ids, snapshot)

        feats = (
            rows.set_index("player_id")
            .join(last12).join(prev12).join(days_since).join(values).join(recent)
            .reset_index()
        )
        parts.append(feats)

    df = pd.concat(parts, ignore_index=True)

    # No matches means 0 minutes; rates stay NaN (unknown, not bad).
    for col in ["minutes_12m", "matches_12m", "goals_12m", "assists_12m",
                "minutes_prev_12m", "matches_prev_12m"]:
        df[col] = df[col].fillna(0)
    df["availability_12m"] = df["availability_12m"].fillna(0)
    df["days_since_last_match"] = df["days_since_last_match"].fillna(MAX_DAYS_SINCE_MATCH)

    bio = players[["player_id", "name", "date_of_birth", "position", "sub_position"]]
    df = df.merge(bio, on="player_id", how="left")
    df["age"] = (df["snapshot_date"] - df["date_of_birth"]).dt.days / 365.25
    df["window"] = df["snapshot_date"].dt.month.map(WINDOWS)
    return df


def predict_values(bundle: dict, df: pd.DataFrame) -> pd.Series:
    """Value in EUR: previous value plus predicted change, or the level model if there is none."""
    X = df[bundle["features"]]
    change = bundle["change_model"].predict(X)
    level = bundle["level_model"].predict(X)
    prev = df["log_prev_value"].to_numpy()
    log_value = np.where(np.isnan(prev), level, prev + change)
    return pd.Series(np.expm1(log_value), index=df.index)


def predict_next_values(bundle: dict, df: pd.DataFrame) -> pd.Series:
    """Forecast value in EUR at the next window: today's value plus the predicted change."""
    change = bundle["change_model"].predict(df[bundle["features"]])
    return pd.Series(np.expm1(df["log_value_now"].to_numpy() + change), index=df.index)
