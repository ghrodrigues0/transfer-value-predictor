"""
Build the training set: one row per (player, Premier League season), with
goals/assists/minutes/age/position as features and the player's market
value at that season's end as the target.

Target is the value at season end rather than the current value. Using
current value for every past season would leak future information into old
rows (e.g. pairing a player's 2019 stats with his 2026 value).
"""
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

PREMIER_LEAGUE_ID = "GB1"


def season_end_date(season) -> pd.Timestamp:
    """Seasons are labelled by their starting year: "2023" is 2023/24, ending around May 2024."""
    return pd.Timestamp(year=int(season) + 1, month=6, day=1)


def load_raw():
    players = pd.read_csv(RAW_DIR / "players.csv")
    appearances = pd.read_csv(RAW_DIR / "appearances.csv")
    valuations = pd.read_csv(RAW_DIR / "player_valuations.csv", parse_dates=["date"])
    games = pd.read_csv(RAW_DIR / "games.csv", usecols=["game_id", "season"])
    return players, appearances, valuations, games


def build_season_stats(appearances: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    pl_appearances = appearances[appearances["competition_id"] == PREMIER_LEAGUE_ID].copy()
    pl_appearances = pl_appearances.merge(games, on="game_id", how="left")
    pl_appearances = pl_appearances.dropna(subset=["season"])

    return (
        pl_appearances
        .groupby(["player_id", "season"], as_index=False)
        .agg(
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            minutes_played=("minutes_played", "sum"),
            matches_played=("appearance_id", "count"),
            yellow_cards=("yellow_cards", "sum"),
            red_cards=("red_cards", "sum"),
        )
    )


def attach_target_value(season_stats: pd.DataFrame, valuations: pd.DataFrame) -> pd.DataFrame:
    df = season_stats.copy()
    df["cutoff_date"] = df["season"].apply(season_end_date)
    df = df.sort_values("cutoff_date")

    val = valuations[["player_id", "date", "market_value_in_eur"]].sort_values("date")

    merged = pd.merge_asof(
        df, val,
        left_on="cutoff_date", right_on="date",
        by="player_id", direction="backward",
    )
    merged = merged.dropna(subset=["market_value_in_eur"])
    return merged.rename(columns={"date": "valuation_date"})


def attach_player_features(df: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    players = players.copy()
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"])

    df = df.merge(
        players[["player_id", "name", "date_of_birth", "position", "sub_position"]],
        on="player_id", how="left",
    )
    df["age_at_season_end"] = (df["cutoff_date"] - df["date_of_birth"]).dt.days / 365.25
    return df


def main():
    players, appearances, valuations, games = load_raw()

    season_stats = build_season_stats(appearances, games)
    print(f"Premier League player-seasons: {len(season_stats)}")

    with_target = attach_target_value(season_stats, valuations)
    print(f"With a known value at season end: {len(with_target)}")

    final = attach_player_features(with_target, players)
    final = final.dropna(subset=["age_at_season_end", "position", "market_value_in_eur"])
    final = final[final["market_value_in_eur"] > 0]
    print(f"With complete features: {len(final)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "pl_player_seasons.csv"
    final.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(final[["name", "season", "goals", "assists", "minutes_played",
                  "age_at_season_end", "position", "market_value_in_eur"]].head(10))


if __name__ == "__main__":
    main()
