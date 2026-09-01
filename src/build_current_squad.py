"""
Build the lookup table used by predict.py / app.py: one row per player
currently registered with a Premier League club.

Players already in the Premier League use their most recent PL-only season,
matching the stats the model was trained on. Players who just arrived from
another league have little or no PL history, so for them only we fall back
to their most recent season across any competition (previous domestic
league, cups, Europe, national team). Mixing that fallback into everyone's
stats caused problems early on: combined-competition totals sit outside the
range the model was trained on, and the linear model extrapolated badly
(one player's predicted value came out over a billion euros). Restricting
the fallback to players without PL history fixed it.

build_dataset.py's training set stays PL-only and covers past seasons too,
so it has more rows to fit the regression on. This file only builds the
lookup set.
"""
from pathlib import Path

import pandas as pd

from build_dataset import season_end_date

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

PREMIER_LEAGUE_ID = "GB1"
MIN_MATCHES_FOR_SEASON = 3  # skip a barely-started season, fall back to an earlier one


def load_raw():
    players = pd.read_csv(RAW_DIR / "players.csv")
    appearances = pd.read_csv(RAW_DIR / "appearances.csv")
    games = pd.read_csv(RAW_DIR / "games.csv", usecols=["game_id", "season"])
    return players, appearances, games


def season_stats(appearances: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per (player_id, season): goals/assists/minutes/matches summed
    over whatever appearances are passed in."""
    apps = appearances.merge(games, on="game_id", how="left").dropna(subset=["season"])
    return (
        apps.groupby(["player_id", "season"], as_index=False)
        .agg(
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            minutes_played=("minutes_played", "sum"),
            matches_played=("appearance_id", "count"),
        )
    )


def pick_recent_season(player_seasons: pd.DataFrame):
    """Most recent season with a meaningful sample, or None if nothing clears the minimum."""
    if player_seasons.empty:
        return None
    player_seasons = player_seasons.sort_values("season", ascending=False)
    qualifying = player_seasons[player_seasons["matches_played"] >= MIN_MATCHES_FOR_SEASON]
    return qualifying.iloc[0] if not qualifying.empty else None


def main():
    players, appearances, games = load_raw()

    latest_season = players["last_season"].max()
    players = players[players["last_season"] == latest_season]
    current_squad = players[players["current_club_domestic_competition_id"] == PREMIER_LEAGUE_ID].copy()
    print(f"Current Premier League squad members (last_season={latest_season}): {len(current_squad)}")

    pl_appearances = appearances[appearances["competition_id"] == PREMIER_LEAGUE_ID]
    pl_stats = season_stats(pl_appearances, games)
    any_comp_stats = season_stats(appearances, games)

    rows = []
    used_pl = used_fallback = skipped = 0
    for _, player in current_squad.iterrows():
        pid = player["player_id"]

        chosen = pick_recent_season(pl_stats[pl_stats["player_id"] == pid])
        source = "premier_league"
        if chosen is None:
            chosen = pick_recent_season(any_comp_stats[any_comp_stats["player_id"] == pid])
            source = "other_competitions"
        if chosen is None:
            skipped += 1
            continue

        used_pl += source == "premier_league"
        used_fallback += source == "other_competitions"

        rows.append({
            "player_id": pid,
            "name": player["name"],
            "season": chosen["season"],
            "stats_source": source,
            "goals": chosen["goals"],
            "assists": chosen["assists"],
            "minutes_played": chosen["minutes_played"],
            "matches_played": chosen["matches_played"],
            "date_of_birth": player["date_of_birth"],
            "position": player["position"],
            "market_value_in_eur": player["market_value_in_eur"],
        })

    print(f"{used_pl} used Premier League stats, {used_fallback} fell back to another "
          f"competition, {skipped} skipped (no usable stats)")

    result = pd.DataFrame(rows)
    result["date_of_birth"] = pd.to_datetime(result["date_of_birth"])
    result["cutoff_date"] = result["season"].apply(season_end_date)
    result["age_at_season_end"] = (result["cutoff_date"] - result["date_of_birth"]).dt.days / 365.25

    result = result.dropna(subset=["age_at_season_end", "position", "market_value_in_eur"])
    result = result[result["market_value_in_eur"] > 0]

    print(f"With complete stats/bio/value: {len(result)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "current_squad.csv"
    result.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(result[["name", "season", "stats_source", "goals", "assists", "minutes_played",
                  "position", "market_value_in_eur"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
