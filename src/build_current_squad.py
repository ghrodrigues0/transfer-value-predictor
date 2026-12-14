"""
Build the lookup table used by predict.py / app.py: one row per player
currently registered with a Premier League club, with features computed at
the current snapshot date.

Uses exactly the same feature code as the training set (src/features.py),
so a player is described the same way at lookup time as the players the
model learned from. The old version picked "most recent season with at least
3 matches" and fell back to other competitions for new arrivals; the
12-month window across club competitions makes both special cases
unnecessary, and an injured player is no longer reduced to his few minutes.

The target column is the player's current Transfermarkt value, kept for
comparison only; the model never trains on this snapshot.
"""
from pathlib import Path

import pandas as pd

from build_dataset import current_snapshot
from features import PREMIER_LEAGUE_ID, build_features, load_raw

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def main():
    players, appearances, club_games, valuations = load_raw()

    latest_season = players["last_season"].max()
    squad = players[
        (players["last_season"] == latest_season)
        & (players["current_club_domestic_competition_id"] == PREMIER_LEAGUE_ID)
    ]
    print(f"Current Premier League squad members (last_season={latest_season}): {len(squad)}")

    snapshot = current_snapshot(valuations)
    rows = pd.DataFrame({
        "player_id": squad["player_id"].to_numpy(),
        "snapshot_date": snapshot,
        "market_value_in_eur": squad["market_value_in_eur"].to_numpy(),
        "current_club_name": squad["current_club_name"].to_numpy(),
    })

    result = build_features(rows, players, appearances, club_games, valuations)
    result = result.dropna(subset=["age", "position", "market_value_in_eur"])
    result = result[result["market_value_in_eur"] > 0]
    print(f"Snapshot {snapshot.date()}, with complete bio/value: {len(result)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "current_squad.csv"
    result.to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
