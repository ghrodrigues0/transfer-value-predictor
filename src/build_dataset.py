"""
Build the training set: one row per (Premier League player, snapshot date).

Each snapshot is 1 July, the start of the summer transfer window. The target
is the player's Transfermarkt value at that date (his latest valuation in
the TARGET_WINDOW_DAYS before it, which in practice is the end-of-season
update in late May / June). Features come from src/features.py and only use
information available on the snapshot date; the previous market value is
taken at least VALUE_LAG_DAYS earlier, so it never contains the target.

A player is in a snapshot if, at that valuation, his club was in the
Premier League.
"""
from pathlib import Path

import pandas as pd

from features import PREMIER_LEAGUE_ID, build_features, load_raw

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

FIRST_SNAPSHOT_YEAR = 2013   # appearances start in 2012, so the "previous 12 months" window needs one year
TARGET_WINDOW_DAYS = 90


def snapshot_date(year: int) -> pd.Timestamp:
    """1 July: start of the summer transfer window."""
    return pd.Timestamp(year=year, month=7, day=1)


def current_snapshot(valuations: pd.DataFrame) -> pd.Timestamp:
    """The snapshot that represents "now": the first 1 July on or after the
    newest valuation in the data. It is reserved for build_current_squad.py
    and never used for training, so lookups are out-of-sample."""
    newest = valuations["date"].max()
    snap = snapshot_date(newest.year)
    return snap if snap >= newest else snapshot_date(newest.year + 1)


def snapshot_targets(valuations: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Latest valuation in (snapshot - TARGET_WINDOW_DAYS, snapshot] for each
    player whose club at that valuation was in the Premier League."""
    window = valuations[
        (valuations["date"] > snapshot - pd.Timedelta(days=TARGET_WINDOW_DAYS))
        & (valuations["date"] <= snapshot)
    ]
    latest = window.sort_values("date").groupby("player_id").tail(1)
    latest = latest[latest["player_club_domestic_competition_id"] == PREMIER_LEAGUE_ID]
    return pd.DataFrame({
        "player_id": latest["player_id"].to_numpy(),
        "snapshot_date": snapshot,
        "valuation_date": latest["date"].to_numpy(),
        "market_value_in_eur": latest["market_value_in_eur"].to_numpy(),
    })


def main():
    players, appearances, club_games, valuations = load_raw()

    current = current_snapshot(valuations)
    snapshots = [snapshot_date(y) for y in range(FIRST_SNAPSHOT_YEAR, current.year)]
    print(f"Training snapshots: {snapshots[0].date()} .. {snapshots[-1].date()} "
          f"({current.date()} is reserved for the current squad)")

    targets = pd.concat([snapshot_targets(valuations, s) for s in snapshots], ignore_index=True)
    print(f"Premier League player-snapshots with a target value: {len(targets)}")

    final = build_features(targets, players, appearances, club_games, valuations)
    final = final.dropna(subset=["age", "position", "market_value_in_eur"])
    final = final[final["market_value_in_eur"] > 0]
    print(f"With complete bio/target: {len(final)}")
    print(final.groupby(final["snapshot_date"].dt.year).size().to_string())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "pl_player_snapshots.csv"
    final.to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
