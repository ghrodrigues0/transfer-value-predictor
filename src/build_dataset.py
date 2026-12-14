"""
Build the training set: one row per (Premier League player, snapshot date).

Snapshots are taken twice a year, at the opening of each transfer window:
1 January (winter) and 1 July (summer). The target is the player's
Transfermarkt value at that date (his latest valuation in the
TARGET_WINDOW_DAYS before it, which in practice is the December or the
late May / June update). Without the winter snapshots the model never sees
a mid-season valuation and does clearly worse on them (see the WINDOWS
note in src/features.py). Features come from src/features.py and only use
information available on the snapshot date; the previous market value is
taken at least VALUE_LAG_DAYS earlier, so it never contains the target.

A player is in a snapshot if, at that valuation, his club was in the
Premier League.
"""
from pathlib import Path

import pandas as pd

from features import PREMIER_LEAGUE_ID, WINDOWS, build_features, load_raw

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

FIRST_SNAPSHOT = pd.Timestamp("2013-07-01")  # appearances start mid-2012: one year of history first
TARGET_WINDOW_DAYS = 90


def snapshot_dates(start: pd.Timestamp, end: pd.Timestamp) -> list:
    """Every 1 January and 1 July in [start, end]."""
    months = pd.date_range(start, end, freq="MS")
    return [d for d in months if d.month in WINDOWS]


def current_snapshot(valuations: pd.DataFrame) -> pd.Timestamp:
    """The snapshot that represents "now": the first 1 January or 1 July on
    or after the newest valuation in the data. With data downloaded in
    December this is the next 1 January, so lookups are for the winter
    window; with data from June, for the summer window. It is reserved for
    build_current_squad.py and never used for training, so lookups are
    out-of-sample."""
    newest = valuations["date"].max().normalize()
    return snapshot_dates(newest, newest + pd.DateOffset(months=7))[0]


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
    snapshots = snapshot_dates(FIRST_SNAPSHOT, current - pd.Timedelta(days=1))
    print(f"Training snapshots: {snapshots[0].date()} .. {snapshots[-1].date()} "
          f"({current.date()} is reserved for the current squad)")

    targets = pd.concat([snapshot_targets(valuations, s) for s in snapshots], ignore_index=True)
    print(f"Premier League player-snapshots with a target value: {len(targets)}")

    final = build_features(targets, players, appearances, club_games, valuations)
    final = final.dropna(subset=["age", "position", "market_value_in_eur"])
    final = final[final["market_value_in_eur"] > 0]
    print(f"With complete bio/target: {len(final)}")
    print(final.groupby([final["snapshot_date"].dt.year, "window"]).size().unstack().to_string())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "pl_player_snapshots.csv"
    final.to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
