"""Training set: one row per Premier League player per snapshot (1 January and 1 July).

Each row has two targets: the value at the snapshot itself (market_value_in_eur) and the value at
the next window, six months later, in any league (next_value_in_eur), for forecasting.
"""
from pathlib import Path

import pandas as pd

from features import PREMIER_LEAGUE_ID, WINDOWS, build_features, load_raw

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

FIRST_SNAPSHOT = pd.Timestamp("2013-07-01")  # data starts mid-2012
TARGET_WINDOW_DAYS = 90


def snapshot_dates(start: pd.Timestamp, end: pd.Timestamp) -> list:
    """Every 1 January and 1 July in [start, end]."""
    months = pd.date_range(start, end, freq="MS")
    return [d for d in months if d.month in WINDOWS]


def current_snapshot(valuations: pd.DataFrame) -> pd.Timestamp:
    """Next window opening after the newest data. Reserved for the current squad, never trained on."""
    newest = valuations["date"].max().normalize()
    return snapshot_dates(newest, newest + pd.DateOffset(months=7))[0]


def next_snapshot(snapshot: pd.Timestamp) -> pd.Timestamp:
    """The window opening after this one."""
    return snapshot_dates(snapshot + pd.Timedelta(days=1), snapshot + pd.DateOffset(months=7))[0]


def snapshot_targets(valuations: pd.DataFrame, snapshot: pd.Timestamp,
                     league: str | None = PREMIER_LEAGUE_ID) -> pd.DataFrame:
    """Latest valuation in the TARGET_WINDOW_DAYS before the snapshot, for players in `league`
    at that valuation (None: any league)."""
    window = valuations[
        (valuations["date"] > snapshot - pd.Timedelta(days=TARGET_WINDOW_DAYS))
        & (valuations["date"] <= snapshot)
    ]
    latest = window.sort_values("date").groupby("player_id").tail(1)
    if league is not None:
        latest = latest[latest["player_club_domestic_competition_id"] == league]
    return pd.DataFrame({
        "player_id": latest["player_id"].to_numpy(),
        "snapshot_date": snapshot,
        "valuation_date": latest["date"].to_numpy(),
        "market_value_in_eur": latest["market_value_in_eur"].to_numpy(),
    })


def attach_next_values(targets: pd.DataFrame, valuations: pd.DataFrame) -> pd.DataFrame:
    """Add the value at the next window, wherever the player is by then; NaN if there is none
    (no valuation in that window, or the window hasn't happened yet)."""
    parts = []
    for snapshot, rows in targets.groupby("snapshot_date"):
        upcoming = next_snapshot(pd.Timestamp(snapshot))
        later = snapshot_targets(valuations, upcoming, league=None).rename(columns={
            "market_value_in_eur": "next_value_in_eur", "valuation_date": "next_valuation_date",
        })
        rows = rows.merge(later[["player_id", "next_value_in_eur", "next_valuation_date"]],
                          on="player_id", how="left")
        rows["next_snapshot_date"] = upcoming
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def main():
    players, appearances, club_games, valuations = load_raw()

    current = current_snapshot(valuations)
    snapshots = snapshot_dates(FIRST_SNAPSHOT, current - pd.Timedelta(days=1))
    print(f"Training snapshots: {snapshots[0].date()} .. {snapshots[-1].date()} "
          f"({current.date()} is reserved for the current squad)")

    targets = pd.concat([snapshot_targets(valuations, s) for s in snapshots], ignore_index=True)
    print(f"Premier League player-snapshots with a target value: {len(targets)}")
    targets = attach_next_values(targets, valuations)
    print(f"  of which with a value at the next window: {targets['next_value_in_eur'].notna().sum()}")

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
