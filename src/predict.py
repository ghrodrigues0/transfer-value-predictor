"""Forecast a current Premier League player's value at the next transfer window.

Usage: python src/predict.py "Bukayo Saka"
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from build_dataset import next_snapshot
from features import predict_next_values

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def find_player(query: str) -> pd.Series:
    df = pd.read_csv(PROCESSED_DIR / "current_squad.csv")
    matches = df[df["name"].str.contains(query, case=False, na=False)]
    if matches.empty:
        raise SystemExit(f"No current Premier League player found matching '{query}'.")
    if len(matches) > 1:
        print("Multiple players match, be more specific:")
        print(matches[["player_id", "name"]].to_string(index=False))
        raise SystemExit(1)
    return matches.iloc[0]


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python src/predict.py "<player name>"')
    query = " ".join(sys.argv[1:])

    row = find_player(query)
    bundle = joblib.load(MODELS_DIR / "forecast_model.joblib")
    player = row.to_frame().T.infer_objects()

    snapshot = pd.Timestamp(row["snapshot_date"])
    forecast = float(predict_next_values(bundle, player).iloc[0])
    now = row["value_now"]
    change_pct = (forecast / now - 1) * 100

    print(f"Player: {row['name']} (data as of {snapshot.date()})")
    print(f"Last 12 months: {int(row['goals_12m'])}G {int(row['assists_12m'])}A, "
          f"{int(row['minutes_12m'])} min ({row['availability_12m']:.0%} of club minutes), "
          f"last club match {int(row['days_since_last_match'])} days before")
    print(f"Age {row['age']:.1f}, position {row['position']}")
    print(f"Transfermarkt value now: {now:,.0f} EUR")
    print(f"Forecast for {next_snapshot(snapshot).date()}: {forecast:,.0f} EUR ({change_pct:+.1f}%)")


if __name__ == "__main__":
    main()
