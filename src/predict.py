"""Compare predicted and actual value for a current Premier League player.

Usage: python src/predict.py "Bukayo Saka"
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from features import predict_values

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
    bundle = joblib.load(MODELS_DIR / "value_model.joblib")
    player = row.to_frame().T.infer_objects()

    predicted_value = float(predict_values(bundle, player).iloc[0])
    actual_value = row["market_value_in_eur"]
    diff_pct = (predicted_value - actual_value) / actual_value * 100
    verdict = ("model expects Transfermarkt to raise it" if diff_pct > 0
               else "model expects Transfermarkt to lower it")

    print(f"Player: {row['name']} (snapshot {row['snapshot_date']}, {row['window']} window)")
    print(f"Last 12 months: {int(row['goals_12m'])}G {int(row['assists_12m'])}A, "
          f"{int(row['minutes_12m'])} min ({row['availability_12m']:.0%} of club minutes), "
          f"last club match {int(row['days_since_last_match'])} days before the snapshot")
    if pd.notna(row["prev_value"]):
        print(f"Previous market value: {row['prev_value']:,.0f} EUR")
    else:
        print("No market value from at least six months ago: treat the estimate as a rough guess.")
    print(f"Age {row['age']:.1f}, position {row['position']}")
    print(f"Model estimate (next Transfermarkt valuation): {predicted_value:,.0f} EUR")
    print(f"Current Transfermarkt value: {actual_value:,.0f} EUR")
    print(f"Difference: {diff_pct:+.1f}% ({verdict})")


if __name__ == "__main__":
    main()
