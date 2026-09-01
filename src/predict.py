"""
Look up a player currently in a Premier League squad and compare the
model's predicted market value against their actual current Transfermarkt
value.

Usage:
    python src/predict.py "Bukayo Saka"

Uses data/processed/current_squad.csv (built by src/build_current_squad.py).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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
    pipeline = joblib.load(MODELS_DIR / "linear_regression.joblib")

    features = pd.DataFrame([{
        "goals": row["goals"],
        "assists": row["assists"],
        "minutes_played": row["minutes_played"],
        "matches_played": row["matches_played"],
        "age_at_season_end": row["age_at_season_end"],
        "position": row["position"],
    }])

    predicted_value = float(np.expm1(pipeline.predict(features)[0]))
    actual_value = row["market_value_in_eur"]
    diff_pct = (predicted_value - actual_value) / actual_value * 100
    verdict = "model thinks UNDERVALUED" if diff_pct > 0 else "model thinks OVERVALUED"

    print(f"Player: {row['name']} (stats season used: {int(row['season'])})")
    print(f"Stats used: {int(row['goals'])}G {int(row['assists'])}A, "
          f"{int(row['minutes_played'])} min, age {row['age_at_season_end']:.1f}, "
          f"position {row['position']}")
    print(f"Model-predicted value: {predicted_value:,.0f} EUR")
    print(f"Actual current value:  {actual_value:,.0f} EUR")
    print(f"Difference: {diff_pct:+.1f}% ({verdict})")


if __name__ == "__main__":
    main()
