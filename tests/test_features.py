"""Tests for src/features.py on tiny hand-made tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import MAX_DAYS_SINCE_MATCH, build_features  # noqa: E402

SNAPSHOT = pd.Timestamp("2025-07-01")


def make_tables():
    players = pd.DataFrame({
        "player_id": [1, 2],
        "name": ["Regular", "Injured"],
        "date_of_birth": pd.to_datetime(["2000-01-01", "1999-01-01"]),
        "position": ["Attack", "Attack"],
        "sub_position": ["Centre-Forward", "Centre-Forward"],
    })
    # Player 2 only played the year before (injured).
    dates_last_year = pd.date_range("2024-09-01", periods=10, freq="14D")
    dates_year_before = pd.date_range("2023-09-01", periods=10, freq="14D")
    appearances = pd.concat([
        pd.DataFrame({"player_id": 1, "player_club_id": 100, "date": dates_last_year,
                      "competition_id": "GB1", "goals": 1, "assists": 0, "minutes_played": 90}),
        pd.DataFrame({"player_id": 2, "player_club_id": 100, "date": dates_year_before,
                      "competition_id": "GB1", "goals": 1, "assists": 1, "minutes_played": 90}),
    ], ignore_index=True)
    club_games = pd.DataFrame({"club_id": 100, "date": dates_last_year.append(dates_year_before)})
    valuations = pd.DataFrame({
        "player_id": [1, 2, 2, 2],
        # The last one is after the snapshot: nothing may use it.
        "date": pd.to_datetime(["2024-06-01", "2024-06-01", "2025-06-15", "2025-08-01"]),
        "market_value_in_eur": [10_000_000, 50_000_000, 999_000_000, 1],
    })
    return players, appearances, club_games, valuations


def run():
    players, appearances, club_games, valuations = make_tables()
    rows = pd.DataFrame({"player_id": [1, 2], "snapshot_date": SNAPSHOT})
    return build_features(rows, players, appearances, club_games, valuations).set_index("name")


def test_rates_and_availability():
    df = run()
    assert df.loc["Regular", "minutes_12m"] == 900
    assert df.loc["Regular", "goals_p90_12m"] == 1.0
    assert df.loc["Regular", "availability_12m"] == 1.0


def test_injured_player_rates_are_unknown_not_zero():
    df = run()
    assert df.loc["Injured", "minutes_12m"] == 0
    assert np.isnan(df.loc["Injured", "goals_p90_12m"])
    assert df.loc["Injured", "goals_p90_prev_12m"] == 1.0
    assert 365 < df.loc["Injured", "days_since_last_match"] <= MAX_DAYS_SINCE_MATCH


def test_window_comes_from_snapshot_month():
    assert (run()["window"] == "summer").all()


def test_previous_value_never_uses_recent_valuations():
    # The 999M valuation is too close to the snapshot to be used.
    df = run()
    assert df.loc["Injured", "prev_value"] == 50_000_000
    assert df.loc["Injured", "log_max_value"] == np.log1p(50_000_000)


def test_recent_value_is_the_latest_up_to_the_snapshot():
    df = run()
    assert df.loc["Injured", "value_now"] == 999_000_000  # not the 1 EUR valuation after the snapshot
    assert df.loc["Injured", "days_since_valuation"] == 16
    assert df.loc["Injured", "log_change_now_12m"] == np.log1p(999_000_000) - np.log1p(50_000_000)
    assert df.loc["Regular", "value_now"] == 10_000_000
    assert df.loc["Regular", "log_change_now_12m"] == 0  # same single valuation a year ago and now
