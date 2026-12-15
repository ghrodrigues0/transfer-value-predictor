"""Tests for the snapshot calendar in src/build_dataset.py."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from build_dataset import attach_next_values, current_snapshot, next_snapshot, snapshot_dates  # noqa: E402


def valuations_up_to(date: str) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(["2020-01-01", date])})


def test_snapshot_dates_are_window_openings():
    dates = snapshot_dates(pd.Timestamp("2024-07-01"), pd.Timestamp("2026-01-01"))
    assert dates == [pd.Timestamp(d) for d in ["2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01"]]


def test_data_from_december_predicts_the_winter_window():
    assert current_snapshot(valuations_up_to("2026-12-14")) == pd.Timestamp("2027-01-01")


def test_data_from_june_predicts_the_summer_window():
    assert current_snapshot(valuations_up_to("2026-06-12")) == pd.Timestamp("2026-07-01")


def test_snapshot_on_the_day_itself():
    assert current_snapshot(valuations_up_to("2026-07-01")) == pd.Timestamp("2026-07-01")


def test_next_snapshot():
    assert next_snapshot(pd.Timestamp("2025-07-01")) == pd.Timestamp("2026-01-01")
    assert next_snapshot(pd.Timestamp("2026-01-01")) == pd.Timestamp("2026-07-01")


def test_next_value_comes_from_any_league():
    targets = pd.DataFrame({
        "player_id": [1, 2],
        "snapshot_date": pd.Timestamp("2025-07-01"),
        "market_value_in_eur": [10e6, 20e6],
    })
    valuations = pd.DataFrame({
        "player_id": [1, 1, 2],
        "date": pd.to_datetime(["2025-12-10", "2026-01-02", "2025-06-01"]),
        "market_value_in_eur": [15e6, 99e6, 20e6],
        # Player 1 moved to Spain; that still counts. The valuation after 1 January doesn't.
        "player_club_domestic_competition_id": ["ES1", "ES1", "GB1"],
    })
    out = attach_next_values(targets, valuations).set_index("player_id")
    assert out.loc[1, "next_value_in_eur"] == 15e6
    assert out.loc[1, "next_snapshot_date"] == pd.Timestamp("2026-01-01")
    assert pd.isna(out.loc[2, "next_value_in_eur"])  # no valuation in the next window
