"""Tests for the snapshot calendar in src/build_dataset.py."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from build_dataset import current_snapshot, snapshot_dates  # noqa: E402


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
