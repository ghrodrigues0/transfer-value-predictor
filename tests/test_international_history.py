"""Tests for src/international_history.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from international_history import archive, caps_as_of, load_history  # noqa: E402


def players(caps_a, caps_b):
    return pd.DataFrame({
        "player_id": [1, 2, 3],
        "international_caps": [caps_a, caps_b, np.nan],  # player 3: no national team
        "international_goals": [5, 0, np.nan],
    })


def test_only_changes_are_recorded(tmp_path):
    path = tmp_path / "caps.csv"
    assert archive(players(10, 0), pd.Timestamp("2026-12-14"), path) == 2
    assert archive(players(10, 0), pd.Timestamp("2026-12-21"), path) == 0  # nothing changed
    assert archive(players(12, 0), pd.Timestamp("2027-03-30"), path) == 1  # only player 1
    assert len(load_history(path)) == 3


def test_caps_as_of_uses_only_the_past(tmp_path):
    path = tmp_path / "caps.csv"
    archive(players(10, 0), pd.Timestamp("2026-01-01"), path)
    archive(players(15, 0), pd.Timestamp("2027-01-01"), path)
    archive(players(30, 0), pd.Timestamp("2027-06-01"), path)
    out = caps_as_of(load_history(path), [1, 2, 3], pd.Timestamp("2027-01-01"))

    assert out.loc[1, "intl_caps"] == 15  # ignores the future record
    assert out.loc[1, "intl_caps_12m"] == 5
    assert np.isnan(out.loc[3, "intl_caps"])


def test_history_too_short_gives_unknown_change(tmp_path):
    path = tmp_path / "caps.csv"
    archive(players(10, 0), pd.Timestamp("2026-12-14"), path)
    out = caps_as_of(load_history(path), [1], pd.Timestamp("2027-01-01"))
    assert out.loc[1, "intl_caps"] == 10
    assert np.isnan(out.loc[1, "intl_caps_12m"])
