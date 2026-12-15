"""Tests for the evaluation in src/train_model.py (no model is trained here)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from train_model import (  # noqa: E402
    direction_scores,
    errors,
    quality_gate,
    score_forecast_window,
    score_window,
)


def make_window():
    # Rows 0-2 have a previous value, row 3 doesn't.
    return pd.DataFrame({
        "market_value_in_eur": [10e6, 20e6, 40e6, 5e6],
        "log_prev_value": np.log1p([10e6, 10e6, 40e6]).tolist() + [np.nan],
    })


def test_errors():
    e = errors([10, 20], [11, 18])
    assert e["median_pct"] == 10.0
    assert e["mae_eur"] == 1.5


def test_naive_and_model_are_scored_on_the_same_rows():
    # The model misses row 3 badly; that must not count against it in the naive comparison.
    gbm = np.array([10e6, 20e6, 40e6, 50e6])
    w = score_window(make_window(), {"gbm": gbm})

    assert w["rows_with_prev"] == 3
    assert w["with_prev"]["gbm"]["mae_eur"] == pytest.approx(0, abs=1)
    assert w["with_prev"]["naive"]["mae_eur"] == pytest.approx(10e6 / 3)
    assert w["without_prev"]["gbm"]["median_pct"] == pytest.approx(900.0)
    assert "naive" not in w["without_prev"]
    assert w["gbm_beats_naive_mae"]


def test_a_tie_with_naive_is_not_a_win():
    naive_copy = np.expm1(make_window()["log_prev_value"].fillna(0).to_numpy())
    assert not score_window(make_window(), {"gbm": naive_copy})["gbm_beats_naive_mae"]


def test_quality_gate():
    won = [{"gbm_beats_naive_mae": b} for b in (True, True, False, True)]
    lost = [{"gbm_beats_naive_mae": b} for b in (True, False, False, True)]
    assert quality_gate(won)["passed"]
    assert not quality_gate(lost)["passed"]


def test_direction_scores():
    now = [10, 10, 10, 10]
    actual = [12, 10, 8, 7]       # up, unchanged, down, down
    predicted = [12, 9.5, 8, 11.5]  # up call, no call (-5%), down call, up call (wrong)
    d = direction_scores(now, actual, predicted)
    assert d["up_calls"] == 2 and d["up_hit_rate"] == 0.5
    assert d["down_calls"] == 1 and d["down_hit_rate"] == 1.0
    assert d["up_base_rate"] == 0.25 and d["down_base_rate"] == 0.5


def test_forecast_naive_is_todays_value():
    window = pd.DataFrame({
        "next_value_in_eur": [12e6, 8e6],
        "value_now": [10e6, 10e6],
    })
    w = score_forecast_window(window, {"gbm": np.array([12e6, 8e6])})
    assert w["errors"]["naive"]["mae_eur"] == 2e6
    assert w["errors"]["gbm"]["mae_eur"] == 0
    assert w["gbm_beats_naive_mae"]
