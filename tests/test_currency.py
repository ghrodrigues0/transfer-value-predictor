"""Tests for src/currency.py (no network)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from currency import FALLBACK_RATES, format_money, parse_rates  # noqa: E402


def test_parse_rates():
    payload = {"amount": 1.0, "base": "EUR", "date": "2026-12-11",
               "rates": {"GBP": 0.85, "USD": 1.2}}
    assert parse_rates(payload) == {"EUR": 1.0, "USD": 1.2, "GBP": 0.85}


@pytest.mark.parametrize("payload", [
    {"base": "USD", "rates": {"GBP": 0.85, "USD": 1.0}},  # wrong base
    {"base": "EUR", "rates": {"GBP": 0.85, "USD": 0}},     # nonsense rate
])
def test_bad_answers_are_rejected(payload):
    with pytest.raises(ValueError):
        parse_rates(payload)


def test_missing_currency_is_rejected():
    with pytest.raises(KeyError):
        parse_rates({"base": "EUR", "rates": {"USD": 1.2}})


def test_format_money():
    rates = {"EUR": 1.0, "USD": 1.2, "GBP": 0.85}
    assert format_money(85_000_000, "EUR", rates) == "€85,000,000"
    assert format_money(85_000_000, "USD", rates) == "$102,000,000"
    assert format_money(85_000_000, "GBP", rates) == "£72,250,000"


def test_fallback_covers_every_currency():
    assert set(FALLBACK_RATES) == {"EUR", "USD", "GBP"}
