"""Tests for src/check_release.py."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from check_release import gate_passed, is_fresh  # noqa: E402


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_first_release_is_always_fresh(tmp_path):
    assert is_fresh(write(tmp_path / "now.txt", "2026-07-19\n"), tmp_path / "missing.txt")


def test_same_data_is_not_fresh(tmp_path):
    now = write(tmp_path / "now.txt", "2026-07-19\n")
    assert not is_fresh(now, write(tmp_path / "old.txt", "2026-07-19"))
    assert is_fresh(now, write(tmp_path / "older.txt", "2026-06-30"))


def test_gate(tmp_path):
    passed = write(tmp_path / "a.json", json.dumps({"quality_gate": {"passed": True}}))
    failed = write(tmp_path / "b.json", json.dumps({"quality_gate": {"passed": False}}))
    assert gate_passed(passed)
    assert not gate_passed(failed)


def test_gate_needs_the_forecast_to_pass_too(tmp_path):
    def metrics(value_ok, forecast_ok):
        return json.dumps({"quality_gate": {"passed": value_ok},
                           "forecast": {"quality_gate": {"passed": forecast_ok}}})
    assert gate_passed(write(tmp_path / "a.json", metrics(True, True)))
    assert not gate_passed(write(tmp_path / "b.json", metrics(True, False)))
