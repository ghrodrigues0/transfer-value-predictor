"""Checks the monthly workflow runs before publishing a model.

  python src/check_release.py fresh CURRENT_DATE_FILE PREVIOUS_DATE_FILE
      prints fresh=true or fresh=false: is the data newer than the last release's?
  python src/check_release.py gate METRICS_FILE
      exits with an error if any model failed its quality gate in train_model.py
"""
import json
import sys
from pathlib import Path


def is_fresh(current_date_file: Path, previous_date_file: Path) -> bool:
    """True when there is no previous release to compare with, or its data is older."""
    if not previous_date_file.exists():
        return True
    return current_date_file.read_text().strip() > previous_date_file.read_text().strip()


def gates(metrics: dict) -> dict:
    """Every quality gate in the metrics: the value model's and, if present, the forecast's."""
    found = {"value model": metrics["quality_gate"]}
    if "forecast" in metrics:
        found["forecast"] = metrics["forecast"]["quality_gate"]
    return found


def gate_passed(metrics_file: Path) -> bool:
    return all(g["passed"] for g in gates(json.loads(metrics_file.read_text())).values())


def main(argv: list) -> int:
    command, *paths = argv
    if command == "fresh":
        current, previous = map(Path, paths)
        fresh = is_fresh(current, previous)
        old = previous.read_text().strip() if previous.exists() else "none"
        print(f"Data date {current.read_text().strip()}, last release {old}", file=sys.stderr)
        print(f"fresh={'true' if fresh else 'false'}")
        return 0
    if command == "gate":
        for name, gate in gates(json.loads(Path(paths[0]).read_text())).items():
            print(f"Quality gate, {name}: {gate['windows_won']}/{gate['windows']} windows won, "
                  f"{gate['required']} required")
        return 0 if gate_passed(Path(paths[0])) else 1
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
