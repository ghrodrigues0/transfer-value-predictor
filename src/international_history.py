"""Dated history of international caps, since players.csv only has today's numbers."""
from pathlib import Path

import pandas as pd

HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "history" / "international_caps.csv"
COLUMNS = ["player_id", "recorded_on", "international_caps", "international_goals"]


def load_history(path: Path = HISTORY_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS).astype({"recorded_on": "datetime64[ns]"})
    return pd.read_csv(path, parse_dates=["recorded_on"])


def new_records(history: pd.DataFrame, players: pd.DataFrame, recorded_on: pd.Timestamp) -> pd.DataFrame:
    """Players whose caps or goals changed since their last record."""
    current = players[["player_id", "international_caps", "international_goals"]].copy()
    current = current.dropna(subset=["international_caps"])
    current["international_goals"] = current["international_goals"].fillna(0)
    current = current.astype({"international_caps": int, "international_goals": int})

    if history.empty:
        changed = current
    else:
        last = history.sort_values("recorded_on").groupby("player_id").tail(1)
        merged = current.merge(last, on="player_id", how="left", suffixes=("", "_last"))
        changed = merged[
            (merged["international_caps"] != merged["international_caps_last"])
            | (merged["international_goals"] != merged["international_goals_last"])
        ]

    out = changed[["player_id", "international_caps", "international_goals"]].copy()
    out.insert(1, "recorded_on", pd.Timestamp(recorded_on).normalize())
    return out[COLUMNS]


def archive(players: pd.DataFrame, recorded_on: pd.Timestamp, path: Path = HISTORY_PATH) -> int:
    """Append the changes to the history file and return how many rows were added."""
    history = load_history(path)
    rows = new_records(history, players, recorded_on)
    if rows.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([history, rows], ignore_index=True).to_csv(path, index=False, date_format="%Y-%m-%d")
    return len(rows)


def caps_as_of(history: pd.DataFrame, player_ids, snapshot: pd.Timestamp) -> pd.DataFrame:
    """Caps as of the snapshot. NaN where the history is too short."""
    snapshot = pd.Timestamp(snapshot)
    hist = history[history["player_id"].isin(player_ids)].sort_values("recorded_on")

    def latest_before(date):
        return hist[hist["recorded_on"] <= date].groupby("player_id").tail(1).set_index("player_id")

    now = latest_before(snapshot)
    year_ago = latest_before(snapshot - pd.Timedelta(days=365))

    out = pd.DataFrame(index=pd.Index(player_ids, name="player_id"))
    out["intl_caps"] = now["international_caps"]
    out["intl_goals"] = now["international_goals"]
    out["intl_caps_12m"] = now["international_caps"] - year_ago["international_caps"]
    return out
