"""Dated history of international caps, since players.csv only has today's numbers."""
from pathlib import Path

import pandas as pd

HISTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "history" / "international_caps.csv"
COLUMNS = ["player_id", "recorded_on", "international_caps", "international_goals"]


def empty_history() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS).astype({"recorded_on": "datetime64[ns]"})


def load_history(path: Path = HISTORY_PATH) -> pd.DataFrame:
    if not path.exists():
        return empty_history()
    return pd.read_csv(path, parse_dates=["recorded_on"])


def merge_histories(*histories: pd.DataFrame) -> pd.DataFrame:
    """One history from several copies (the repo's and the last release's), without duplicates."""
    frames = [h for h in histories if not h.empty]
    if not frames:
        return empty_history()
    merged = pd.concat(frames, ignore_index=True)
    merged["recorded_on"] = pd.to_datetime(merged["recorded_on"])
    merged = merged.drop_duplicates(subset=["player_id", "recorded_on"], keep="last")
    return merged.sort_values(["recorded_on", "player_id"]).reset_index(drop=True)[COLUMNS]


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


def archive(players: pd.DataFrame, recorded_on: pd.Timestamp, path: Path = HISTORY_PATH,
            previous: Path | None = None) -> int:
    """Append the changes to the history file and return how many rows were added.

    previous: another copy of the history (the last release's) to merge in first, so that
    records made by earlier runs are kept even though they were never committed.
    """
    history = load_history(path)
    if previous is not None:
        history = merge_histories(history, load_history(previous))
    rows = new_records(history, players, recorded_on)
    path.parent.mkdir(parents=True, exist_ok=True)
    merge_histories(history, rows).to_csv(path, index=False, date_format="%Y-%m-%d")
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
