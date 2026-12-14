"""Download the raw Transfermarkt tables and archive international caps.

Usage: python src/download_data.py [--previous-history PATH]
"""
import argparse
import gzip
import shutil
from pathlib import Path

import pandas as pd
import requests

from international_history import HISTORY_PATH, archive

BASE_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TABLES = ["players", "appearances", "player_valuations", "games", "competitions"]

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
SOURCE_DATE_PATH = RAW_DIR / "source_date.txt"


def download_table(table: str) -> Path:
    url = f"{BASE_URL}/{table}.csv.gz"
    gz_path = RAW_DIR / f"{table}.csv.gz"
    csv_path = RAW_DIR / f"{table}.csv"

    print(f"Downloading {url}")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(gz_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)

    with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    gz_path.unlink()
    print(f"  saved {csv_path} ({csv_path.stat().st_size / 1e6:.1f} MB)")
    return csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous-history", type=Path,
                        help="another copy of the caps history (e.g. the last release's) to merge in")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        download_table(table)

    # Dated by the newest match in the data, not today: the source can lag behind.
    data_date = pd.read_csv(RAW_DIR / "games.csv", usecols=["date"], parse_dates=["date"])["date"].max()
    SOURCE_DATE_PATH.write_text(f"{data_date:%Y-%m-%d}\n")
    print(f"Newest match in the data: {data_date.date()} (written to {SOURCE_DATE_PATH})")

    # players.csv only has the latest caps: save them before the next download.
    players = pd.read_csv(RAW_DIR / "players.csv")
    added = archive(players, data_date, previous=args.previous_history)
    print(f"International caps history: {added} changed players recorded in {HISTORY_PATH}")


if __name__ == "__main__":
    main()
