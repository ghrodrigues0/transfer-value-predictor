"""
Download the raw Transfermarkt tables needed for this project.

Source: transfermarkt-datasets (github.com/dcaribou/transfermarkt-datasets),
CC0 licensed, refreshed weekly. football-data.org was the original plan but
its free tier has no player stats and no tier includes market values, so
this uses Transfermarkt's CSV exports instead.

Pulls players, appearances, player_valuations, games and competitions from
a public R2 bucket. If that host is blocked on your network, grab
transfermarkt-datasets.zip from the same bucket manually, or use kagglehub
with the "davidcariboo/player-scores" dataset, and drop the CSVs in data/raw/.
"""
import gzip
import shutil
from pathlib import Path

import requests

BASE_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TABLES = ["players", "appearances", "player_valuations", "games", "competitions"]

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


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
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        download_table(table)


if __name__ == "__main__":
    main()
