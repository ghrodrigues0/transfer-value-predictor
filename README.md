# Premier League Transfer Value Predictor

Predicts a Premier League player's market value from on-pitch stats (goals,
assists, minutes played, age, position) using linear regression, and
compares the prediction against the player's actual market value.

## Data source

Player stats and market values come from
[transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)
(CC0, refreshed weekly), not football-data.org. football-data.org's free
tier excludes player stats and squads, and no tier includes market values.

## Project layout

```
src/download_data.py       download raw CSVs into data/raw/
src/build_dataset.py       build the training set (one row per player/PL season)
src/build_current_squad.py build the lookup set (one row per current PL player)
src/train_model.py         train and evaluate the linear regression model
src/predict.py             CLI: look up a player, predicted vs. actual value
app.py                     Streamlit dashboard with the same lookup
```

Two datasets, built separately:

- `data/processed/pl_player_seasons.csv` (training set): every player who's
  appeared in the Premier League historically, one row per season, using
  PL-only stats.
- `data/processed/current_squad.csv` (lookup set): only players currently
  on a Premier League club's books. Players with PL history use their most
  recent PL-only season, matching what the model was trained on. Players
  with little or no PL history (recent arrivals) fall back to their most
  recent season in any competition, since there's no PL data to use yet.

## Setup

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS / Linux
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

## Running it

```bash
python src/download_data.py
python src/build_dataset.py
python src/build_current_squad.py
python src/train_model.py
python src/predict.py "Erling Haaland"
```

Or, for the browser dashboard once the steps above have run once:

```bash
streamlit run app.py
```

### If download_data.py can't reach the data host

It downloads from a public Cloudflare R2 bucket over HTTPS, no API key
needed. If your network blocks that host, use one of these instead, then
drop the resulting CSVs into `data/raw/`:

- download `transfermarkt-datasets.zip` manually from
  https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip
  and unzip it, or
- use Kaggle instead:

  ```bash
  pip install kagglehub
  python -c "import kagglehub; print(kagglehub.dataset_download('davidcariboo/player-scores'))"
  ```

  This prints a local folder path; copy the CSVs from there into `data/raw/`.
  (Requires a free Kaggle account and API token, see
  https://github.com/Kaggle/kagglehub#authenticate.)

## Target leakage

The target for each player-season is the market value at that season's end,
not the current value. Using current value for every past season would leak
future information into old rows (a rookie season from years ago would be
labelled with today's value). `build_dataset.py` looks up the closest known
valuation via `pandas.merge_asof`.

## Limitations

Five features (goals, assists, minutes, age, position) is a simple
baseline. Real transfer value also depends on club prestige, contract
length, nationality, transfer hype, injury history, none of which are in
this dataset. Expect a modest R^2. Possible next steps: more features
(club, nationality, contract time remaining, international caps), a
non-linear model (RandomForestRegressor, GradientBoostingRegressor), or
regularization (Ridge, Lasso) once there are more features.

## License

The underlying data is CC0 (public domain), via transfermarkt-datasets.
