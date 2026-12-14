# Premier League Transfer Value Predictor

**Live demo:** https://pl-transfer-value-predictor.streamlit.app/

Predicts a Premier League player's Transfermarkt market value from the last
two years of club football, age, position and the player's market-value
history, using gradient boosting, and compares the prediction against the
player's actual market value.

## Data source

Player stats and market values come from
[transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)
(CC0, refreshed weekly), not football-data.org. football-data.org's free
tier excludes player stats and squads, and no tier includes market values.

## Project layout

```
src/download_data.py         download raw CSVs into data/raw/ and archive international caps
src/international_history.py dated history of international caps (data/history/)
src/features.py              feature engineering shared by training and lookup
src/build_dataset.py         build the training set (one row per PL player per snapshot)
src/build_current_squad.py   build the lookup set (one row per current PL player)
src/train_model.py           train the model and compare it with two baselines
src/predict.py               CLI: look up a player, predicted vs. actual value
app.py                       Streamlit dashboard with the same lookup
tests/                       pytest tests
```

Two datasets, both built with `src/features.py` so a player is described
the same way at training and at lookup time:

- `data/processed/pl_player_snapshots.csv` (training set): one row per
  player per snapshot, for players whose club was in the Premier League at
  that date. Target: their Transfermarkt value at that date.
- `data/processed/current_squad.csv` (lookup set): players currently on a
  Premier League club's books, at the latest snapshot. That snapshot is
  never used for training, so lookups are out-of-sample.

## Snapshots and transfer windows

Snapshots are taken at the opening of each transfer window: 1 January
(winter) and 1 July (summer). Transfermarkt does its big value updates just
before both (December and late May / June), so each snapshot's target is a
fresh valuation.

The current squad is scored at the next window opening after the newest
valuation in the data: with data downloaded in June that's 1 July (summer),
with data downloaded in December it's 1 January (winter). To get January
predictions, re-run the pipeline with fresh data:

```bash
python src/download_data.py
python src/build_dataset.py
python src/build_current_squad.py
python src/train_model.py
```

`train_model.py` reports the error separately for summer and winter
snapshots. Training on winter snapshots matters: a summer-only model had
15.6% median error on winter snapshots, against 12.4% with both. A
`window` feature (summer/winter) on top of that made the model slightly
worse, so it is kept as a column for reporting but not used as a feature.

## Features

All computed as of the snapshot date, from club competitions only:

- last 12 months: minutes, matches, goals and assists per 90, share of the
  club's minutes played (`availability_12m`)
- the 12 months before that: minutes, goals and assists per 90
- days since the last club match
- previous market value, highest value so far and its change over a year,
  all from valuations at least 180 days before the snapshot
- age, position, sub-position

Per-90 rates are left empty (NaN) below 270 minutes instead of being zero:
a player who didn't play is unknown, not bad. That, plus the previous
value and the year before, is what stops an injured player (Isak in
2025/26: 702 Premier League minutes) from being valued like a fringe
player.

## Model

Gradient boosting (`HistGradientBoostingRegressor`), two parts:

- a change model that predicts how far the value moves from the previous
  one (used whenever there is a previous value, i.e. almost always);
- a level model for players with no valuation history.

A tree model on the value itself can't predict above the values it saw in
whole groups of players, which pulled Haaland down to ~127M; predicting the
change relative to his own previous value doesn't have that ceiling.

`train_model.py` validates by time (trains on older snapshots, tests on
the two most recent) and prints two baselines next to it: "naive" (the
previous value unchanged) and a Ridge regression on the same features. If
the model doesn't beat "naive", it isn't adding anything.

## Setup

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS / Linux
```

Then install dependencies (`requirements-dev.txt` adds pytest):

```bash
pip install -r requirements-dev.txt
```

## Running it

```bash
python src/download_data.py
python src/build_dataset.py
python src/build_current_squad.py
python src/train_model.py
python src/predict.py "Erling Haaland"
```

Tests:

```bash
python -m pytest tests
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

The target for each snapshot is the market value at that date, not the
current value. Using the current value for every past snapshot would leak
future information into old rows. The previous-value features only use
valuations at least 180 days before the snapshot, so they never contain the
target itself. `players.csv` columns such as `contract_expiration_date` and
`international_caps` only hold today's value, so they are not used as
features: on past snapshots they would leak the future.

## Limitations

- The previous market value carries most of the signal. The model mostly
  learns how much to move away from it, so a player Transfermarkt has
  mispriced for a long time will stay mispriced here too.
- Stats from every club competition count the same: a goal in the
  Eredivisie weighs as much as one in the Premier League.
- No contract length (there's no contract history in the data), no club
  prestige, no national-team form yet (see below).
- Contract length would matter most in January (a player with six months
  left can sign a pre-contract elsewhere), but there's no contract history
  in the data, so the model can't learn it without leaking the future.

## Deployment and monthly updates

- `.github/workflows/tests.yml` runs the tests on every push.
- `.github/workflows/monthly-model.yml` runs on the 2nd of every month (or
  from the "Run workflow" button in the Actions tab): it downloads the data,
  rebuilds the datasets, trains the model and uploads `value_model.joblib`,
  `current_squad.csv` and `international_caps.csv` to the `model-latest`
  GitHub release. It never pushes commits; the release notes hold that
  month's `train_model.py` report.
- `app.py` uses the local files if they exist (after running the pipeline
  yourself) and otherwise downloads them from that release, so the hosted
  app needs no data in the repo.

Hosting: [Streamlit Community Cloud](https://share.streamlit.io), pointing
at `app.py` on `master` with Python 3.13. Each push redeploys the app; it
sleeps after 12 hours without visitors and wakes up on the next visit.

The caps history uploaded to the release is the one the workflow updated
that month: download it and commit it to keep `data/history/` current.

Note: transfermarkt-datasets stopped updating in July 2026, so until it
resumes each monthly run republishes the same data.

## National-team history

The model doesn't use national-team form yet, because there's no free,
leak-free source for it:

- The Transfermarkt data only has national-team matches from AFCON 2025
  and the 2026 World Cup: no history to train on.
- `international_caps` in `players.csv` is today's number only; on past
  snapshots it would leak the future.
- API-Football's free plan only serves the 2022 to 2024 seasons, so it
  can't feed current predictions.

So `download_data.py` now records everyone's caps and goals, dated by the
newest match in the downloaded data, in
`data/history/international_caps.csv` (only players whose
numbers changed, so the file stays small). `international_history.caps_as_of()`
reads that history "as of" any snapshot: caps, international goals and caps
gained in the last 12 months.

Run `download_data.py` regularly (monthly is enough) and commit the history
file: unlike `data/raw/` and `data/processed/` it can't be regenerated.
Once it covers a couple of years of snapshots, add the three columns to
`build_features()` and check with `train_model.py` whether they actually
lower the error before keeping them.

## License

The underlying data is CC0 (public domain), via transfermarkt-datasets.
