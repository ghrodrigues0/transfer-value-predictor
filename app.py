"""Streamlit dashboard: streamlit run app.py"""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from currency import CURRENCIES, FALLBACK_RATES, fetch_rates, format_money  # noqa: E402
from build_dataset import next_snapshot  # noqa: E402
from features import predict_next_values  # noqa: E402

ROOT = Path(__file__).resolve().parent
SQUAD_PATH = ROOT / "data" / "processed" / "current_squad.csv"
MODEL_PATH = ROOT / "models" / "forecast_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
# Release files go here, one folder per version, so they never shadow your own pipeline's files.
RELEASE_CACHE = ROOT / ".release_cache"

# Published monthly by .github/workflows/monthly-model.yml
RELEASE_URL = "https://github.com/ghrodrigues0/transfer-value-predictor/releases/download/model-latest"
RELEASE_CHECK_SECONDS = 3600
LOW_MINUTES = 900
MOVE_THRESHOLD_PCT = 10  # same as MOVE_THRESHOLD in train_model.py
RANK_MIN_VALUE_EUR = 5_000_000  # below this, small absolute gaps become huge percentages
RATES_REFRESH_SECONDS = 12 * 3600

st.set_page_config(page_title="PL Transfer Value Predictor", layout="wide")


def using_local_files() -> bool:
    return SQUAD_PATH.exists() and MODEL_PATH.exists()


@st.cache_data(ttl=RELEASE_CHECK_SECONDS, show_spinner=False)
def release_version() -> str:
    """Which release is live, checked at most once an hour: "<data date>+run<id>", so that a
    forced retrain on the same data is a new version too. Older releases only have the date."""
    for name in ("release_version.txt", "source_date.txt"):
        try:
            response = requests.get(f"{RELEASE_URL}/{name}", timeout=10)
            response.raise_for_status()
            return response.text.strip()
        except requests.RequestException:
            continue
    return "unknown"


def current_version() -> str:
    """Changes whenever there is a new model: a new release, or your own retrained files."""
    if using_local_files():
        newest = max(SQUAD_PATH.stat().st_mtime, MODEL_PATH.stat().st_mtime)
        return f"local-{newest:.0f}"
    return release_version()


def resolve(path: Path, version: str) -> Path:
    """Local files win (your own pipeline run); otherwise this version's copy from the release."""
    if path.exists():
        return path
    cached = RELEASE_CACHE / version / path.name
    if not cached.exists():
        response = requests.get(f"{RELEASE_URL}/{path.name}", timeout=60)
        response.raise_for_status()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(response.content)
    return cached


# The version is an argument only so that a new one misses the cache and loads the new files.
@st.cache_data(max_entries=2, show_spinner="Loading the squad...")
def load_data(version: str) -> pd.DataFrame:
    return pd.read_csv(resolve(SQUAD_PATH, version))


@st.cache_resource(max_entries=2, show_spinner="Loading the model...")
def load_model(version: str) -> dict:
    return joblib.load(resolve(MODEL_PATH, version))


@st.cache_data(max_entries=2, show_spinner=False)
def load_metrics(version: str) -> dict | None:
    """Backtest results from train_model.py; optional (older releases don't have them)."""
    try:
        return json.loads(resolve(METRICS_PATH, version).read_text())
    except (OSError, ValueError, requests.RequestException):
        return None


# A failed fetch raises, and Streamlit doesn't cache exceptions: the next run tries again.
@st.cache_data(ttl=RATES_REFRESH_SECONDS, show_spinner=False)
def live_rates() -> tuple[dict, str]:
    return fetch_rates(timeout=3)


def exchange_rates() -> tuple[dict, str]:
    """(rates per 1 EUR, a note on where they come from)."""
    try:
        rates, date = live_rates()
        return rates, f"Exchange rates: European Central Bank, {date}."
    except (requests.RequestException, ValueError):
        return FALLBACK_RATES, "Exchange rates: approximate fixed rates (the rate service is unavailable)."


def currency_picker() -> str:
    """Top-right selector, like most shops and sites; the choice is kept in the URL (?currency=USD)."""
    default = st.query_params.get("currency", "EUR")
    if default not in CURRENCIES:
        default = "EUR"
    choice = st.segmented_control(
        "Currency", list(CURRENCIES), default=default, key="currency",
        format_func=lambda code: f"{CURRENCIES[code]} {code}", label_visibility="collapsed",
    ) or "EUR"  # clicking the selected option again deselects it
    st.query_params["currency"] = choice
    return choice


def call_record(metrics: dict | None) -> dict:
    """Backtest hit rates of the forecast's up and down calls, pooled over the windows."""
    if not metrics or "forecast" not in metrics:
        return {}
    out = {}
    for name in ("up", "down"):
        windows = [w["direction"] for w in metrics["forecast"]["backtest"] if w["direction"][f"{name}_calls"]]
        calls = sum(d[f"{name}_calls"] for d in windows)
        if calls:
            out[name] = {
                "hit": sum(d[f"{name}_hit_rate"] * d[f"{name}_calls"] for d in windows) / calls,
                "base": sum(d[f"{name}_base_rate"] for d in windows) / len(windows),
                "calls": calls,
            }
    return out


def call_note(change_pct: float, record: dict) -> str:
    if change_pct >= MOVE_THRESHOLD_PCT and "up" in record:
        r = record["up"]
        return (f"The model expects a rise. In the backtest its rise calls were right "
                f"{r['hit']:.0%} of the time (any player rose {r['base']:.0%} of the time): "
                "a weak signal, treat it as a maybe.")
    if change_pct <= -MOVE_THRESHOLD_PCT and "down" in record:
        r = record["down"]
        return (f"The model expects a fall. In the backtest its fall calls were right "
                f"{r['hit']:.0%} of the time (any player fell {r['base']:.0%} of the time).")
    return (f"Less than {MOVE_THRESHOLD_PCT}% either way: the model doesn't expect a clear move.")


def main():
    title_col, currency_col = st.columns([5, 1], vertical_alignment="center")
    with title_col:
        st.title("Premier League Transfer Value Predictor")
    with currency_col:
        currency = currency_picker()
    rates, rates_note = exchange_rates()
    rate, symbol = rates[currency], CURRENCIES[currency]

    def money(eur: float) -> str:
        return format_money(eur, currency, rates)

    version = current_version()
    try:
        squad = load_data(version)
        model = load_model(version)
    except (FileNotFoundError, requests.RequestException):
        st.error(
            "No data/model found locally or in the GitHub release. Run these first, in order:\n\n"
            "```\npython src/download_data.py\n"
            "python src/build_dataset.py\n"
            "python src/build_current_squad.py\n"
            "python src/train_model.py\n```"
        )
        st.stop()
    metrics = load_metrics(version)
    record = call_record(metrics)

    snapshot = pd.Timestamp(str(squad["snapshot_date"].iloc[0])[:10])
    target_date = next_snapshot(snapshot)
    st.caption(
        f"Forecasts each Premier League player's Transfermarkt value on {target_date:%d %B %Y} "
        f"(the next transfer window) from what is known on {snapshot:%d %B %Y}: the current "
        "value and how it moved, the last two years of club football, age and position. It "
        "forecasts Transfermarkt's number, not a transfer fee."
    )
    source = "your local pipeline run" if version.startswith("local-") else f"data up to {version.split('+')[0]}"
    st.caption(f"Model and squad: {source}. The app checks for a newer release every hour. "
               + ("" if currency == "EUR" else rates_note))

    squad = squad.rename(columns={"value_now": "transfermarkt_value_in_eur"})
    squad = squad[squad["transfermarkt_value_in_eur"] > 0].copy()
    squad["forecast_in_eur"] = predict_next_values(model, squad)
    squad["change_pct"] = (squad["forecast_in_eur"] / squad["transfermarkt_value_in_eur"] - 1) * 100

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Look up a player")
        name = st.selectbox("Player", sorted(squad["name"].unique()))
        row = squad[squad["name"] == name].iloc[0]

        st.metric("Transfermarkt value now", money(row["transfermarkt_value_in_eur"]))
        st.metric(
            f"Forecast for {target_date:%d %b %Y}",
            money(row["forecast_in_eur"]),
            delta=f"{row['change_pct']:+.1f}%",
        )
        st.caption(call_note(row["change_pct"], record))
        st.write(
            f"Last 12 months: **{int(row['goals_12m'])}** goals, **{int(row['assists_12m'])}** assists, "
            f"**{int(row['minutes_12m'])}** minutes (**{row['availability_12m']:.0%}** of club minutes), "
            f"age **{row['age']:.1f}**, position **{row['position']}**"
        )
        if row["minutes_12m"] < LOW_MINUTES:
            st.caption(
                f"Under {LOW_MINUTES} minutes in the last 12 months (injury or little game time). "
                "The forecast leans on the current value and the season before."
            )

    with col2:
        st.subheader("Forecast vs. current value, current squad")
        chart_df = squad[["name", "transfermarkt_value_in_eur", "forecast_in_eur", "change_pct"]].copy()
        chart_df["transfermarkt_value"] = chart_df["transfermarkt_value_in_eur"] * rate
        chart_df["forecast"] = chart_df["forecast_in_eur"].clip(lower=1) * rate
        scatter = (
            alt.Chart(chart_df)
            .mark_circle(size=60, opacity=0.6)
            .encode(
                x=alt.X("transfermarkt_value", scale=alt.Scale(type="log"),
                        title=f"Transfermarkt value now ({currency}, log scale)"),
                y=alt.Y("forecast", scale=alt.Scale(type="log"),
                        title=f"Forecast for {target_date:%b %Y} ({currency}, log scale)"),
                tooltip=[
                    alt.Tooltip("name", title="Player"),
                    alt.Tooltip("transfermarkt_value", title=f"Now ({currency})", format=",.0f"),
                    alt.Tooltip("forecast", title=f"Forecast ({currency})", format=",.0f"),
                    alt.Tooltip("change_pct", title="Change (%)", format="+.1f"),
                ],
            )
        )
        diag_df = pd.DataFrame({"x": [1e5 * rate, 3e8 * rate]})
        diagonal = alt.Chart(diag_df).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x", y="x")
        st.altair_chart(scatter + diagonal, width="stretch")
        st.caption("On the dashed line the value stays the same. Above it the model expects a "
                   "rise, below it a fall. Its fall calls have been far more reliable than its rise calls.")

    st.subheader("Biggest expected moves")
    st.caption(f"Players worth at least {money(RANK_MIN_VALUE_EUR)} now: below that, small "
               "absolute moves show up as huge percentages.")
    ranked = squad.loc[
        squad["transfermarkt_value_in_eur"] >= RANK_MIN_VALUE_EUR,
        ["name", "transfermarkt_value_in_eur", "forecast_in_eur", "change_pct"],
    ].sort_values("change_pct")
    ranked["transfermarkt_value"] = ranked.pop("transfermarkt_value_in_eur") * rate
    ranked["forecast"] = ranked.pop("forecast_in_eur") * rate
    ranked = ranked[["name", "transfermarkt_value", "forecast", "change_pct"]]
    column_config = {
        "name": st.column_config.TextColumn("Player"),
        "transfermarkt_value": st.column_config.NumberColumn("Value now", format=f"{symbol} %,d"),
        "forecast": st.column_config.NumberColumn(f"Forecast {target_date:%b %Y}", format=f"{symbol} %,d"),
        "change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
    }
    tab1, tab2 = st.tabs(["Expected falls", "Expected rises"])
    with tab1:
        st.dataframe(ranked.head(15), width="stretch", hide_index=True, column_config=column_config)
    with tab2:
        st.dataframe(ranked.tail(15).sort_values("change_pct", ascending=False), width="stretch",
                     hide_index=True, column_config=column_config)
        if "up" in record:
            st.caption(f"Rise calls were right {record['up']['hit']:.0%} of the time in the backtest: "
                       "read this list as candidates, not predictions.")


if __name__ == "__main__":
    main()
