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
from features import predict_values  # noqa: E402

ROOT = Path(__file__).resolve().parent
SQUAD_PATH = ROOT / "data" / "processed" / "current_squad.csv"
MODEL_PATH = ROOT / "models" / "value_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
# Release files go here, one folder per version, so they never shadow your own pipeline's files.
RELEASE_CACHE = ROOT / ".release_cache"

# Published monthly by .github/workflows/monthly-model.yml
RELEASE_URL = "https://github.com/ghrodrigues0/transfer-value-predictor/releases/download/model-latest"
RELEASE_CHECK_SECONDS = 3600
LOW_MINUTES = 900
RANK_MIN_VALUE_EUR = 5_000_000  # below this, small absolute gaps become huge percentages
RATES_REFRESH_SECONDS = 12 * 3600

st.set_page_config(page_title="PL Transfer Value Predictor", layout="wide")


def using_local_files() -> bool:
    return SQUAD_PATH.exists() and MODEL_PATH.exists()


@st.cache_data(ttl=RELEASE_CHECK_SECONDS, show_spinner=False)
def release_version() -> str:
    """Date of the data behind the latest release, checked at most once an hour."""
    try:
        response = requests.get(f"{RELEASE_URL}/source_date.txt", timeout=10)
        response.raise_for_status()
        return response.text.strip()
    except requests.RequestException:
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


def backtest_caption(metrics: dict | None) -> str:
    if not metrics:
        return ""
    last = metrics["backtest"][-1]
    gbm, naive = last["with_prev"]["gbm"], last["with_prev"]["naive"]
    return (
        f" Backtest on the {last['snapshot']} window: median error {gbm['median_pct']:.1f}% "
        f"(keeping the previous value unchanged: {naive['median_pct']:.1f}%)."
    )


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

    snapshot = str(squad["snapshot_date"].iloc[0])[:10]
    st.caption(
        f"Estimates Transfermarkt's market value on {snapshot}, the opening of the first "
        "transfer window after the newest data. It is an estimate of Transfermarkt's valuation, "
        "not a transfer fee: "
        "clubs pay more or less than that depending on contract length and negotiation. "
        "Gradient boosting trained on past Premier League windows (1 January and 1 July), from "
        "the last two years of club football, age, position and the player's value history."
        + backtest_caption(metrics)
    )
    source = "your local pipeline run" if version.startswith("local-") else f"data up to {version}"
    st.caption(f"Model and squad: {source}. The app checks for a newer release every hour. "
               + ("" if currency == "EUR" else rates_note))

    squad = squad.rename(columns={"market_value_in_eur": "transfermarkt_value_in_eur"})
    squad = squad[squad["transfermarkt_value_in_eur"] > 0]
    squad["model_value_in_eur"] = predict_values(model, squad)
    squad["diff_pct"] = (
        (squad["model_value_in_eur"] - squad["transfermarkt_value_in_eur"])
        / squad["transfermarkt_value_in_eur"]
        * 100
    )
    squad["has_history"] = squad["prev_value"].notna()

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Look up a player")
        name = st.selectbox("Player", sorted(squad["name"].unique()))
        row = squad[squad["name"] == name].iloc[0]

        st.metric(
            "Model estimate",
            money(row["model_value_in_eur"]),
            delta=f"{row['diff_pct']:+.1f}% vs Transfermarkt",
            delta_color="off",
        )
        st.metric("Current Transfermarkt value", money(row["transfermarkt_value_in_eur"]))
        st.write(
            f"Last 12 months: **{int(row['goals_12m'])}** goals, **{int(row['assists_12m'])}** assists, "
            f"**{int(row['minutes_12m'])}** minutes (**{row['availability_12m']:.0%}** of club minutes), "
            f"age **{row['age']:.1f}**, position **{row['position']}** "
            f"(snapshot {str(row['snapshot_date'])[:10]}, {row['window']} window)"
        )
        if row["has_history"]:
            st.caption(f"Previous market value: {money(row['prev_value'])}")
        else:
            st.warning(
                "No market value from at least six months ago, so the model can't start from "
                "one. For players like this the backtest error is 50 to 90%: treat this "
                "estimate as a rough guess."
            )
        if row["minutes_12m"] < LOW_MINUTES:
            st.caption(
                f"Under {LOW_MINUTES} minutes in the last 12 months (injury or little game time). "
                "The estimate leans on the previous value and the season before."
            )

    with col2:
        st.subheader("Model estimate vs. Transfermarkt value, current squad")
        chart_df = squad[["name", "transfermarkt_value_in_eur", "model_value_in_eur"]].copy()
        chart_df["transfermarkt_value"] = chart_df["transfermarkt_value_in_eur"] * rate
        chart_df["model_value"] = chart_df["model_value_in_eur"].clip(lower=1) * rate

        scatter = (
            alt.Chart(chart_df)
            .mark_circle(size=60, opacity=0.6)
            .encode(
                x=alt.X("transfermarkt_value", scale=alt.Scale(type="log"),
                        title=f"Transfermarkt value ({currency}, log scale)"),
                y=alt.Y("model_value", scale=alt.Scale(type="log"),
                        title=f"Model estimate ({currency}, log scale)"),
                tooltip=[
                    alt.Tooltip("name", title="Player"),
                    alt.Tooltip("transfermarkt_value", title=f"Transfermarkt ({currency})", format=",.0f"),
                    alt.Tooltip("model_value", title=f"Model estimate ({currency})", format=",.0f"),
                ],
            )
        )
        diag_df = pd.DataFrame({"x": [1e5 * rate, 3e8 * rate]})
        diagonal = alt.Chart(diag_df).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x", y="x")
        st.altair_chart(scatter + diagonal, width="stretch")
        st.caption(
            "On the dashed line the model agrees with Transfermarkt. Above it, the player's stats and "
            "value history point to a higher value than Transfermarkt's; below it, to a lower one. "
            "It is not a forecast: in the backtest, these gaps did not predict which way "
            "Transfermarkt moved at its next update."
        )

    st.subheader("Where the model disagrees most with Transfermarkt")
    st.caption(
        f"Players with a value history and a Transfermarkt value of at least "
        f"{money(RANK_MIN_VALUE_EUR)}. Without a history the estimate is too rough to rank, and "
        "below that value a gap of a few hundred thousand shows up as a huge percentage."
    )
    ranked = squad.loc[
        squad["has_history"] & (squad["transfermarkt_value_in_eur"] >= RANK_MIN_VALUE_EUR),
        ["name", "transfermarkt_value_in_eur", "model_value_in_eur", "diff_pct"],
    ].sort_values("diff_pct", ascending=False)
    ranked["transfermarkt_value"] = ranked.pop("transfermarkt_value_in_eur") * rate
    ranked["model_value"] = ranked.pop("model_value_in_eur") * rate
    ranked = ranked[["name", "transfermarkt_value", "model_value", "diff_pct"]]
    ranked_column_config = {
        "name": st.column_config.TextColumn("Player"),
        "transfermarkt_value": st.column_config.NumberColumn("Transfermarkt value", format=f"{symbol} %,d"),
        "model_value": st.column_config.NumberColumn("Model estimate", format=f"{symbol} %,d"),
        "diff_pct": st.column_config.NumberColumn("Difference", format="%+.1f%%"),
    }
    tab1, tab2 = st.tabs(["Model above Transfermarkt", "Model below Transfermarkt"])
    with tab1:
        st.dataframe(ranked.head(15), width="stretch", hide_index=True, column_config=ranked_column_config)
    with tab2:
        st.dataframe(
            ranked.tail(15).sort_values("diff_pct"),
            width="stretch",
            hide_index=True,
            column_config=ranked_column_config,
        )


if __name__ == "__main__":
    main()
