"""Streamlit dashboard: streamlit run app.py"""
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from features import predict_values  # noqa: E402

SQUAD_PATH = Path(__file__).resolve().parent / "data" / "processed" / "current_squad.csv"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "value_model.joblib"

# Published monthly by .github/workflows/monthly-model.yml
RELEASE_URL = "https://github.com/ghrodrigues0/transfer-value-predictor/releases/download/model-latest"

st.set_page_config(page_title="PL Transfer Value Predictor", layout="wide")


def fetch_if_missing(path: Path) -> Path:
    """Local files win (your own pipeline run); otherwise download from the release."""
    if not path.exists():
        response = requests.get(f"{RELEASE_URL}/{path.name}", timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    return path


@st.cache_data
def load_data():
    return pd.read_csv(fetch_if_missing(SQUAD_PATH))


@st.cache_resource
def load_model():
    return joblib.load(fetch_if_missing(MODEL_PATH))


def main():
    st.title("Premier League Transfer Value Predictor")
    st.caption(
        "Gradient boosting trained on historical Premier League snapshots (1 January and "
        "1 July, the opening of each transfer window). "
        "Features: the last 12 months of club football (per-90 rates, share of club minutes "
        "played, days since last match), the 12 months before that, age, position and the "
        "player's previous market value. An injured player keeps his history instead of "
        "being judged on a few minutes."
    )

    try:
        squad = load_data()
        model = load_model()
    except (FileNotFoundError, requests.RequestException):
        st.error(
            "No data/model found locally or in the GitHub release. Run these first, in order:\n\n"
            "```\npython src/download_data.py\n"
            "python src/build_dataset.py\n"
            "python src/build_current_squad.py\n"
            "python src/train_model.py\n```"
        )
        st.stop()

    st.caption(
        f"Data snapshot: {str(squad['snapshot_date'].iloc[0])[:10]}. The source "
        "(transfermarkt-datasets) has not been updated since July 2026."
    )

    squad = squad.rename(columns={"market_value_in_eur": "actual_value_in_eur"})
    squad = squad[squad["actual_value_in_eur"] > 0]
    squad["predicted_value_in_eur"] = predict_values(model, squad)
    squad["diff_pct"] = (
        (squad["predicted_value_in_eur"] - squad["actual_value_in_eur"])
        / squad["actual_value_in_eur"]
        * 100
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Look up a player")
        name = st.selectbox("Player", sorted(squad["name"].unique()))
        row = squad[squad["name"] == name].iloc[0]

        st.metric("Predicted value", f"€{row['predicted_value_in_eur']:,.0f}")
        st.metric(
            "Actual value",
            f"€{row['actual_value_in_eur']:,.0f}",
            delta=f"{row['diff_pct']:+.1f}%",
            delta_color="inverse",
        )
        st.write(
            f"Last 12 months: **{int(row['goals_12m'])}** goals, **{int(row['assists_12m'])}** assists, "
            f"**{int(row['minutes_12m'])}** minutes (**{row['availability_12m']:.0%}** of club minutes), "
            f"age **{row['age']:.1f}**, position **{row['position']}** "
            f"(snapshot {str(row['snapshot_date'])[:10]}, {row['window']} window)"
        )
        if pd.notna(row["prev_value"]):
            st.caption(f"Previous market value: €{row['prev_value']:,.0f}")
        if row["minutes_12m"] < 900:
            st.caption(
                "Under 900 minutes in the last 12 months (injury or little game time). "
                "The prediction leans on his previous value and the season before."
            )

    with col2:
        st.subheader("Predicted vs. actual value, current squad")
        chart_df = squad.copy()
        chart_df["predicted_value_in_eur"] = chart_df["predicted_value_in_eur"].clip(lower=1)

        scatter = (
            alt.Chart(chart_df)
            .mark_circle(size=60, opacity=0.6)
            .encode(
                x=alt.X("actual_value_in_eur", scale=alt.Scale(type="log"), title="Actual value (EUR, log scale)"),
                y=alt.Y("predicted_value_in_eur", scale=alt.Scale(type="log"), title="Predicted value (EUR, log scale)"),
                tooltip=[
                    alt.Tooltip("name", title="Player"),
                    alt.Tooltip("actual_value_in_eur", title="Actual value (EUR)", format=",.0f"),
                    alt.Tooltip("predicted_value_in_eur", title="Predicted value (EUR)", format=",.0f"),
                ],
            )
        )
        diag_df = pd.DataFrame({"x": [1e5, 3e8]})
        diagonal = alt.Chart(diag_df).mark_line(color="gray", strokeDash=[4, 4]).encode(x="x", y="x")
        st.altair_chart(scatter + diagonal, width="stretch")
        st.caption("Points on the dashed line match the market exactly. Above it, the model thinks the player is undervalued.")

    st.subheader("Most undervalued and overvalued, per the model")
    ranked = squad[["name", "actual_value_in_eur", "predicted_value_in_eur", "diff_pct"]].sort_values(
        "diff_pct", ascending=False
    )
    ranked_column_config = {
        "name": st.column_config.TextColumn("Player"),
        "actual_value_in_eur": st.column_config.NumberColumn("Actual value", format="€ %,d"),
        "predicted_value_in_eur": st.column_config.NumberColumn("Predicted value", format="€ %,d"),
        "diff_pct": st.column_config.NumberColumn("Difference", format="%+.1f%%"),
    }
    tab1, tab2 = st.tabs(["Most undervalued", "Most overvalued"])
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
