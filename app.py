"""
Streamlit dashboard for the Premier League transfer value predictor.

Run with:
    streamlit run app.py

Needs data/processed/current_squad.csv and models/linear_regression.joblib
already built (see README).
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"

FEATURE_COLUMNS = ["goals", "assists", "minutes_played", "matches_played", "age_at_season_end", "position"]

st.set_page_config(page_title="PL Transfer Value Predictor", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_DIR / "processed" / "current_squad.csv")


@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "linear_regression.joblib")


def predict_values(model, df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.expm1(model.predict(df[FEATURE_COLUMNS])), index=df.index)


def main():
    st.title("Premier League Transfer Value Predictor")
    st.caption(
        "Linear regression on goals, assists, minutes played, age and position, trained on "
        "historical Premier League player-seasons. For players who just arrived from another "
        "league, stats come from wherever they played most recently."
    )

    try:
        squad = load_data()
        model = load_model()
    except FileNotFoundError:
        st.error(
            "No data/model found yet. Run these first, in order:\n\n"
            "```\npython src/download_data.py\n"
            "python src/build_dataset.py\n"
            "python src/build_current_squad.py\n"
            "python src/train_model.py\n```"
        )
        st.stop()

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
            f"**{int(row['goals'])}** goals, **{int(row['assists'])}** assists, "
            f"**{int(row['minutes_played'])}** minutes, age **{row['age_at_season_end']:.1f}**, "
            f"position **{row['position']}** (stats season: {int(row['season'])})"
        )
        if row["stats_source"] == "other_competitions":
            st.caption(
                "Few or no Premier League appearances yet, so these stats are from his most "
                "recent season elsewhere (previous league, cups, Europe or national team)."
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
