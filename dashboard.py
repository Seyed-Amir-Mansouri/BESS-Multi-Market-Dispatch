"""Explore Spanish auction results and held-out battery performance."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bess_optimizer.market import MADRID

ROOT = Path(__file__).resolve().parent
COLORS = {
    "Perfect foresight": "#94a3b8", "Previous week": "#bd7b38", "Median forecast": "#6278b0",
    "Stochastic": "#167d70", "Stochastic + gas": "#6652bf",
}
MARKETS = ["DA", "IDA1", "IDA2", "IDA3"]


@st.cache_data
def read_csv(path: Path, modified_ns: int) -> pd.DataFrame:
    data = pd.read_csv(path)
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True)
    return data


def local_times(frame: pd.DataFrame) -> pd.Series:
    return frame["delivery_utc"].dt.tz_convert(MADRID).dt.strftime("%H:%M %Z")


def money(value: float) -> str:
    return f"€{value:,.0f}" if value >= 0 else f"−€{-value:,.0f}"


def tail_mean(profits: pd.Series, probability: float = 0.10) -> float:
    ordered = profits.sort_values().reset_index(drop=True)
    size = probability * len(ordered)
    whole = int(size)
    return (ordered.iloc[:whole].sum() + (size - whole) * ordered.iloc[whole]) / size


def chart(figure, *, y: str, height: int = 350, x: str = "") -> None:
    figure.update_layout(
        height=height, margin=dict(l=16, r=20, t=15, b=16), xaxis_title=x, yaxis_title=y,
        legend=dict(title_text="", orientation="h", y=1.08), hovermode="x unified",
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def performance(data: pd.DataFrame, strategy: str) -> None:
    daily = data.groupby(["date", "strategy"], sort=True, as_index=False)["net_eur"].sum()
    chosen = daily.loc[daily["strategy"].eq(strategy), "net_eur"]
    oracle = daily.loc[daily["strategy"].eq("Perfect foresight"), "net_eur"].sum()
    total = chosen.sum()
    metrics = st.columns(4)
    metrics[0].metric("Net trading P&L", money(total))
    metrics[1].metric("Perfect foresight", money(oracle))
    metrics[2].metric("Oracle capture", f"{total / oracle:.1%}" if oracle > 0 else "—")
    metrics[3].metric("Daily P&L CVaR · worst 10%", money(tail_mean(chosen)))

    st.subheader("Cumulative net P&L")
    daily["cumulative_eur"] = daily.groupby("strategy")["net_eur"].cumsum()
    chart(px.line(daily, x="date", y="cumulative_eur", color="strategy", color_discrete_map=COLORS), y="Net P&L (€)")

    st.subheader("Strategy comparison")
    summary = (daily.groupby("strategy", sort=False)["net_eur"].agg(
        net_eur="sum", worst_day_eur="min", cvar_eur=tail_mean,
    ).join(data.groupby("strategy")["exported_mwh"].sum()))
    summary["oracle_capture"] = summary["net_eur"] / oracle if oracle > 0 else None
    st.dataframe(summary, width="stretch", column_config={
        "net_eur": st.column_config.NumberColumn("Net P&L", format="€%.0f"),
        "worst_day_eur": st.column_config.NumberColumn("Worst day", format="€%.0f"),
        "cvar_eur": st.column_config.NumberColumn("Daily CVaR · 10%", format="€%.0f"),
        "exported_mwh": st.column_config.NumberColumn("Discharged MWh", format="%.1f"),
        "oracle_capture": st.column_config.NumberColumn("Oracle capture", format="percent"),
    })
    st.download_button("Download dispatch and P&L", data.to_csv(index=False), "day_ahead_dispatch.csv", "text/csv")


def dispatch_day(data: pd.DataFrame, strategy: str, metadata: dict) -> None:
    rows = data.loc[data["strategy"].eq(strategy)].copy()
    day = st.selectbox("Delivery date", sorted(rows["date"].unique(), reverse=True), key="dispatch_date")
    rows = rows.loc[rows["date"].eq(day)].sort_values("delivery_utc")
    rows["time"] = local_times(rows)
    q10, q50, q90 = ("gas_q10", "gas_q50", "gas_q90") if strategy.endswith("+ gas") else ("q10", "q50", "q90")
    price = go.Figure([
        go.Scatter(x=rows["time"], y=rows[q10], line=dict(width=0), showlegend=False, hoverinfo="skip"),
        go.Scatter(x=rows["time"], y=rows[q90], line=dict(width=0), fill="tonexty",
                   fillcolor="rgba(22,125,112,0.18)", name="10th–90th percentile"),
        go.Scatter(x=rows["time"], y=rows[q50], line=dict(color="#167d70", dash="dash"), name="Median forecast"),
        go.Scatter(x=rows["time"], y=rows["price_eur_mwh"], line=dict(color="#24354a"), name="Clearing price"),
    ])
    price.update_xaxes(type="category", nticks=12)
    chart(price, y="Price (€/MWh)", height=315)
    power = go.Figure([
        go.Bar(x=rows["time"], y=-rows["imported_mwh"] * 60 / rows["duration_minutes"],
               marker_color="#6278b0", name="Charge"),
        go.Bar(x=rows["time"], y=rows["exported_mwh"] * 60 / rows["duration_minutes"],
               marker_color="#167d70", name="Discharge"),
    ])
    power.update_layout(barmode="relative")
    power.update_xaxes(type="category", nticks=12)
    chart(power, y="Grid power (MW)", height=265)
    soc = go.Figure(go.Scatter(x=rows["time"], y=rows["soc_mwh"], line=dict(color="#6652bf"), name="State of charge"))
    soc.update_xaxes(type="category", nticks=12)
    soc.update_yaxes(range=[0, metadata["battery"]["usable_mwh"] * 1.02])
    chart(soc, y="State of charge (MWh)", height=250, x="Madrid local time")


def auction_explorer() -> None:
    paths = sorted((ROOT / "data").glob("omie_*.csv"), key=lambda path: path.stat().st_size, reverse=True)
    if not paths:
        st.info("Download the OMIE archive to explore clearing results.")
        return
    preferred = ROOT / "data" / "omie_2025-10-01_2026-10-31.csv"
    archive = st.selectbox("Auction archive", paths, index=paths.index(preferred) if preferred in paths else 0,
                           format_func=lambda path: path.stem.removeprefix("omie_").replace("_", " to "))
    data = read_csv(archive, archive.stat().st_mtime_ns)
    day = st.selectbox("Delivery date", sorted(data["delivery_date"].unique(), reverse=True), key="market_date")
    rows = data.loc[data["delivery_date"].eq(day)].sort_values("delivery_utc").copy()
    rows["time"] = local_times(rows)
    selected = st.multiselect("Auctions", MARKETS, default=MARKETS)
    rows = rows.loc[rows["market"].isin(selected)]
    statuses = rows.groupby(["market", "status"]).size().unstack(fill_value=0)
    figure = px.line(rows, x="time", y="price_eur_mwh", color="market",
                     color_discrete_sequence=["#24354a", "#167d70", "#6652bf", "#bd7b38"])
    figure.update_xaxes(type="category", nticks=12)
    chart(figure, y="Clearing price (€/MWh)", x="Madrid local time")
    volume = px.line(rows, x="time", y="cleared_buy_mw", color="market",
                     color_discrete_sequence=["#24354a", "#167d70", "#6652bf", "#bd7b38"])
    volume.update_xaxes(type="category", nticks=12)
    chart(volume, y="Spanish cleared purchases (MW)", x="Madrid local time")
    st.dataframe(statuses, width="stretch")


def main() -> None:
    st.set_page_config(page_title="BESS Optimizer | Spain", page_icon="⚡", layout="wide")
    st.title("BESS Optimizer")
    st.caption("Mainland Spain · Auction data and battery dispatch")
    results_tab, dispatch_tab, markets_tab, settings_tab = st.tabs(
        ["Performance", "Dispatch", "Auction explorer", "Run details"]
    )
    options = sorted((ROOT / "runs").glob("*/run.json"))
    if not options:
        results_tab.info("Run the day-ahead backtest to see battery performance.")
    else:
        with st.sidebar:
            selected = st.selectbox("Backtest", options, key="backtest",
                                    format_func=lambda path: path.parent.name.replace("_", " "))
            strategy = st.selectbox("Strategy", ["Median forecast", "Stochastic", "Stochastic + gas",
                                                 "Previous week", "Perfect foresight"], key="strategy")
        metadata = json.loads(selected.read_text(encoding="utf-8"))
        dispatch_path = selected.parent / "dispatch.csv"
        data = read_csv(dispatch_path, dispatch_path.stat().st_mtime_ns)
        with results_tab:
            st.caption(f"Day-ahead backtest · {metadata['test_start']} to {metadata['test_end']} · "
                       f"{metadata['battery']['export_mw']:g} MW / {metadata['battery']['usable_mwh']:g} MWh")
            st.caption("Price-taker replay. P&L includes modeled wear and configured fees. "
                       "Asset-specific taxes and settlement charges still need validation.")
            performance(data, strategy)
        with dispatch_tab:
            dispatch_day(data, strategy, metadata)
        with settings_tab:
            st.subheader("Forecast scores")
            scores = pd.DataFrame.from_dict(metadata["forecast_scores"], orient="index").rename(index={
                "without_gas": "Without gas", "with_gas": "With gas",
            })
            st.dataframe(scores, width="stretch", column_config={
                "pinball_eur_mwh": st.column_config.NumberColumn("Mean pinball loss (€/MWh)", format="%.2f"),
                "median_mae_eur_mwh": st.column_config.NumberColumn("Median forecast MAE (€/MWh)", format="%.2f"),
                "q10_q90_coverage": st.column_config.NumberColumn("80% interval coverage", format="percent"),
            })
            st.subheader("Battery and costs")
            st.json({key: metadata[key] for key in ("battery", "costs", "solver", "scenarios", "risk_weight",
                                                    "forecast_mode") if key in metadata})
            st.caption("Day-ahead price-taker benchmark. Trade costs are user inputs. "
                       "State of charge returns to the initial level at the end of each delivery day.")
    with markets_tab:
        auction_explorer()


main()
