"""Explore Spanish auction results and held-out battery performance."""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bess_optimizer.auction_stack import STACK_LABELS
from bess_optimizer.continuous import CONTINUOUS
from bess_optimizer.day_ahead_horizon import (
    ALIGNED_CARRY, CARRY as TWO_DAY_PLAN, CASH_LIMITED_CARRY, GUARDED_CARRY, RECOURSE_CARRY, RESET as DAILY_RESET,
    RESERVE_CARRY, SCENARIO_CARRY, TIMED_CARRY,
)
from bess_optimizer.day_ahead_study import BASELINE as DAY_AHEAD_CURRENT, REFERENCE as DAY_AHEAD_PERFECT
from bess_optimizer.day_ahead_study import BLEND as DAY_AHEAD_SHAPE
from bess_optimizer.five_market_benchmark import daily_gap_attribution
from bess_optimizer.gap_study import COORDINATED as COORDINATED_ORACLE, CURRENT as GAP_CURRENT, IDEAL as GAP_IDEAL
from bess_optimizer.ida1 import BASELINE, RECOVERY, REPLAY
from bess_optimizer.market import MADRID
from bess_optimizer.market_inputs import parse_csv_source, read_source
from bess_optimizer.rolling_continuous import ADAPTIVE, ANCHOR, CALIBRATED, RECENT
from bess_optimizer.wear_sensitivity import REOPTIMIZED, REFERENCE as WEAR_REFERENCE, REPRICED

ROOT = Path(os.environ.get("BESS_WORKSPACE", Path(__file__).resolve().parents[1])).expanduser().resolve()
COLORS = {
    "Perfect foresight": "#94a3b8", "Previous week": "#bd7b38", "Median forecast": "#6278b0",
    "Stochastic": "#167d70", "Stochastic + gas": "#6652bf",
    BASELINE: "#6278b0", REPLAY: "#bd7b38", RECOVERY: "#167d70",
    STACK_LABELS[1]: "#6652bf", STACK_LABELS[2]: "#167d70", CONTINUOUS: "#315e43",
    ANCHOR: "#bd7b38", RECENT: "#6652bf", CALIBRATED: "#167d70", ADAPTIVE: "#315e43",
}
MARKETS = ["DA", "IDA1", "IDA2", "IDA3"]


@st.cache_data
def read_csv(path: Path, modified_ns: int, expected_sha256: str | None = None) -> pd.DataFrame:
    if expected_sha256 is None:
        data = pd.read_csv(path)
    else:
        content, fingerprint = read_source(path)
        if fingerprint != expected_sha256:
            raise ValueError("The settlement ledger differs from the file recorded in this audit")
        data = parse_csv_source(content, path)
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


def performance(data: pd.DataFrame, strategy: str, intraday: bool, stack=None, benchmarks=None, *, rolling=False) -> None:
    daily = data.groupby(["date", "strategy"], sort=True, as_index=False)["net_eur"].sum()
    chosen = daily.loc[daily["strategy"].eq(strategy), "net_eur"]
    reference_name = BASELINE if intraday else "Perfect foresight"
    if rolling:
        reference_name = STACK_LABELS[-1]
    reference_label = "auctions only" if rolling else "day-ahead only"
    reference = daily.loc[daily["strategy"].eq(reference_name), "net_eur"]
    reference_total = reference.sum()
    total = chosen.sum()
    metrics = st.columns(4)
    metrics[0].metric("Net trading P&L", money(total))
    metrics[1].metric(reference_name, money(reference_total))
    if intraday:
        metrics[2].metric(f"Change vs {reference_label}", money(total - reference_total),
                          f"{(total - reference_total) / reference_total:+.2%}" if reference_total > 0 else None)
    else:
        metrics[2].metric("Oracle capture", f"{total / reference_total:.1%}" if reference_total > 0 else "—")
    metrics[3].metric("Daily P&L CVaR · worst 10%", money(tail_mean(chosen)))

    st.subheader("Cumulative net P&L")
    daily["cumulative_eur"] = daily.groupby("strategy")["net_eur"].cumsum()
    chart(px.line(daily, x="date", y="cumulative_eur", color="strategy", color_discrete_map=COLORS), y="Net P&L (€)")

    st.subheader("Strategy comparison")
    summary = (daily.groupby("strategy", sort=False)["net_eur"].agg(
        net_eur="sum", worst_day_eur="min", cvar_eur=tail_mean,
    ).join(data.groupby("strategy")["exported_mwh"].sum()))
    if intraday:
        summary["change_eur"] = summary["net_eur"] - reference_total
        summary["imbalance_eur"] = data.groupby("strategy")["imbalance_eur"].sum()
        comparison = daily.pivot(index="date", columns="strategy", values="net_eur")
        policy = next(name for name in (strategy, *(stack or [RECOVERY, REPLAY]))
                      if name != reference_name and name in comparison)
        change = comparison[policy] - comparison[reference_name]
    else:
        summary["oracle_capture"] = summary["net_eur"] / reference_total if reference_total > 0 else None
    st.dataframe(summary, width="stretch", column_config={
        "net_eur": st.column_config.NumberColumn("Net P&L", format="€%.0f"),
        "worst_day_eur": st.column_config.NumberColumn("Worst day", format="€%.0f"),
        "cvar_eur": st.column_config.NumberColumn("Daily CVaR · 10%", format="€%.0f"),
        "exported_mwh": st.column_config.NumberColumn("Discharged MWh", format="%.1f"),
        "oracle_capture": st.column_config.NumberColumn("Oracle capture", format="percent"),
        "change_eur": st.column_config.NumberColumn(f"Change vs {reference_label}", format="€%.0f"),
        "imbalance_eur": st.column_config.NumberColumn("Imbalance cash flow", format="€%.0f"),
    })
    if intraday:
        st.subheader(f"Daily effect · {policy}")
        st.caption(f"Profit rose on {int(change.gt(0.01).sum())} days and fell on "
                   f"{int(change.lt(-0.01).sum())} days. Worst daily change {money(change.min())}.")
        changes = change.rename("change_eur").reset_index()
        changes["outcome"] = changes["change_eur"].ge(0).map({True: "Gain", False: "Loss"})
        figure = px.bar(changes, x="date", y="change_eur", color="outcome",
                        color_discrete_map={"Gain": "#167d70", "Loss": "#a4454d"})
        chart(figure, y=f"Change vs {reference_label} (€)", height=280)
    if stack:
        day_ahead_oracle = benchmarks.get("day_ahead_oracle_eur")
        auction_oracle = benchmarks.get("auction_oracle_eur")
        if day_ahead_oracle and day_ahead_oracle > 0:
            st.caption(f"Day-ahead perfect foresight {money(day_ahead_oracle)} · "
                       f"Day-ahead policy captured {reference_total / day_ahead_oracle:.1%} · "
                       "Benchmarked with the same import charges and wear.")
        if auction_oracle and auction_oracle > 0:
            all_auctions = daily.loc[daily["strategy"].eq(STACK_LABELS[-1]), "net_eur"].sum()
            st.caption(f"All-auction hindsight benchmark {money(auction_oracle)} · "
                       f"Replay earned {all_auctions / auction_oracle:.1%} of that benchmark.")
    markets = ("ida1", "ida2", "ida3", "continuous")
    breakdown = ["da_trade_eur", *(f"{key}_trade_eur" for key in markets),
                 *(f"{key}_fee_eur" for key in markets), "imbalance_eur", "grid_charge_eur",
                 "energy_tax_eur", "final_import_fee_eur", "wear_eur"]
    columns = [key for key in breakdown if key in data and data[key].notna().any()]
    if columns:
        st.subheader("Trading and settlement breakdown" if intraday else "Operating costs")
        totals = data.groupby("strategy")[columns].sum(min_count=1).T
        totals.index = totals.index.str.removesuffix("_eur").str.replace("_", " ").str.title()
        st.dataframe(totals, width="stretch", column_config={
            strategy_name: st.column_config.NumberColumn(format="€%.2f") for strategy_name in totals
        })
    st.download_button("Download dispatch and P&L", data.to_csv(index=False), "auction_dispatch.csv", "text/csv")


def dispatch_day(data: pd.DataFrame, strategy: str, metadata: dict, orders=None) -> None:
    rows = data.loc[data["strategy"].eq(strategy)].copy()
    day = st.selectbox("Delivery date", sorted(rows["date"].unique(), reverse=True), key="dispatch_date")
    rows = rows.loc[rows["date"].eq(day)].sort_values("delivery_utc")
    rows["time"] = local_times(rows)
    q10, q50, q90 = ("gas_q10", "gas_q50", "gas_q90") if strategy.endswith("+ gas") else ("q10", "q50", "q90")
    intraday = strategy in (REPLAY, RECOVERY)
    stack = metadata.get("auction_stack")
    intraday = intraday and not stack
    actual = "price_eur_mwh"
    if intraday:
        q10, q50, q90 = "ida1_q10", "ida1_q50", "ida1_q90"
        actual = "ida1_price_eur_mwh"
        st.caption(f"IDA1 · {rows['bid_status'].iloc[0]}")
    price = go.Figure([
        go.Scatter(x=rows["time"], y=rows[q10], line=dict(width=0), showlegend=False, hoverinfo="skip"),
        go.Scatter(x=rows["time"], y=rows[q90], line=dict(width=0), fill="tonexty",
                   fillcolor="rgba(22,125,112,0.18)", name="10th–90th percentile"),
        go.Scatter(x=rows["time"], y=rows[q50], line=dict(color="#167d70", dash="dash"), name="Median forecast"),
        go.Scatter(x=rows["time"], y=rows[actual], line=dict(color="#24354a"), name="Clearing price"),
    ])
    if intraday:
        price.add_scatter(x=rows["time"], y=rows["ida1_limit_eur_mwh"], mode="markers",
                          marker=dict(color="#bd7b38", size=5), name="IDA1 bid limit")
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
    if intraday:
        st.subheader("IDA1 bids and settlement")
        st.caption("Positive quantities are sales or net exports. Negative quantities are purchases or net imports.")
        st.dataframe(rows[[
            "time", "ida1_status", "ida1_bid_mw", "ida1_limit_eur_mwh", "ida1_filled_mwh",
            "scheduled_mwh", "deviation_mwh", "ida1_trade_eur", "ida1_fee_eur", "final_import_fee_eur",
            "imbalance_eur", "net_eur",
        ]], width="stretch", hide_index=True, column_config={
            "time": "Delivery time", "ida1_status": "Auction status", "ida1_bid_mw": "Bid (MW)",
            "ida1_limit_eur_mwh": "Bid limit (€/MWh)", "ida1_filled_mwh": "Fill (MWh)",
            "scheduled_mwh": "Scheduled net export (MWh)", "deviation_mwh": "Imbalance (MWh)",
            "ida1_trade_eur": "IDA1 trade (€)", "ida1_fee_eur": "IDA1 trading fee (€)",
            "final_import_fee_eur": "Scheduled import fee (€)", "imbalance_eur": "Imbalance cash flow (€)",
            "net_eur": "Net P&L (€)",
        })
    if stack and strategy != BASELINE:
        available = [key for key in ("ida1", "ida2", "ida3", "continuous")
                     if f"{key}_bid_mw" in rows and rows[f"{key}_bid_mw"].notna().any()]
        if available:
            market = st.selectbox("Trading stage", available, format_func=str.upper)
            if market == "continuous" and orders is not None:
                detail = orders.loc[orders["strategy"].eq(strategy) & orders["delivery_utc"].isin(rows["delivery_utc"])]
                st.dataframe(detail.drop(columns="strategy"), hide_index=True, width="stretch", column_config={
                    "delivery_utc": "Delivery (UTC)", "decision_utc": "Submitted (UTC)", "expiry_utc": "Expiry (UTC)",
                    "last_observation_utc": "Latest price input (UTC)", "forecast_eur_mwh": "Price estimate (€/MWh)",
                    "bid_mw": "Order (MW)", "limit_eur_mwh": "Limit (€/MWh)", "filled_mwh": "Simulated fill (MWh)",
                    "trade_eur": "Trade cash flow (€)", "fee_eur": "Trading fee (€)",
                })
                return
            status = f"{market}_status"
            if status in rows:
                st.caption(f"{market.upper()} · {rows[status].iloc[0]}")
            columns = ["time", *(f"{market}_{key}" for key in
                                 ("price_eur_mwh", "bid_mw", "limit_eur_mwh", "filled_mwh", "trade_eur", "fee_eur")
                                 if f"{market}_{key}" in rows), "deviation_mwh", "imbalance_eur", "net_eur"]
            st.dataframe(rows[columns], hide_index=True, width="stretch")


def select_report(filename, ledger, label, preferred):
    paths = sorted(path for path in (ROOT / "runs").glob(f"*/{filename}") if path.with_name(ledger).is_file())
    if len(paths) < 2:
        return paths[0] if paths else None
    initial = next((i for i, path in enumerate(paths) if path.parent.name == preferred), 0)
    return st.selectbox(label, paths, index=initial, format_func=lambda path: path.parent.name)


def balancing_forecasts() -> None:
    path = select_report("screen.json", "intervals.csv", "Balancing forecast", "balancing_november")
    if path is None:
        st.info("Run the ESIOS balancing forecast to see public market prices and physical reserve headroom.")
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    st.caption(f"{report['test_start']} to {report['test_end']} · Public system-level data and 15-minute physical reserve headroom")
    st.caption("Awards and revenues depend on the asset’s qualification, bids and actual activations.")
    indicators = list(report["series"])
    name = st.selectbox("Series", indicators, format_func=lambda value: value.replace("_", " ").upper())
    interval_path = path.with_name("intervals.csv")
    data = read_csv(interval_path, interval_path.stat().st_mtime_ns)
    scores = pd.DataFrame.from_dict(report["forecast_scores"], orient="index")
    st.dataframe(scores, width="stretch", column_config={
        "observations": st.column_config.NumberColumn("Observed intervals", format="%d"),
        "expected_intervals": st.column_config.NumberColumn("Total intervals", format="%d"),
        "median_mae": st.column_config.NumberColumn("Median forecast MAE", format="%.2f"),
        "pinball": st.column_config.NumberColumn("Mean pinball loss", format="%.2f"),
        "q10_q90_coverage": st.column_config.NumberColumn("80% forecast interval coverage", format="percent"),
    })
    if name.endswith("_price"):
        unit = "€/MW per interval" if "_reserve_" in name else "€/MWh"
    else:
        unit = "MWh" if name.endswith("_mwh") else "MW"
    figure = go.Figure([
        go.Scatter(x=data["delivery_utc"], y=data[f"{name}_q10"], line=dict(width=0),
                   showlegend=False, hoverinfo="skip"),
        go.Scatter(x=data["delivery_utc"], y=data[f"{name}_q90"], line=dict(width=0), fill="tonexty",
                   fillcolor="rgba(22,125,112,0.18)", name="10th–90th percentile"),
    ])
    for column, legend in ((f"{name}_q50", "Median forecast"), (name, "Published value")):
        figure.add_scatter(x=data["delivery_utc"], y=data[column], mode="lines", name=legend)
    chart(figure, y=unit)
    chart(px.line(data.rename(columns={"reserve_up_mw": "Upward", "reserve_down_mw": "Downward"}),
                  x="delivery_utc", y=["Upward", "Downward"]), y="Available power (MW)")


def balancing_screen() -> None:
    balancing_forecasts()
    reserve_portfolio()
    reserve_trading_replay()
    historical_afrr_awards()
    combined_reserve_replay()
    afrr_energy_offer_study()
    joint_reserve_hindsight()
    reserve_planning_study()
    charge_feedback_study()


def reserve_portfolio() -> None:
    path = select_report("reserve_screen.json", "reserve_intervals.csv", "Reserve offer run", "reserve_november")
    if path is None:
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    st.subheader("Reserve through consecutive activations")
    duration = st.selectbox("Full activation duration", list(report["capacity"]),
                            format_func=lambda minutes: f"{minutes} minutes")
    summary = report["capacity"][duration]
    upward, downward = st.columns(2)
    upward.metric("Average upward offer", f"{summary['reserve_up_mw']:.1f} MW")
    downward.metric("Average downward offer", f"{summary['reserve_down_mw']:.1f} MW")
    st.caption(f"{report['first']} to {report['last']} · {summary['days']} verified energy schedules · "
               f"{report['terminal_margin_mwh']:g} MWh end-of-day charge margin. "
               "Each test applies one activation burst while following the existing energy schedule.")
    intervals = path.with_name("reserve_intervals.csv")
    data = read_csv(intervals, intervals.stat().st_mtime_ns)
    data = data.loc[data["duration_minutes"].eq(int(duration))].rename(columns={
        "reserve_up_mw": "Upward", "reserve_down_mw": "Downward",
    })
    chart(px.line(data, x="delivery_utc", y=["Upward", "Downward"]), y="Joint reserve offers (MW)")


def reserve_trading_replay() -> None:
    path = select_report("reserve_replay.json", "reserve_replay_daily.csv", "Reserve replay", "reserve_replay_november")
    if path is None:
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    st.subheader("Energy trades with reserve commitments")
    award_basis = ("The replay estimates capacity awards from public auction curves." if "curve_award_replay" in report else
                   "The replay treats the modeled offers as awards.")
    st.caption(f"{report['days']} delivery days · {report['activation_minutes']} minute activation stress · "
               f"{report['recovery_quarters'] * 15} minutes kept free for charge recovery. "
               f"{award_basis} Actual capacity and activation payments require unit records.")
    profit, risk, recovery = st.columns(3)
    change = report["energy_eur"] - report["control_energy_eur"]
    profit.metric("Energy profit with reserve protection", money(report["energy_eur"]), f"{change:+,.2f} € vs control")
    risk.metric("Days at risk without protection", f"{report['unprotected_days_at_risk']} of {report['days']}")
    recovery.metric("Worst charge recovery cost", money(report["worst_recovery_eur"]))
    daily = pd.read_csv(path.with_name("reserve_replay_daily.csv")).rename(columns={
        "energy_eur": "Energy trades with reserve protection", "control_energy_eur": "Energy trades without reserve protection",
    })
    chart(px.line(daily, x="date", y=["Energy trades with reserve protection", "Energy trades without reserve protection"]),
          y="Daily energy profit (€)")
    scenario = report.get("capacity_scenario")
    if scenario and scenario["matched_days"]:
        st.subheader("Capacity payment sensitivity")
        receipts, required, margin = st.columns(3)
        receipts.metric("If all modeled awards clear", money(scenario["all_awards_capacity_eur"]))
        required.metric("Capacity receipts needed", money(scenario["required_capacity_eur_under_stress"]))
        margin.metric("Modeled margin after stress", money(scenario["modeled_margin_eur_under_stress"]))
        st.caption(f"{scenario['matched_days']} days with complete public reserve prices. The test uses the most costly modeled "
                   "activation each day and assumes zero activation payment.")


def historical_afrr_awards() -> None:
    runs = ROOT / "runs"
    available = {}
    for month, durations in {"August": (60, 30, 15), "November": (15,)}.items():
        paths = {}
        for duration in durations:
            suffix = "" if duration == 60 else f"_{duration}m"
            path = runs / f"reserve_replay_{month.lower()}{suffix}" / "reserve_replay.json"
            if path.exists():
                paths[duration] = path
        if paths:
            available[month] = paths
    if not available:
        return
    st.subheader("Reserve awards against historical bids")
    month = st.selectbox("Balancing study month", available)
    paths = available[month]
    minutes = st.selectbox("Reserve sizing assumption", paths, format_func=lambda value: f"{value}-minute full call")
    path = paths[minutes]
    report = json.loads(path.read_text(encoding="utf-8"))
    awards = report.get("curve_award_replay")
    if not awards:
        return
    offer, receipts, margin = st.columns(3)
    fraction = awards["awarded_mw_intervals"] / awards["offered_mw_intervals"] if awards["offered_mw_intervals"] > 0 else 0.
    offer.metric("Share of modeled offers awarded", f"{fraction:.1%}")
    receipts.metric("Modeled capacity receipts", money(awards["simulated_capacity_eur"]))
    margin.metric("Margin after single-call stress", money(awards["modeled_margin_eur_under_stress"]))
    st.caption(f"{report['first']} to {report['last']} · {report['days']} days with a verified clear for each simulated bid. Reserve bids use the forecast price. "
               "The single-call stress test assumes zero activation payment.")

    activation = report.get("activation_replay")
    if not activation:
        return
    st.subheader("Repeated balancing calls")
    reliability, same_day, stress = st.columns(3)
    reliability.metric("Cases fully delivered", f"{activation['cases'] - activation['failed_cases']} / {activation['cases']}")
    observed = activation["matched_profile_margin_eur"]
    floor = activation["worst_case_by_delivery_day_margin_eur"]
    same_day.metric("Margin using same-day patterns", money(observed) if observed is not None else "—",
                    help=f"Uses {len(activation['matched_profile_days'])} delivery days with same-day activation data.")
    stress.metric("Margin under worst tested paths", money(floor) if floor is not None else "—",
                  help="The sum of each delivery day's lowest simulated margin. Available when all tested requests and recovery targets were met.")
    if activation["failed_cases"]:
        st.warning(f"{activation['days_with_failed_paths']} delivery days had a path with missed energy or incomplete recovery. "
                   f"Largest missed call volume was {activation['worst_missed_mwh']:.2f} MWh per day.")
    st.caption(f"{activation['profile_days']} daily profiles from {activation['profile_source']} applied after bidding. "
               "Margins are relative to energy trading alone "
               "and include modeled capacity, activation, charge recovery, wear, and variable charges. "
               "Actual unit instructions, metering, and penalties require site records.")
    cases = path.with_name("activation_replay_cases.csv")
    if cases.exists():
        st.download_button("Download activation cases", cases.read_bytes(), file_name=cases.name, mime="text/csv")


def combined_reserve_replay() -> None:
    studies = {"Calibrated continuous prices": "combined_calibrated_reserve_august",
               "Prices estimated from recent trades": "combined_reserve_august"}
    reports = {}
    for label, folder in studies.items():
        path = ROOT / "runs" / folder / "reserve_replay.json"
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("continuous_replay"):
                reports[label] = report
    if not reports:
        return
    st.subheader("Balancing and continuous trading together")
    label = st.selectbox("Continuous prices in the balancing study", reports) if len(reports) > 1 else next(iter(reports))
    report = reports[label]
    continuous = report["continuous_replay"]
    activation = report.get("activation_replay", {})
    energy_only, protected, reserve = st.columns(3)
    energy_only.metric("Continuous gain with energy only", f"€{continuous['energy_only_increment_eur']:,.2f}")
    protected.metric("Continuous gain with reserve", f"€{continuous['energy_and_reserve_increment_eur']:,.2f}")
    margin = activation.get("matched_profile_margin_eur")
    reserve.metric("Added margin from balancing", money(margin) if margin is not None else "—")
    st.caption(f"{report['days']} delivery days with historical trades and matching public reserve clears wherever the battery bid. "
               f"Balancing margin uses {len(activation.get('matched_profile_days', []))} days with same-day activation profiles and proxy payments.")
    hindsight = report.get("fixed_award_hindsight")
    if hindsight:
        replay, ceiling, opportunity = st.columns(3)
        replay.metric("Combined modeled profit", money(hindsight["replay_eur"]))
        ceiling.metric("Same-award hindsight ceiling", money(hindsight["upper_eur"]))
        low, high = hindsight.get("gap_lower_fraction"), hindsight["gap_upper_fraction"]
        gap = f"{low:.1%}–{high:.1%}" if low is not None and high is not None and abs(high - low) >= .0005 else (
            f"{high:.1%}" if high is not None else "—")
        opportunity.metric("Gap with the same aFRR awards" if low is not None else "Gap to ceiling", gap)
        st.caption("Hindsight starts from the same day-ahead and IDA1 positions and reserve awards. It knows later fills and activations, "
                   "and can place fractional lots. The ceiling applies to the same delivery days with a fully delivered activation profile.")


def afrr_energy_offer_study() -> None:
    reports = {}
    for path in (ROOT / "runs").glob("*/reserve_replay.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        if "energy_offer_sensitivity" not in run:
            continue
        window = run["first"], run["last"], run["energy_offer_sensitivity"]["profile_source"]
        previous = reports.get(window)
        report_fields = ("energy_price_hindsight", "rolling_energy_offers")
        if previous is None or tuple(key in run for key in report_fields) > tuple(key in previous[1] for key in report_fields):
            reports[window] = path, run
    if not reports:
        return
    st.subheader("aFRR backup energy offers")
    selected = st.selectbox("Backup energy test dates", sorted(reports, reverse=True), format_func=lambda d: f"{d[0]} to {d[1]}")
    path, run = reports[selected]
    study = run["energy_offer_sensitivity"]
    cash_range = study["paired_cash_change_eur"]
    cash = "—"
    if cash_range is not None:
        low, high = cash_range
        cash = money(low) if abs(high - low) < .01 else f"{money(low)} to {money(high)}"
    change, deliveries, days = st.columns(3)
    change.metric("Estimated change in activation and recovery cash", cash)
    deliveries.metric("Full delivery and charge recovery", f"{study['fully_delivered_cases']} / {study['cases']}")
    days.metric("Matched delivery days", study["matched_days"])
    st.caption("Backup offers cover the simulated reserve awards. They use the known energy schedule and an earlier forecast "
               "of charge recovery prices. Historical average prices approximate which offers would be called. The "
               "estimate uses simulated activation and recovery at the same capacity awards.")
    offers = path.with_name("afrr_energy_offers.csv")
    if offers.exists():
        st.download_button("Download backup energy offers", offers.read_bytes(), file_name=offers.name, mime="text/csv")
    rolling = run.get("rolling_energy_offers")
    if rolling:
        cash = rolling["paired_cash_change_eur"]
        change, deliveries, updates = st.columns(3)
        change.metric("Cash change with rolling prices", "—" if cash is None else (
            money(cash[0]) if abs(cash[1] - cash[0]) < .01 else f"{money(cash[0])} to {money(cash[1])}"))
        deliveries.metric("Rolling cases fully delivered", f"{rolling['fully_delivered_cases']} / {rolling['cases']}")
        updates.metric("Quote decisions with a price change", rolling["changed_quote_cases"])
        worst = rolling.get("worst_day_profit_eur")
        if worst:
            st.caption(f"Lowest daily profit was {money(worst['backup'])} with backup prices and "
                       f"{money(worst['rolling'])} with rolling prices on the matched days.")
        st.caption("Rolling prices use confirmed energy trades and simulated charge before each bid closes. Both policies "
                   "use the same reserve awards and energy trades.")
        ledger = path.with_name("afrr_energy_updates.csv")
        if ledger.exists():
            st.download_button("Download rolling energy quotes", ledger.read_bytes(), file_name=ledger.name, mime="text/csv")
        delivery = path.with_name("afrr_energy_rolling_intervals.csv")
        if delivery.exists():
            st.download_button("Download rolling delivery trace", delivery.read_bytes(), file_name=delivery.name, mime="text/csv")
    hindsight = run.get("energy_price_hindsight")
    if hindsight:
        income = hindsight["profit_eur_ranges"]
        extra = income["opportunity_eur"]
        rolling_profit, reference, upside = st.columns(3)
        rolling_profit.metric("Rolling strategy on hindsight dates", money(income["rolling_profit_eur"][0]))
        reference.metric("Best profit from choosing aFRR prices", money(income["hindsight_profit_eur"][0]))
        upside.metric("Additional profit from bid prices", money(extra[0]) if abs(extra[1] - extra[0]) < .01 else (
            f"{money(extra[0])} to {money(extra[1])}"))
        st.caption(f"{len(hindsight['matched_days'])} matched days. Hindsight changes only aFRR energy bid prices. "
                   "Both strategies use the same capacity awards, energy trades, recovery rule and historical activation proxy.")


def joint_reserve_hindsight() -> None:
    reports = {}
    for path in (ROOT / "runs").glob("*/reserve_replay.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        joint = run.get("joint_hindsight")
        if joint and joint.get("single_call_protection") and joint.get("recovery") == "matched activation replay rule":
            reports[path] = run, joint
    if not reports:
        return
    st.subheader("Joint energy and aFRR profit gap")

    def label(path):
        run, joint = reports[path]
        markets = "Auctions and continuous" if joint["continuous"] else "Auctions"
        if joint.get("common_capacity_quote_forecasts"):
            pricing = " · shared capacity quotes"
        else:
            pricing = " · updated reserve prices" if run.get("capacity_gate_forecast") else ""
        rounding = " · rounded MW" if run.get("curve_award_replay", {}).get("award_rounding") else ""
        efficiency = " · mode-specific efficiency" if joint.get("mode_specific_efficiency") else ""
        return f"{run['first']} to {run['last']} · {markets}{pricing}{rounding}{efficiency}"

    paths = sorted(reports, key=lambda path: (reports[path][1]["continuous"], reports[path][0]["first"]), reverse=True)
    selected = st.selectbox("Joint hindsight dates", paths, format_func=label)
    _, joint = reports[selected]
    totals = joint["profit_eur_ranges"]
    forecast, best, gap = st.columns(3)
    forecast.metric("Forecast strategy profit", money(totals["rolling_profit_eur"][0]))
    best.metric("Best joint hindsight profit found", money(totals["hindsight_profit_eur"][0]))
    bounds = joint["gap_fraction_range"]
    gap.metric("Joint gap to perfect foresight", f"{bounds[0]:.1%}–{bounds[1]:.1%}" if bounds is not None else "—")
    worst = joint["worst_day_profit_eur"]
    st.caption(f"{len(joint['matched_days'])} matched days. The lowest daily profit was "
               f"{money(worst['rolling_profit_eur'])} with forecasts and {money(worst['hindsight_profit_eur'])} in the best hindsight plans found.")
    if joint.get("common_capacity_quote_forecasts"):
        st.caption("Hindsight can choose from the same capacity bid prices as the tested strategies. The comparison uses "
                   "matching public clearing data, charge endpoints, repeated-call limits and charge recovery.")
    else:
        st.caption("Hindsight can change energy trades, aFRR capacity quantities and activation bid prices. Both use the same "
                   "capacity offer prices, matching public clearing data, charge endpoints and recovery rule.")
    if joint["fractional_lots"]:
        st.caption("The hindsight benchmark allows trades smaller than the intraday lot size.")
    ledger = selected.with_name("joint_hindsight.csv")
    if ledger.exists():
        st.download_button("Download joint profit comparison", ledger.read_bytes(), file_name=ledger.name, mime="text/csv")


def reserve_planning_study() -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in (ROOT / "runs").glob("*/reserve_planning.json")}
    if not reports:
        return
    st.subheader("aFRR reserve planning and pricing tests")
    def period(path):
        result = reports[path]
        quantiles = result.get("repeat_quantile_comparison")
        if quantiles:
            test = f"repeated-call quantile {quantiles['reference']:.0%} to {quantiles['candidate']:.0%}"
        elif result.get("mode_efficiency_comparison"):
            test = "charging and discharging efficiency"
        elif result.get("combined_call_comparison"):
            test = "combined calls"
        elif result.get("capacity_quote_comparison"):
            test = "reserve capacity prices"
        elif budget := result.get("solve_budget_comparison"):
            test = f"reserve solver budget {budget['candidate_seconds']:g} s"
        elif "capacity_book_scenarios" in result:
            test = "predicted reserve awards"
            if result["reference_capacity_payment_model"] != "Day-ahead median price":
                test += " versus updated prices"
        elif "capacity_gate_forecast" in result:
            test = "updated reserve prices"
        else:
            test = "repeated-call limits" if "repeat_call_guard" in result["reserve_model"] else "single-call limits"
        rounding = " · rounded MW" if result.get("award_rounding") else ""
        return f"{result['first']} to {result['last']} · {test}{rounding}"

    selected = st.selectbox("Reserve planning test dates", sorted(reports, key=period), format_func=period)
    report = reports[selected]
    scope = "Day-ahead, three intraday auctions, and simulated aFRR capacity and energy"
    if report["continuous"]:
        scope += " with continuous intraday trading"
    st.caption(scope)
    budget = report.get("solve_budget_comparison")
    if budget:
        outcomes = budget["outcomes"]
        verified = outcomes.get("optimal", 0) + outcomes.get("time limit with a bid", 0)
        st.caption(f"{verified} of {sum(outcomes.values())} solves returned a verified plan. "
                   f"The longest planning run took {budget['longest_planning_seconds']:.2f} seconds including setup and checks.")
    pricing = report.get("capacity_gate_forecast")
    if pricing:
        st.caption(f"The reserve forecast used confirmed day-ahead prices on {pricing['known_day_ahead_prices']:,} quarters "
                   f"and first intraday auction prices on {pricing['known_ida1_spreads']:,} quarters before bidding.")
    books = report.get("capacity_book_scenarios")
    if books:
        first_book = min(day["first_book_date"] for day in books["history_used"])
        last_book = max(day["last_book_date"] for day in books["history_used"])
        st.caption(f"The optimizer estimated accepted MW and payments from earlier auction books ({first_book} to {last_book}).")
    awards = report.get("award_forecast")
    if awards and awards["predicted_award_fraction"] is not None:
        st.caption(f"On {awards['days']} dates with matching public clears, the model expected "
                   f"{awards['predicted_award_fraction']:.1%} of offered MW to clear. The replay cleared "
                   f"{awards['replayed_award_fraction']:.1%}.")
    st.caption(f"{report['paired_days']} days had matching activation data. The tested strategy failed delivery or charge checks "
               f"in {report['candidate_incomplete_cases']} of {2 * report['paired_days']} cases.")
    failed = report.get("candidate_failed_days", [])
    if failed:
        st.caption(f"Dates with failed checks for the tested strategy ({', '.join(failed)}).")
    earlier_failures = report.get("reference_failed_days", [])
    if earlier_failures:
        st.caption(f"Dates with failed checks for the reference strategy ({', '.join(earlier_failures)}).")
    stress = report.get("activation_stress")
    if stress:
        st.caption(f"Across {stress['cases']} matched activation cases, the reference failed {stress['reference_failures']} "
                   f"and the tested protection failed {stress['candidate_failures']}.")
        if stress.get("reference_only_cases") or stress.get("candidate_only_cases"):
            st.caption(f"The reference also had {stress['reference_only_cases']} unpaired cases. "
                       f"The tested strategy had {stress['candidate_only_cases']} unpaired cases.")
    if report["net_change_eur"] is None:
        st.warning("Profit comparison unavailable. The two strategies did not both deliver under both activation orders on a common date.")
        return
    change, capacity, downside = st.columns(3)
    change.metric("Change in profit after modeled costs", money(report["net_change_eur"][0]))
    capacity.metric("Change in capacity payments", money(report["capacity_change_eur"][0]))
    downside.metric("Lowest daily profit with the tested strategy", money(report["worst_day_eur"]["rolling_profit_eur_candidate"]))
    dates = ", ".join(report["matched_days"])
    st.caption(f"Profit shown for the dates when both strategies delivered under both activation orders ({dates}). "
               f"The original strategy's lowest daily profit was "
               f"{money(report['worst_day_eur']['rolling_profit_eur_reference'])}. The original and candidate "
               f"had {report['reference_days']} and {report['candidate_days']} same-day activation records, respectively.")
    gaps = report.get("hindsight_gap", {})
    if "reference" in gaps and "candidate" in gaps:
        old = "–".join(f"{value:.1%}" for value in gaps["reference"])
        new = "–".join(f"{value:.1%}" for value in gaps["candidate"])
        st.caption(f"On {len(report.get('hindsight_days', report['matched_days']))} matched days, the reference gap to perfect "
                   f"foresight was {old}. The tested strategy's gap was {new}.")


def charge_feedback_study() -> None:
    labels = {"August · auctions and continuous trading": ("august", "cost_aware_joint_august", "combined_reserve_feedback_august"),
              "November · auctions": ("november", "cost_aware_correction_november", "reserve_feedback_november")}
    reports = {}
    for label, (month, priced, original) in labels.items():
        for folder in (priced, original, f"corrective_trades_{month}"):
            path = ROOT / "runs" / folder / "reserve_replay.json"
            if path.exists():
                report = json.loads(path.read_text(encoding="utf-8")).get("soc_feedback")
                if report:
                    reports[label] = (month, priced, report)
                    break
    if not reports:
        return
    st.subheader("Trading with updated battery charge")
    label = st.selectbox("Charge feedback study", reports)
    month, priced_folder, feedback = reports[label]
    delivery, blocks, profit = st.columns(3)
    delivery.metric("Cases fully delivered with charge feedback", f"{feedback['delivered_cases']} / {feedback['cases']}")
    blocks.metric("Trading decisions blocked by the charge check", feedback["guard_blocks"],
                  help="The existing commitments could be at risk with the latest charge. A new order could fail to fill.")
    change = feedback["worst_delta_eur"]
    best = feedback["best_delta_eur"]
    profit_change = "—" if change is None else f"{change:+,.2f} €"
    if change is not None and abs(best - change) >= 0.01:
        profit_change = f"{change:+,.2f} € to {best:+,.2f} €"
    profit.metric("Profit change from charge feedback", profit_change,
                  help="Same days, starting energy position and reserve awards. The range covers both within-quarter activation orders.")
    st.caption(f"{feedback['tested_days']} delivery days. Public activation profiles simulate the charge observations. "
               f"The profit comparison covers {feedback['profit_comparison_days']} days where both policies delivered every modeled call and restored charge.")
    correction_study(month, priced_folder)


def correction_study(month, priced_folder) -> None:
    repair_path = ROOT / "runs" / f"corrective_trades_{month}" / "reserve_replay.json"
    if repair_path.exists():
        repairs = json.loads(repair_path.read_text(encoding="utf-8")).get("corrective_trades")
        if repairs:
            st.subheader("Corrective trades after a charge alert")
            quotes, fills, restored = st.columns(3)
            quotes.metric("Alerts with a corrective bid", f"{repairs['orders_submitted_at_decisions']} / {repairs['guard_alerts']}")
            fills.metric("Corrective energy filled", f"{repairs['filled_mwh']:.3f} MWh")
            restored.metric("Alerts where fills restored the margin", repairs["restored_margin_decisions"],
                            help="Rechecks the committed schedule after the modeled fills using the charge observed at the original decision.")
            if repairs["worst_delta_eur"] is not None:
                low, high = repairs["worst_delta_eur"], repairs["best_delta_eur"]
                change = f"{low:+,.2f} €" if abs(high - low) < .01 else f"{low:+,.2f} € to {high:+,.2f} €"
                st.caption(f"{repairs['delivered_cases']} / {repairs['cases']} cases delivered every modeled call and restored final charge. "
                           f"Corrective profit change was {change} over the {repairs['profit_comparison_days']} paired delivery days.")

    priced_path = ROOT / "runs" / priced_folder / "reserve_replay.json"
    if not priced_path.exists():
        return
    priced = json.loads(priced_path.read_text(encoding="utf-8")).get("corrective_trades")
    if not priced:
        return
    st.subheader("Corrective trading with a cost comparison")
    hard, quoted, profit = st.columns(3)
    hard.metric("Alerts that threatened delivery", f"{priced['delivery_alerts']} / {priced['guard_alerts']}")
    quoted.metric("Alerts with cost-aware bids", priced["orders_submitted_at_decisions"])
    low, high = priced["worst_delta_eur"], priced["best_delta_eur"]
    change = "—" if low is None else f"{low:+,.2f} €"
    if low is not None and abs(high - low) >= .01:
        change = f"{low:+,.2f} € to {high:+,.2f} €"
    profit.metric("Cost-aware profit change", change)
    st.caption(f"{priced['delivered_cases']} / {priced['cases']} cases delivered every modeled call and restored final charge. "
               f"Profit is compared with withholding bids on {priced['profit_comparison_days']} paired days.")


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


def weather_experiment() -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in (ROOT / "runs").glob("*/weather.json")}
    if not reports:
        st.info("Run the weather comparison to see whether weather updates help the auction replay.")
        return

    def label(path):
        report = reports[path]
        delay = ", ".join(f"{value:g}" for value in report["weather_release_delay_minutes"])
        return (f"{report['test_start']} to {report['test_end']} · {delay} min weather delay · "
                f"trained through {report['train_end']}")

    paths = sorted(reports, key=lambda path: (reports[path]["test_end"], reports[path]["test_days"],
                                            bool(reports[path]["price_diagnostic"])), reverse=True)
    selected = st.selectbox("Weather test period", paths, format_func=label)
    report = reports[selected]
    st.caption(f"The afternoon forecast was newer on {report['weather_updated_days']} of {report['test_days']} days. "
               "The archive identifies when each model run started. Availability is estimated using a release delay.")
    st.caption(f"Training ended {report['train_end']}. Forecast ranges were adjusted using data through "
               f"{report['calibration_end']}.")
    if any(report.get("weather_missing_hours", {}).values()):
        missing = sum(report["weather_missing_hours"].values())
        st.caption(f"The weather archive had missing inputs for {missing} auction hours in this test.")
    summary = pd.DataFrame.from_dict(report["summary"], orient="index")
    summary["change_eur"] = summary["with_ida1_eur"] - summary["with_ida1_eur"].iloc[0]
    st.dataframe(summary, width="stretch", column_config={
        "day_ahead_only_eur": st.column_config.NumberColumn("Day-ahead profit", format="€%.2f"),
        "with_ida1_eur": st.column_config.NumberColumn("Profit with first intraday auction", format="€%.2f"),
        "worst_10pct_eur": st.column_config.NumberColumn("Average profit on worst 10% of days", format="€%.2f"),
        "ida1_filled_mwh": st.column_config.NumberColumn("Simulated volume traded (MWh)", format="%.2f"),
        "change_eur": st.column_config.NumberColumn("Profit change vs current inputs", format="€%.2f"),
    })
    path = selected.with_name("dispatch.csv")
    data = read_csv(path, path.stat().st_mtime_ns)
    daily = data.groupby(["strategy", "date"], sort=True, as_index=False)["net_eur"].sum()
    daily["Cumulative profit"] = daily.groupby("strategy")["net_eur"].cumsum()
    chart(px.line(daily, x="date", y="Cumulative profit", color="strategy"), y="Cumulative profit (€)")
    scores = pd.DataFrame([{"Inputs": strategy, "Auction": market, **metrics}
                           for strategy, markets in report["forecast_scores"].items()
                           for market, metrics in markets.items()])
    st.subheader("Price forecast error")
    st.dataframe(scores[["Inputs", "Auction", "median_mae_eur_mwh", "q10_q90_coverage"]],
                 width="stretch", hide_index=True, column_config={
                     "median_mae_eur_mwh": st.column_config.NumberColumn("Average price error (€/MWh)", format="%.2f"),
                     "q10_q90_coverage": st.column_config.NumberColumn("80% forecast range coverage", format="percent"),
                 })
    if report["price_diagnostic"]:
        st.subheader("What if we knew one auction price in advance?")
        st.caption("This diagnostic changes the price input for one auction and keeps the same rules for simulated bids.")
        diagnostic = pd.DataFrame.from_dict(report["price_diagnostic"], orient="index")
        extra = diagnostic["with_ida1_eur"] - summary["with_ida1_eur"].iloc[0]
        st.dataframe(extra.rename("Extra profit (€)").to_frame(), width="stretch", column_config={
            "Extra profit (€)": st.column_config.NumberColumn(format="€%.2f"),
        })
    st.caption("Weather source: ECMWF IFS forecasts archived by Open-Meteo.")


def day_ahead_fill_studies() -> None:
    runs = ROOT / "runs"
    paths = [*runs.glob("*/report.json"), *(runs / "_verification").glob("*/report.json")]
    reports = {}
    for path in paths:
        if not path.with_name("daily.csv").exists():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(report, dict) and {"guard_minimum_fill", "simulated_fill_fraction", "paired_days"} <= report.keys():
            reports[path] = report
    if not reports:
        return

    def label(path):
        report = reports[path]
        correction = (f"€{report.get('corrective_price_offset_eur_mwh', 0):g}/MWh corrective offset"
                      if report.get("corrective_trades") else "No corrective orders")
        direction = {"buy": "Purchases", "sell": "Sales"}[report["side"]]
        return (f"{report['first']} to {report['last']} · {direction} fill at "
                f"{report['simulated_fill_fraction']:.1%} · {correction}")

    st.subheader("Day-ahead partial-fill stress")
    choices = sorted(reports, key=lambda path: (reports[path]["last"], path.parent.name), reverse=True)
    selected = st.selectbox("Partial-fill simulation", choices, format_func=label)
    report = reports[selected]
    st.caption(f"Simulated fills across all five energy markets. The guarded plan protects charge down to "
               f"{report['guard_minimum_fill']:.0%} fills. Profit comparisons use {report['paired_days']} shared days.")
    paired = report["paired_results"] or {}
    delivery = report.get("fully_delivered_days")
    for column, plan in zip(st.columns(2), ("Original", "Guarded"), strict=True):
        totals = paired.get(plan, {})
        column.metric(f"{plan} profit on shared days", money(totals["total_eur"]) if totals else "—")
        if totals:
            column.caption(f"Worst shared day {money(totals['worst_day_eur'])}")
        if delivery is not None:
            column.caption(f"Days delivered without early imbalance and with closing charge restored · {delivery.get(plan, 0)}")
    days = pd.read_csv(selected.with_name("daily.csv"))
    if "pre_recovery_deviation_mwh" in days and days["pre_recovery_deviation_mwh"].notna().any():
        figure = px.bar(days, x="date", y="pre_recovery_deviation_mwh", color="plan", barmode="group",
                        color_discrete_map={"Original": "#6278b0", "Guarded": "#167d70"},
                        labels={"date": "Delivery date", "pre_recovery_deviation_mwh": "Early imbalance (MWh)", "plan": "Plan"})
        chart(figure, y="Early imbalance (MWh)", x="Delivery date", height=260)
    fields = {"date": "Delivery date", "plan": "Plan", "initial_charge_check": "Initial charge check", "status": "Replay status",
              "net_eur": "Profit (€)", "pre_recovery_deviation_mwh": "Early imbalance (MWh)"}
    st.dataframe(days[[field for field in fields if field in days]].rename(columns=fields), hide_index=True, width="stretch")


def day_ahead_study() -> None:
    choices = {"Timing of cheap and expensive hours": ROOT / "runs" / "day_ahead_timing" / "study.json",
               "Timing of cheap and expensive hours · earlier split": ROOT / "runs" / "day_ahead_timing_early" / "study.json",
               "Within-day price spreads": ROOT / "runs" / "day_ahead_shape_spreads" / "study.json",
               "Recent price calibration": ROOT / "runs" / "day_ahead_shape_recent" / "study.json",
               "Verified price shape and downside": ROOT / "runs" / "day_ahead_shape_risk" / "study.json",
               "Monthly refits": ROOT / "runs" / "day_ahead_refits" / "study.json",
               "Price shape": ROOT / "runs" / "day_ahead_study" / "study.json"}
    choices = {label: path for label, path in choices.items() if path.exists()}
    if not choices:
        st.info("Run the day-ahead study to compare the current forecast with a forecast of within-day price changes.")
        return
    study = st.selectbox("Forecast comparison", list(choices)) if len(choices) > 1 else next(iter(choices))
    path = choices[study]
    report = json.loads(path.read_text(encoding="utf-8"))
    windows = report["summary"]
    attribution = pd.read_csv(path.with_name("attribution.csv"))
    spans = attribution.groupby("window")["date"].agg(["min", "max"])

    def window_label(name):
        first, last = spans.loc[name]
        label = "Comparison" if name == "November check" else name
        return f"{label} · {first} to {last}"

    window = st.selectbox("Test period", list(windows), index=len(windows) - 1, key="day_ahead_study_window",
                          format_func=window_label)
    summary = pd.DataFrame.from_dict(windows[window], orient="index")
    control = DAY_AHEAD_SHAPE if "shape_risk" in report else DAY_AHEAD_CURRENT
    summary["gain_eur"] = summary["profit_eur"] - summary.at[control, "profit_eur"]
    chosen = report["selection"]
    days = int(summary.loc[chosen, "days"])
    st.caption(f"{days} delivery days · Same battery, wear and import costs for every strategy. "
               f"Model selected on the development period: {chosen}.")
    st.dataframe(summary.drop(columns="days"), width="stretch", column_config={
        "profit_eur": st.column_config.NumberColumn("Net profit", format="€%.2f"),
        "gain_eur": st.column_config.NumberColumn(f"Change vs {control}", format="€%.2f"),
        "worst_10pct_eur": st.column_config.NumberColumn("Average on worst 10% of days", format="€%.2f"),
        "capture": st.column_config.NumberColumn("Share of perfect foresight", format="percent"),
        "price_error_eur_mwh": st.column_config.NumberColumn("Average price error (€/MWh)", format="%.2f"),
    })
    probabilistic = report.get("shape_risk") or report.get("refits")
    if probabilistic:
        st.subheader("Probabilistic forecast scores")
        scores = pd.DataFrame.from_dict(probabilistic["forecast_scores"][window], orient="index")
        st.dataframe(scores, width="stretch", column_config={
            "pinball_eur_mwh": st.column_config.NumberColumn("Quantile loss (€/MWh)", format="%.2f"),
            "q10_q90_coverage": st.column_config.NumberColumn("80% interval coverage", format="percent"),
        })
        verified = probabilistic.get("verified_history")
        if verified:
            st.caption(f"{verified['training_days']} confirmed training days and {verified['calibration_days']} "
                       f"calibration days supplied {verified['complete_rank_paths']} daily scenario patterns.")
    if "timing" in report:
        timing = report["timing"]
        st.subheader("Realized prices in the hours selected by the forecast")
        st.caption(f"Average prices for the {timing['score_periods_per_side']} cheapest and most expensive "
                   "quarter-hours according to each forecast.")
        st.dataframe(pd.DataFrame.from_dict(timing["scores"][window], orient="index"), width="stretch", column_config={
            "selected_buy_eur_mwh": st.column_config.NumberColumn("Cheap periods (€/MWh)", format="%.2f"),
            "selected_sell_eur_mwh": st.column_config.NumberColumn("Expensive periods (€/MWh)", format="%.2f"),
            "selected_spread_eur_mwh": st.column_config.NumberColumn("Realized spread (€/MWh)", format="%.2f"),
        })
    diagnostic_path = path.with_name("day_ahead_price_gap_diagnostic.csv")
    if diagnostic_path.exists():
        diagnostic = pd.read_csv(diagnostic_path)
        diagnostic = diagnostic.loc[diagnostic["window"].eq(window)]
        if not diagnostic.empty:
            totals = diagnostic.sum(numeric_only=True)
            st.subheader("Effect of knowing part of the price curve")
            level, spreads = st.columns(2)
            level.metric("Profit change with the true daily price level",
                         money(totals["perfect_level_eur"] - totals["baseline_eur"]))
            spreads.metric("Profit change with the true price differences within the day",
                           money(totals["perfect_relative_spreads_eur"] - totals["baseline_eur"]))
            st.caption("Each test gives the current schedule optimizer one piece of future price information and settles at actual prices.")
    dates = attribution.loc[attribution["window"].eq(window)].copy()
    dates["gap_eur"] = dates["perfect_eur"] - dates["current_eur"]
    st.subheader("Where the current model missed profit")
    total = dates[["timing_gap_eur", "extra_volume_gap_eur"]].sum()
    stats = st.columns(2)
    stats[0].metric("Better timing with the same energy limit", money(total["timing_gap_eur"]))
    stats[1].metric("More energy traded at good prices", money(total["extra_volume_gap_eur"]))
    highest = dates.sort_values("gap_eur", ascending=False)
    day = st.selectbox("Delivery date", highest["date"], key="day_ahead_study_date")
    dispatch_path = path.with_name("dispatch.csv")
    dispatch = read_csv(dispatch_path, dispatch_path.stat().st_mtime_ns)
    rows = dispatch.loc[dispatch["date"].eq(day)].copy()
    rows["time"] = local_times(rows)
    rows["net_mw"] = (rows["exported_mwh"] - rows["imported_mwh"]) * 60 / rows["duration_minutes"]
    defaults = list(dict.fromkeys([control, chosen, DAY_AHEAD_PERFECT]))
    strategies = (st.multiselect("Show strategies", list(summary.index), default=defaults, key="day_ahead_refit_plot")
                  if probabilistic else defaults)
    selected = rows.loc[rows["strategy"].isin(strategies)]
    selection = px.line(selected, x="time", y="forecast_eur_mwh", color="strategy")
    selection.update_xaxes(type="category", nticks=12)
    chart(selection, y="Median forecast or realized price (€/MWh)", height=290)
    schedule = px.line(selected, x="time", y="net_mw", color="strategy", line_shape="hv")
    schedule.update_xaxes(type="category", nticks=12)
    chart(schedule, y="Discharge (+) or charge (−) in MW", height=290, x="Madrid local time")
    if report.get("ida1_check"):
        st.subheader("November check with the first intraday auction")
        intraday = pd.DataFrame.from_dict(report["ida1_check"], orient="index")
        st.dataframe(intraday[["profit_eur", "gain_eur", "worst_10pct_eur"]], width="stretch", column_config={
            "profit_eur": st.column_config.NumberColumn("Net profit", format="€%.2f"),
            "gain_eur": st.column_config.NumberColumn("Change vs current", format="€%.2f"),
            "worst_10pct_eur": st.column_config.NumberColumn("Average on worst 10% of days", format="€%.2f"),
        })


def day_ahead_horizon() -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in (ROOT / "runs").glob("*/horizon_study.json")}
    if not reports:
        return
    st.subheader("Carrying battery charge overnight")
    paths = sorted(reports, key=lambda path: (reports[path]["last"], "two_day_scenarios" in reports[path],
                                              "cash_guard" in reports[path]), reverse=True)

    def label(path):
        report = reports[path]
        note = (" · Trade-weighted prices" if "trade_weighted_forecast" in report
                else " · Tomorrow forecast update" if "two_day_scenarios" in report
                else " · aFRR headroom" if "reserve_day_ahead_plan" in report
                else " · Cash limit" if "cash_guard" in report else "")
        return f"{report['first']} to {report['last']}{note}"

    selected = st.selectbox("Two-day planning period", paths, format_func=label)
    report = reports[selected]
    summary = report["summary"]
    forecast_plans = [name for name in (CASH_LIMITED_CARRY, RESERVE_CARRY, TIMED_CARRY, RECOURSE_CARRY, SCENARIO_CARRY, GUARDED_CARRY,
                                        ALIGNED_CARRY, TWO_DAY_PLAN) if name in summary]
    strategy = st.selectbox("Compare rolling policy", forecast_plans)
    reset, rolling, perfect = st.columns(3)
    reset.metric(DAILY_RESET, money(summary[DAILY_RESET]["profit_eur"]),
                 help=f"Average cash on the worst 10% of days: {money(summary[DAILY_RESET]['worst_10pct_eur'])}")
    plan = summary[strategy]
    rolling.metric(strategy, money(plan["profit_eur"]), f"{plan['gain_eur']:+,.0f} €",
                   help=f"Average cash on the worst 10% of days: {money(plan['worst_10pct_eur'])}")
    attribution = report.get("timing_attribution", {})
    breakdown = attribution.get("policies", {}).get(strategy)
    if breakdown is None:
        perfect.metric("Perfect foresight with charge carry", money(summary[DAY_AHEAD_PERFECT]["profit_eur"]))
    else:
        perfect.metric("Perfect foresight with the same charge limits", money(attribution["flexible_overnight_eur"]))
        st.caption(f"With the same overnight charge, hindsight adds {money(breakdown['timing_gain_eur'])} by changing "
                   f"when the battery trades. Changing overnight charge adds another {money(breakdown['overnight_gain_eur'])}.")
    target = report["starting_and_final_soc_mwh"]
    st.caption(f"Each strategy starts and finishes the period at {target:g} MWh. The rolling plans commit one day "
               "at a time.")
    if strategy in (CASH_LIMITED_CARRY, RECOURSE_CARRY, SCENARIO_CARRY, TIMED_CARRY):
        st.caption(f"The day-ahead optimizer limits the average cash shortfall across the worst 10% of forecast scenarios "
                   f"to {money(report['cash_guard']['daily_budget_eur'])} versus the plan restoring the standard charge.")
    if strategy in (RECOURSE_CARRY, SCENARIO_CARRY):
        details = report["two_day_scenarios"]
        st.caption(f"The planner samples {details['scenario_count']} two-day price paths from {details['calibration_pairs']} "
                   "historical forecast pairs. The forecast-update plan can change tomorrow's schedule once a new forecast arrives.")
    if strategy == TIMED_CARRY:
        scores = report["trade_weighted_forecast"]["interval_scores"]
        spread = scores[TIMED_CARRY]["selected_spread_eur_mwh"]
        control = scores[CASH_LIMITED_CARRY]["selected_spread_eur_mwh"]
        st.caption(f"The trade-weighted forecast selected eight cheap and eight expensive intervals per day with an average "
                   f"realized spread of €{spread:.2f}/MWh. The current forecast selected a spread of €{control:.2f}/MWh.")
    if strategy == RESERVE_CARRY:
        st.caption("This view shows day-ahead energy profit. The Balancing tab compares the plans after including capacity and activation.")
    daily = pd.read_csv(selected.with_name("daily.csv"))
    display = daily.loc[daily["strategy"].isin((DAILY_RESET, strategy))]
    chart(px.line(display, x="date", y="closing_soc_mwh", color="strategy", markers=True),
          y="End-of-day charge (MWh)", height=280)


def overnight_market_study() -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in (ROOT / "runs").glob("*/overnight_replay.json")}
    if not reports:
        return
    st.subheader("Overnight charge through intraday trading")
    paths = sorted(reports, key=lambda path: (reports[path]["test_end"], "two_day_scenarios" in reports[path],
                                              "cash_risk_budget_eur" in reports[path]), reverse=True)

    def label(path):
        report = reports[path]
        markets = "Auctions and continuous" if report["continuous"] else "Four auctions"
        note = (" · Trade-weighted prices" if "trade_weighted_forecast" in report
                else " · Tomorrow forecast update" if "two_day_scenarios" in report
                else " · aFRR headroom" if "reserve_day_ahead_plan" in report
                else " · Cash limit" if "cash_risk_budget_eur" in report else "")
        return f"{report['test_start']} to {report['test_end']} · {markets}{note}"

    selected = st.selectbox("Overnight market replay", paths, format_func=label)
    report = reports[selected]
    carry_policy = report.get("carry_policy", GUARDED_CARRY)
    experiment = carry_policy in (TIMED_CARRY, RECOURSE_CARRY, RESERVE_CARRY)
    control_policy = report.get("control_policy") or (CASH_LIMITED_CARRY if experiment else DAILY_RESET)
    control, carry = (report["summary"][name] for name in (control_policy, carry_policy))
    fixed, rolling, downside = st.columns(3)
    fixed.metric("Current cash-limit plan" if experiment else DAILY_RESET, money(control["profit_eur"]))
    strategy_label = {CASH_LIMITED_CARRY: "Carry with cash limit", RECOURSE_CARRY: "Carry with tomorrow's forecast update",
                      TIMED_CARRY: "Carry with trade-weighted prices", RESERVE_CARRY: "Carry with aFRR headroom"}.get(
                          carry_policy, "Carry within the charge buffer")
    rolling.metric(strategy_label, money(carry["profit_eur"]), money(carry["profit_eur"] - control["profit_eur"]))
    change = carry["worst_10pct_eur"] - control["worst_10pct_eur"]
    marked = carry.get("worst_10pct_with_inventory_eur")
    help_text = (f"The carry policy averaged {money(marked)} on its worst 10% of days after valuing the change "
                 "in stored energy at the forecast price." if marked is not None else None)
    downside.metric("Carry cash on the worst 10% of days", money(carry["worst_10pct_eur"]), money(change), help=help_text)
    if "two_day_scenarios" in report:
        cash, single = (report["summary"][name]["profit_eur"] for name in (CASH_LIMITED_CARRY, SCENARIO_CARRY))
        st.caption(f"The existing cash-limit plan earned {money(cash)}. The two-day scenario plan with one schedule for "
                   f"tomorrow earned {money(single)}. Both use the same battery and execute against the same market data.")
    if "trade_weighted_forecast" in report:
        st.caption("The two policies use the same risk limit, fees and historical trades.")
    if "hindsight_upper_eur" in carry:
        ceiling = carry["hindsight_upper_eur"]
        gap = f" The replay finished {1 - carry['profit_eur'] / ceiling:.1%} below that ceiling." if ceiling > 0 else ""
        st.caption(f"The {money(ceiling)} hindsight ceiling uses the same day-ahead schedule and overnight "
                   f"commitments, with realized intraday prices and modeled trade limits.{gap}")
    linked_reports = [json.loads(path.read_text(encoding="utf-8"))
                      for path in (ROOT / "runs").glob("*/overnight_hindsight.json")]
    matched = [item for item in linked_reports if item["replay"] == selected.parent.name and "continuous_study" not in item
               and abs(item["strategy_eur"] - carry["profit_eur"]) < .02]
    if matched:
        linked = min(matched, key=lambda item: (item["hindsight_upper_eur"] - item["hindsight_feasible_eur"]))
        if linked["gap_fraction_range"] is not None:
            low, high = linked["gap_fraction_range"]
            st.metric("Gap to hindsight with overnight trading", f"{low:.1%}–{high:.1%}")
        low_soc, high_soc = linked["overnight_soc_bounds_mwh"]
        st.caption(f"Hindsight can change day-ahead trades and carry {low_soc:g}–{high_soc:g} MWh overnight. "
                   f"Each plan starts at {linked['begin_soc_mwh']:g} MWh and ends at {linked['end_soc_mwh']:g} MWh. "
                   f"The best linked hindsight plan earned {money(linked['hindsight_feasible_eur'])}. "
                   f"The solver's upper bound was {money(linked['hindsight_upper_eur'])}.")
        if linked["fractional_lots"]:
            st.caption("This hindsight comparison allows trade fractions below the market lot size.")
    daily = pd.read_csv(selected.with_name("daily.csv")).pivot(index="date", columns="strategy", values="net_eur")
    gain = (daily[carry_policy] - daily[control_policy]).cumsum().rename("gain_eur").reset_index()
    axis = "Cumulative profit difference (€)" if experiment else "Cumulative gain from carrying charge (€)"
    chart(px.line(gain, x="date", y="gain_eur", markers=True), y=axis, height=280)
    reserve_path = selected.with_name("overnight_reserve.json")
    if reserve_path.exists():
        reserve = json.loads(reserve_path.read_text(encoding="utf-8"))
        changes = reserve["cash_ranges_eur"].get("carry_delta_eur")
        with st.expander("aFRR activation and cash on matched dates"):
            st.caption(f"{reserve['common_days']} delivery days had matched activation profiles. "
                       f"{reserve['cash_comparison_days']} days delivered the modeled awards and restored charge "
                       "under both activation orders and both overnight policies.")
            baseline = reserve.get("control_name", "Daily reset")
            st.caption(f"{baseline} failed {reserve['reset_failed_cases']} modeled activation cases. "
                       f"The candidate failed {reserve['carry_failed_cases']}.")
            if changes is not None:
                low, high = (money(value) for value in changes)
                st.metric("Candidate change in reserve cash", low if low == high else f"{low} to {high}")


def stack_study() -> None:
    paths = list((ROOT / "runs").glob("*/stack_study.json"))
    if not paths:
        return
    st.subheader("Day-ahead forecast across all auctions")
    reports = {path: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    paths = sorted(reports, key=lambda path: (reports[path]["test_end"], reports[path]["test_start"]), reverse=True)
    def label(path):
        run = reports[path]
        dates = f"{run['test_start']} to {run['test_end']}"
        return dates if run.get("control", DAY_AHEAD_CURRENT) == DAY_AHEAD_CURRENT else f"{dates} · {run['selection']}"

    selected = st.selectbox("Full replay dates", paths, format_func=label)
    report = reports[selected]
    stages = report["summary"]
    stage = st.selectbox("Auctions included", list(stages), index=len(stages) - 1)
    windows = stages[stage]
    window = st.selectbox("Comparison period", list(windows), index=len(windows) - 1) if len(windows) > 1 else next(iter(windows))
    summary = pd.DataFrame.from_dict(windows[window], orient="index")
    control = report.get("control", DAY_AHEAD_CURRENT)
    tolerance = report["max_terminal_error_mwh"]
    st.caption(f"{window} · {int(summary.iloc[0]['days'])} days · Both policies use the same bidding rules, fees, and "
               f"{tolerance:g} MWh end-of-day charge tolerance. The forecast changes the starting day-ahead schedule.")
    if stage == STACK_LABELS[-1]:
        st.caption("Perfect foresight knows all clearing prices and market volumes in advance. It can coordinate all four "
                   "auctions and has simpler inventory constraints.")
    columns = ["profit_eur", "gain_eur", "worst_10pct_eur", "capture", "imbalance_mwh"]
    st.dataframe(summary[columns].dropna(axis=1, how="all"), width="stretch", column_config={
        "profit_eur": st.column_config.NumberColumn("Net profit", format="€%.2f"),
        "gain_eur": st.column_config.NumberColumn(f"Change vs {control}", format="€%.2f"),
        "worst_10pct_eur": st.column_config.NumberColumn("Average on worst 10% of days", format="€%.2f"),
        "capture": st.column_config.NumberColumn("Share of perfect foresight", format="percent"),
        "imbalance_mwh": st.column_config.NumberColumn("Total imbalance (MWh)", format="%.2f"),
    })
    daily = pd.read_csv(selected.with_name("daily.csv"))
    daily = daily.loc[daily["stage"].eq(stage) & daily["window"].eq(window)]
    paired = daily.pivot(index="date", columns="strategy", values="net_eur")
    change = (paired[report["selection"]] - paired[control]).rename("change_eur").reset_index()
    change["outcome"] = change["change_eur"].ge(0).map({True: "Gain", False: "Loss"})
    figure = px.bar(change, x="date", y="change_eur", color="outcome",
                    color_discrete_map={"Gain": "#167d70", "Loss": "#a4454d"})
    chart(figure, y=f"Daily change vs {control} (€)", height=280)


def publication_audit(scores) -> None:
    rows = [{"Auction": market, "Period": period.title(), **counts}
            for market, metrics in scores.items() for period, counts in metrics.get("published_history", {}).items()]
    if rows:
        with st.expander("Auction reports used for training and calibration"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                "cutoff_utc": "Model cutoff (UTC)", "used_periods": "Intervals used", "used_days": "Days used",
                "missing_issue_time_periods": "Unknown issue time", "before_auction_gate_periods": "Dated before auction close",
                "at_or_after_fit_cutoff_periods": "At or after model cutoff",
            })


def wear_sensitivity() -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in (ROOT / "runs").glob("*/wear_sensitivity.json")}
    if not reports:
        return
    st.subheader("Discharge power and battery wear")
    paths = sorted(reports, key=lambda path: reports[path]["last"], reverse=True)
    selected = st.selectbox("Wear test dates", paths,
                            format_func=lambda path: f"{reports[path]['first']} to {reports[path]['last']}")
    report = reports[selected]
    base, repriced, updated = (report["summary"][label] for label in (WEAR_REFERENCE, REPRICED, REOPTIMIZED))
    first, second, third = st.columns(3)
    first.metric("Original profit", money(base["profit_eur"]))
    second.metric("Same trades with higher wear", money(repriced["profit_eur"]))
    third.metric("Profit after replanning", money(updated["profit_eur"]), money(updated["gain_eur"]))
    markets = "the four auctions and continuous trading" if report["continuous"] else "the four auctions"
    st.caption(f"The test covers {markets}. It adds €{report['surcharge_eur_mwh']:g}/MWh to the portion of discharge "
               f"above {report['threshold_mw']:g} MW. Energy above that threshold was "
               f"{repriced['wear_mwh_above_threshold']:,.0f} MWh before replanning and {updated['wear_mwh_above_threshold']:,.0f} MWh after.")
    daily = pd.read_csv(selected.with_name("daily.csv")).pivot(index="date", columns="strategy", values="net_eur")
    gain = (daily[REOPTIMIZED] - daily[REPRICED]).cumsum().rename("gain_eur").reset_index()
    chart(px.line(gain, x="date", y="gain_eur", markers=True), y="Cumulative gain from replanning (€)", height=270)


def continuous_forecast_study() -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in (ROOT / "runs").glob("*/continuous_forecast_study.json")}
    if not reports:
        return
    st.subheader("Continuous trading forecast test")
    paths = sorted(reports, key=lambda path: reports[path]["last"], reverse=True)
    selected = st.selectbox("Continuous forecast test dates", paths,
                            format_func=lambda path: f"{reports[path]['first']} to {reports[path]['last']}")
    run = reports[selected]
    base, candidate = (run["summary"][name] for name in (RECENT, CALIBRATED))
    original, learned, tail = st.columns(3)
    original.metric("Recent-trade policy", money(base["profit_eur"]))
    learned.metric("Calibrated policy", money(candidate["profit_eur"]), money(candidate["gain_eur"]))
    tail_change = candidate["worst_10pct_eur"] - base["worst_10pct_eur"]
    tail.metric("Calibrated worst 10% of days", money(candidate["worst_10pct_eur"]), money(tail_change))
    hindsight = [json.loads(path.read_text(encoding="utf-8"))
                 for path in (ROOT / "runs").glob("*/overnight_hindsight.json")]
    matched = [item for item in hindsight if item.get("continuous_study") == selected.parent.name
               and abs(item["strategy_eur"] - candidate["profit_eur"]) < .02 and item["gap_fraction_range"] is not None]
    if matched:
        linked = min(matched, key=lambda item: (item["fractional_lots"], item["hindsight_upper_eur"] - item["hindsight_feasible_eur"]))
        low, high = linked["gap_fraction_range"]
        st.metric("Calibrated five-market gap to perfect foresight", f"{low:.1%}–{high:.1%}")
        st.caption(f"Perfect foresight uses the calibrated policy’s continuous order prices and can replan trades in all "
                   f"five energy markets. The best linked plan earned {money(linked['hindsight_feasible_eur'])} and the "
                   f"solver’s ceiling was {money(linked['hindsight_upper_eur'])}. The comparison covers energy trading.")
        if linked["fractional_lots"]:
            st.caption("This benchmark allows trades smaller than the market lot size.")
        elif relaxed := next((item for item in matched if item["fractional_lots"]), None):
            low, high = relaxed["gap_fraction_range"]
            st.caption(f"Allowing trades smaller than the market lot size gave a gap of {low:.1%}–{high:.1%}.")
    baseline_score, modeled_score = (run["scores"][name] for name in (RECENT, CALIBRATED))
    st.caption(f"Average price error was €{baseline_score['median_mae_eur_mwh']:.2f}/MWh with recent trades "
               f"and €{modeled_score['median_mae_eur_mwh']:.2f}/MWh with calibration. Both policies began with the same "
               f"day-ahead position and used the same tape, fees, and limits on order size.")
    plot = pd.read_csv(selected.with_name("daily.csv")).pivot(index="date", columns="strategy", values="net_eur")
    difference = (plot[CALIBRATED] - plot[RECENT]).cumsum().rename("gain_eur").reset_index()
    chart(px.line(difference, x="date", y="gain_eur", markers=True), y="Cumulative change in profit (€)", height=270)


def day_ahead_information(path: Path, benchmark: dict) -> None:
    if not path.is_file():
        return
    study = json.loads(path.read_text(encoding="utf-8"))
    fields = ("first", "last", "days", "archive_sha256", "market_inputs_sha256")
    if any(study.get(key) != benchmark.get(key) for key in fields):
        st.warning("The day-ahead price test belongs to a different replay.")
        return
    labels = {"original": "Original forecast", "true_level": "Realized daily median price",
              "true_shape": "Realized differences within the day", "true_day_ahead": "All realized day-ahead prices"}
    results = pd.DataFrame(study["policies"]).assign(policy=lambda rows: rows["policy"].map(labels)).drop(columns="better_days")
    with st.expander("Which day-ahead price errors mattered?"):
        st.caption("Each hindsight test changes the prices used to schedule the battery for day-ahead. Later trading follows the saved forecast policy.")
        st.dataframe(results, hide_index=True, width="stretch", column_config={
            "policy": "Information used by the day-ahead planner",
            "profit_eur": st.column_config.NumberColumn("Five-market profit (€)", format="%.0f"),
            "gain_eur": st.column_config.NumberColumn("Change from original (€)", format="%.0f"),
            "worst_10pct_eur": st.column_config.NumberColumn("Average on worst 10% of days (€)", format="%.0f"),
        })


def five_market_hindsight() -> None:
    paths = sorted((ROOT / "runs").glob("*/five_market_benchmark.json"))
    if not paths:
        return
    reports = {path: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    paths.sort(key=lambda path: (bool(reports[path].get("prior_session_tape")), reports[path]["last"], reports[path]["days"],
                                 "refined_delivery_dates" in reports[path], "gap_attribution_eur" in reports[path]), reverse=True)
    st.subheader("Five-market profit gap")
    def label(path):
        run = reports[path]
        tape = "both session files" if run.get("prior_session_tape") else "same-session file"
        quotes = " · Optimized limits" if "continuous_quote_levels" in run else ""
        breakdown = " · Day-ahead breakdown" if "gap_attribution_eur" in run else ""
        refined = " · Refined bounds" if "refined_delivery_dates" in run else ""
        if "selected_delivery_dates" in run:
            return f"{run['days']} selected days · {run['first']} to {run['last']} · {tape}{quotes}{breakdown}"
        return f"{run['first']} to {run['last']} · {tape}{quotes}{breakdown}{refined}"

    selected = st.selectbox("Delivery dates", paths, key="five_market_hindsight",
                            format_func=label)
    report = reports[selected]
    totals = report["totals"]
    actual = totals["rolling_eur"]
    best_found, upper = totals["full_five_market_feasible_eur"], totals["full_five_market_eur"]
    gap = report["gaps"]["full_five_market_eur"]["gap_fraction"]
    if 0 < actual <= best_found <= upper and f"{1 - actual / best_found:.1%}" != f"{gap:.1%}":
        gap_label = f"{1 - actual / best_found:.1%}–{gap:.1%} below perfect foresight"
        capture_label = f"{actual / upper:.1%}–{actual / best_found:.1%} of hindsight profit"
    else:
        gap_label = f"{gap:.1%} below ceiling" if gap is not None else None
        capture_label = None
    details = [("rolling_eur", "Rolling strategy", capture_label)]
    if fixed := report["gaps"].get("fixed_five_market_eur"):
        fixed_gap = fixed["gap_fraction"]
        fixed_label = f"{fixed_gap:.1%} below ceiling" if fixed_gap is not None else None
        details.append(("fixed_five_market_eur", "Ceiling · same day-ahead schedule", fixed_label))
    details.append(("full_five_market_eur", "Ceiling · all five markets", gap_label))
    labels = {key: label for key, label, _ in details}
    for column, (key, label, detail) in zip(st.columns(len(details)), details, strict=True):
        column.metric(label, money(totals[key]), detail, delta_color="off")
    st.caption("This comparison covers day-ahead, the three intraday auctions and continuous intraday trading. "
               "aFRR is reported separately in Balancing.")
    if report.get("market_inputs_verified_against_replay"):
        st.caption("The strategy and benchmark used matching auction, ESIOS and gas files.")
    elif "market_inputs_verified_against_replay" in report:
        st.caption("The saved strategy replay predates the market input version check.")
    if capture_label is not None:
        st.caption("The gap range uses the best hindsight solution found and the solver's upper bound.")
    if refined := report.get("refined_delivery_dates"):
        st.caption(f"Gurobi recomputed the hindsight bounds on {len(refined)} dates. The comparison uses the recorded trading strategy.")
    if fixed:
        attribution = report.get("gap_attribution_eur")
        if attribution is not None:
            low, high = attribution["improve_later_trades_at_fixed_day_ahead"]
            st.caption(f"Hindsight adds {money(low)}–{money(high)} from intraday trades while keeping the original day-ahead schedule.")
            day_ahead_low, day_ahead_high = attribution["also_change_day_ahead"]
        else:
            day_ahead_low = max(0., best_found - totals["fixed_five_market_eur"])
            day_ahead_high = max(0., upper - totals["fixed_five_market_feasible_eur"])
        if day_ahead_low > .5:
            st.caption(f"Changing the day-ahead position adds {money(day_ahead_low)} to {money(day_ahead_high)} "
                       "of hindsight profit compared with trading intraday around the existing day-ahead position.")
        if stages := report.get("fixed_day_ahead_market_comparison_eur"):
            with st.expander("Intraday auctions and continuous trading"):
                low, high = stages["improve_intraday_auctions"]
                st.write(f"Planning the intraday auctions in hindsight adds {money(low)}–{money(high)} to the auctions-only replay.")
                low, high = stages["add_continuous_in_hindsight"]
                st.write(f"Continuous trading in hindsight is worth {money(low)}–{money(high)} above the auction benchmark.")
                st.write(f"Adding continuous trading to the forecast replay changed profit by {money(stages['continuous_in_replay'])}.")
    st.caption("Hindsight can choose which modeled orders to fill. It uses the same quote prices and volume caps, "
               "with extra freedom to size trades and time the final charge correction.")
    if report["fractional_lots"]:
        st.caption("Hindsight can split trades below the market lot size. This raises the possible profit ceiling.")
    if "adaptive_eur" in totals:
        gap_range = report.get("adaptive_gap_range")
        delta = totals["adaptive_eur"] - actual
        detail = f"{'+' if delta >= 0 else '−'}€{abs(delta):,.2f} versus fixed limits"
        st.metric("Continuous policy with optimized limits", money(totals["adaptive_eur"]), detail)
        if gap_range is not None:
            st.caption(f"The optimized-limit policy was {gap_range[0]:.1%}–{gap_range[1]:.1%} below the same hindsight benchmark. "
                       "Hindsight uses one limit per contract and decision.")
        labels["adaptive_eur"] = "Optimized continuous limits"
    if report.get("uses_recorded_overnight_charge"):
        st.caption("This comparison uses the recorded opening and closing charge for each delivery day.")
    day_ahead_information(selected.with_name("day_ahead_information.json"), report)
    if len(report.get("monthly", [])) > 1:
        st.caption(f"Model training ended {report['train_end']}. Initial calibration ended {report['calibration_end']}.")
        monthly = [{"Delivery dates": f"{row['first']} to {row['last']}", "Days": row["days"],
                    "Strategy profit": money(row["strategy_eur"]),
                    "Perfect foresight": f"{money(row['foresight_feasible_eur'])}–{money(row['foresight_upper_eur'])}",
                    "Profit gap": "–".join(f"{gap:.1%}" for gap in row["gap_fraction"]) if row["gap_fraction"] else "—",
                    "Worst 10% daily average": money(row["worst_10pct_daily_eur"])} for row in report["monthly"]]
        st.dataframe(monthly, width="stretch", hide_index=True)
    daily = pd.read_csv(selected.with_name("five_market_daily.csv"))
    if fixed:
        bounds = daily_gap_attribution(daily)
        with st.expander("Profit missed by delivery date"):
            comparison = pd.DataFrame({
                "Delivery date": bounds["date"],
                "Improve intraday trades": [f"{money(lo)}–{money(hi)}" for lo, hi in zip(bounds.intraday_low_eur, bounds.intraday_high_eur)],
                "Also change day-ahead": [f"{money(lo)}–{money(hi)}" for lo, hi in zip(bounds.day_ahead_low_eur, bounds.day_ahead_high_eur)],
            })
            st.dataframe(comparison, width="stretch", hide_index=True)
    curves = daily.set_index("date")[list(labels)].rename(columns=labels).cumsum().reset_index()
    chart(px.line(curves, x="date", y=list(labels.values())), y="Cumulative after-cost profit (€)")


def auction_quote_comparison() -> None:
    paths = list((ROOT / "runs").glob("*/auction_quote_study.json"))
    paths.extend((ROOT / "runs" / "fresh_validation").glob("*/auction_quotes/auction_quote_study.json"))
    if not paths:
        return
    reports = {path: json.loads(path.read_text(encoding="utf-8")) for path in paths}
    paths.sort(key=lambda path: (reports[path]["last"], reports[path]["days"], reports[path]["curve_band_eur_mwh"] is None),
               reverse=True)

    def label(path):
        report = reports[path]
        band = report["curve_band_eur_mwh"]
        depth = f" · €{band:g}/MWh curve depth" if band is not None else ""
        return f"{report['first']} to {report['last']}{depth}"

    st.subheader("Choosing auction bid limits and quantities together")
    path = st.selectbox("Auction bid comparison", paths, format_func=label)
    report = reports[path]
    fixed, adaptive, gap = st.columns(3)
    totals = report["totals"]
    fixed.metric("Profit with fixed limits", money(totals["fixed_eur"]))
    adaptive.metric("Profit with optimized limits", money(totals["adaptive_eur"]), f"{report['adaptive_gain_eur']:+,.2f} €")
    deviation = report["adaptive_gap_upper_fraction"]
    fixed_gap = report["fixed_gap_upper_fraction"]
    difference = f"{(deviation - fixed_gap) * 100:+.2f} pp" if deviation is not None and fixed_gap is not None else None
    gap.metric("Optimized bids gap to hindsight", f"{deviation:.1%}" if deviation is not None else "—", difference,
               delta_color="inverse", help="The change in percentage points uses the same hindsight ceiling for both strategies.")
    tail = report["worst_10pct_daily_eur"]
    st.caption(f"Average on the worst 10% of days was {money(tail['fixed_eur'])} with fixed limits and "
               f"{money(tail['adaptive_eur'])} with optimized limits. The hindsight ceiling uses the same day-ahead schedule, "
               "bid limits available to the optimizer, and modeled execution rules, with divisible order sizes.")
    daily = pd.read_csv(path.with_name("auction_quote_daily.csv"))
    daily["cumulative_gain_eur"] = (daily["adaptive_eur"] - daily["fixed_eur"]).cumsum()
    chart(px.line(daily, x="date", y="cumulative_gain_eur", markers=True), y="Cumulative change from fixed limits (€)")


def energy_tax_comparison() -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((ROOT / "runs").glob("*/five_market_revenue_tax.json"))}
    if not reports:
        return
    paths = sorted(reports, key=lambda path: (reports[path]["last"], not reports[path]["fractional_lots"]), reverse=True)

    def report_label(path):
        report = reports[path]
        lots = "Divisible intraday lots" if report["fractional_lots"] else "Standard intraday lots"
        return f"{report['first']} to {report['last']} · {lots}"

    st.subheader("Energy profit with tax and grid tolls")
    selected = paths[0] if len(paths) == 1 else st.selectbox("Energy tax and toll test", paths, format_func=report_label)
    report = reports[selected]
    st.caption(f"{report['first']} to {report['last']} · {report['days']} comparable days across the five energy markets")
    if report.get("train_end") and report.get("calibration_end"):
        st.caption(f"Forecast training cutoff {report['train_end']} · Calibration cutoff {report['calibration_end']}")
    if report.get("max_daily_baseline_difference_eur", 0.) >= .01:
        st.caption(f"The original case differs from the saved replay by up to {money(report['max_daily_baseline_difference_eur'])} per day.")
    for column, result in zip(st.columns(len(report["comparison"])), report["comparison"], strict=True):
        gap = result["gap_fraction"]
        lower, upper = result["foresight_feasible_eur"], result["foresight_upper_eur"]
        column.metric(f"{result['case']} profit", money(result["strategy_eur"]))
        column.caption(f"Perfect foresight {money(lower)}–{money(upper)}")
        charges = result["charges"]
        column.caption(f"Revenue tax {charges['revenue_tax_fraction']:.1%} · "
                       f"€{charges['import_toll_eur_mwh']:.2f}/MWh charged · €{charges['export_toll_eur_mwh']:.2f}/MWh discharged")
        if gap is not None:
            column.caption(f"Profit gap {gap[0]:.1%}–{gap[1]:.1%}")
            column.caption(f"Share of perfect-foresight profit {1 - gap[1]:.1%}–{1 - gap[0]:.1%}")
    if report["fractional_lots"]:
        st.caption("The perfect-foresight benchmark uses divisible intraday lots.")
    st.caption("Ranges use the best plan found and the solver’s upper bound. " + report["revenue_basis"] + ".")


def auction_forecast_holdout() -> None:
    path = ROOT / "runs" / "auction_stack_frozen_sep_oct" / "four_auction_holdout.json"
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    st.subheader("Four-auction forecast comparison")
    period = st.selectbox("Auction forecast test dates", list(report["periods"]))
    entry = report["periods"][period]
    st.caption(f"{entry['days']} days · Day-ahead and IDA1–3 · All strategies use the same auction rules and costs.")
    names = {"original": "Original forecast", "anchored": "Price-reference forecast", "monthly": "Monthly retraining"}
    labels = {key: label for key, label in names.items() if key in entry["profit_eur"]}
    for column, (key, label) in zip(st.columns(len(labels)), labels.items(), strict=True):
        gap_low, gap_high = entry["gap_fraction"][key]
        column.metric(label, money(entry["profit_eur"][key]), f"{gap_low:.1%}–{gap_high:.1%} below perfect foresight", delta_color="off")
        column.caption(f"Average on the worst 10% of days {money(entry['worst_10pct_daily_eur'][key])}")
    lower, upper = (money(entry[key]) for key in ("foresight_feasible_eur", "foresight_upper_eur"))
    st.caption(f"Perfect foresight for the four auctions {lower}–{upper}. Continuous trading and balancing are outside this comparison.")
    daily = pd.read_csv(path.with_name("four_auction_daily.csv"))
    selected = daily.loc[daily["date"].between(entry["first"], entry["last"]), ["date", *labels]].copy()
    selected[list(labels)] = selected[list(labels)].cumsum()
    chart(px.line(selected.rename(columns=labels), x="date", y=list(labels.values())), y="Cumulative after-cost profit (€)")


def auction_policy_comparison(filename, title, names) -> None:
    reports = {path: json.loads(path.read_text(encoding="utf-8"))
               for path in (ROOT / "runs").rglob(filename)}
    if not reports:
        return
    with st.expander(title, expanded=True):
        def period_label(path):
            report = reports[path]
            dates = " to ".join(report["dates"])
            if filename == "auction_learning_comparison.json":
                results = report["results"]
                if "da_forecast_agreement" in results:
                    return f"{dates} · Adaptive day-ahead forecasts"
                if "da_trade_timing_risk" in results:
                    return f"{dates} · Day-ahead trade timing"
                if "da_recent_fit" in results:
                    return f"{dates} · Refreshed day-ahead forecasts"
                if "ida1_charge_guard" in results:
                    return f"{dates} · IDA1 charge guard"
                if "ida1_fixed_adjustment" in results:
                    return f"{dates} · IDA1 fixed rule"
                study = "Four-auction review and LSMC" if "lsmc" in results else "Earlier IDA2 and IDA3 review"
                return f"{dates} · {study}"
            return dates

        periods = sorted(reports, key=lambda path: (reports[path]["days"], reports[path]["dates"],
                                                    "lsmc" in reports[path]["results"]), reverse=True)
        selected = st.selectbox("Replay dates", periods, format_func=period_label, key=f"{filename}-period")
        report = reports[selected]
        markets = ", ".join("Day-ahead" if name == "DA" else name for name in report["markets"])
        lower, upper = map(money, report["perfect_foresight_eur"])
        st.caption(f"{markets} · {report['days']} days · Perfect foresight {lower}–{upper}. "
                   "Fills and after-cost profits are simulated.")
        rows = []
        for name, result in report["results"].items():
            gap_low, gap_high = result["gap_percent"]
            rows.append({"Strategy": names.get(name, name), "Net profit": result["net_profit_eur"],
                         "Change vs current": result["gain_eur"], "Gap to perfect foresight": f"{gap_low:.2f}%–{gap_high:.2f}%",
                         "Worst 10% of days": result["worst_10pct_inventory_adjusted_eur"],
                         "Months with higher profit": result["positive_months"]})
            if "runtime_seconds" in result:
                rows[-1]["Replay time (s)"] = result["runtime_seconds"]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, column_config={
            "Net profit": st.column_config.NumberColumn(format="€%.2f"),
            "Change vs current": st.column_config.NumberColumn(format="€%.2f"),
            "Worst 10% of days": st.column_config.NumberColumn(format="€%.2f",
                                                               help="Average daily profit, including the value of carried charge."),
        })
        policies = [name for name in report["results"] if name != "current"]
        rule = st.selectbox("Strategy for monthly comparison", policies, index=len(policies) - 1,
                            format_func=lambda name: names.get(name, name), key=f"{filename}-monthly-rule")
        monthly = pd.Series(report["results"][rule]["monthly_gain_eur"], name="change_eur").rename_axis("month").reset_index()
        monthly["outcome"] = monthly["change_eur"].ge(0).map({True: "Gain", False: "Loss"})
        figure = px.bar(monthly, x="month", y="change_eur", color="outcome",
                        color_discrete_map={"Gain": "#167d70", "Loss": "#a4454d"})
        chart(figure, x="Delivery month", y="Monthly change vs current (€)", height=260)


def auction_inventory_comparison() -> None:
    names = {"current": "Current strategy", "ida2-import-offsets": "IDA2 charge offsets",
             "ida3-evening-offsets-directional": "IDA3 evening charge and recovery", "combined": "Both rules"}
    auction_policy_comparison("auction_rule_comparison.json", "IDA2 and IDA3 bidding rules", names)


def auction_opportunity_diagnosis() -> None:
    periods = sorted((ROOT / "runs").rglob("auction_opportunity_diagnosis.json"))
    if not periods:
        return
    reports = {path: json.loads(path.read_text(encoding="utf-8")) for path in periods}
    with st.expander("Where the optimizer missed profit"):
        selected = st.selectbox("Diagnostic dates", periods, index=len(periods) - 1,
                                format_func=lambda path: " to ".join(reports[path]["dates"]))
        report = reports[selected]
        st.caption(f"{report['days']} days · Current strategy {money(report['control_eur'])}. "
                   "Each test uses hindsight for one change at a time.")
        tabs = st.tabs(["Auction information", "Day-ahead prices and overnight charge"])
        with tabs[0]:
            names = {"price": "Clearing price", "liquidity": "Available volume", "execution": "Executable fills",
                     "both": "Price and executable fills"}
            rows = pd.DataFrame(report["auction_gates"])
            rows["Information"] = rows["probe"].map(names)
            rows["Market"] = rows["market"].replace({"DA": "Day-ahead"})
            chart(px.bar(rows, x="Market", y="gain_eur", color="Information", barmode="group"),
                  x="Market", y="Change vs current (€)", height=320)
        with tabs[1]:
            names = {"level": "Daily price level", "shape": "Within-day price shape", "price": "All day-ahead prices",
                     "price_flexible_overnight": "All prices and flexible overnight charge"}
            rows = pd.DataFrame(report["day_ahead_factors"])
            rows["Information"] = rows["probe"].map(names)
            chart(px.bar(rows, x="gain_eur", y="Information", orientation="h"),
                  x="Change vs current (€)", y="Information", height=280)


def profit_gap() -> None:
    names = {"current": "Current strategy", "fixed_adjustment": "Fixed adjustment", "reviewer": "Learned bid reviewer",
             "ida1_fixed_adjustment": "IDA1 fixed adjustment", "ida1_charge_guard": "IDA1 charge guard",
             "ida1_sized_guard": "IDA1 smaller bids with charge guard",
             "joint_scenarios": "Joint scenarios only",
             "lsmc": "LSMC", "combined": "LSMC and bid reviewer",
             "da_recent_fit": "Refreshed median", "da_recent_shape": "Refreshed within-day shape",
             "da_current_risk": "Original scenarios with downside control",
             "da_recent_risk": "Refreshed scenarios with downside control", "da_blended_risk": "Blended forecast with downside control",
             "da_plain_timing_risk": "Ordinary price shape with downside control", "da_trade_timing_median": "Trading-weighted price shape",
             "da_trade_timing_risk": "Trading-weighted shape with downside control",
             "da_recent_error_risk": "Recent forecast-error correction", "da_context_error_risk": "Corrections from similar market days",
             "da_forecast_agreement": "Agreement between forecasts"}
    auction_opportunity_diagnosis()
    auction_policy_comparison("auction_learning_comparison.json", "Auction bidding models", names)
    auction_inventory_comparison()
    energy_tax_comparison()
    auction_quote_comparison()
    five_market_hindsight()
    auction_forecast_holdout()
    path = ROOT / "runs" / "auction_gap_november" / "gap.json"
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        values = pd.DataFrame.from_dict(report["summary"], orient="index")
        current = values.at[GAP_CURRENT, "profit_eur"]
        tight = values.at[COORDINATED_ORACLE, "profit_eur"]
        ideal = values.at[GAP_IDEAL, "profit_eur"]
        st.caption(f"{report['test_start']} to {report['test_end']} · All four auctions · Starting forecast: "
                   f"{report['day_ahead_strategy']}")
        metrics = st.columns(3)
        metrics[0].metric("Simulated profit", money(current))
        metrics[1].metric("Gap to hindsight with battery limits", money(tight - current))
        metrics[2].metric("Extra gap from looser inventory rules", money(ideal - tight))
        st.dataframe(values, width="stretch", column_config={
            "profit_eur": st.column_config.NumberColumn("Net profit", format="€%.2f"),
            "change_eur": st.column_config.NumberColumn("Change vs current trading policy", format="€%.2f"),
        })
        st.caption("The tests that supply true prices keep the current bidding rules. Planning together in hindsight "
                   "also knows which volumes are available and can choose all trades jointly. These are separate tests.")
    else:
        st.info("Run the auction gap study to see the effect of price information and coordinated planning.")

    paths = list((ROOT / "runs").glob("*/coordination.json"))
    for name in ("inventory", "tree", "day_ahead_tree", "calibration"):
        paths.extend((ROOT / "runs" / "fresh_validation").glob(f"*/{name}/coordination.json"))
    if paths:
        st.subheader("Trading changes tested with forecasts")
        reports = {path: json.loads(path.read_text(encoding="utf-8")) for path in paths}
        paths = sorted(reports, key=lambda item: (reports[item]["test_end"], item.name), reverse=True)

        def label(item):
            entry = reports[item]
            name = {"quotes": "Price limits", "curve": "Order curve stress test", "recourse": "Plan bids for the next auction",
                    "tree": "Joint auction bid sizing", "day-ahead-tree": "Intraday planning at day-ahead",
                    "calibration": "Recent price calibration"}.get(
                entry.get("test"), "Plan for later auctions",
            )
            if entry.get("test") == "inventory":
                name = f"{entry['max_terminal_error_mwh']:g} MWh charge tolerance"
            if entry.get("test") == "curve":
                name = f"{entry['max_terminal_error_mwh']:g} MWh tolerance"
            if "price_band_eur_mwh" in entry:
                name += f" · €{entry['price_band_eur_mwh']:g}/MWh order curve band"
            if entry.get("stressed_liquidity"):
                name += f" · {entry['volume_share']:.2%} volume cap"
            if any("published_history" in item.get("Fixed calibration", {})
                   for item in entry.get("forecast_scores", {}).values()):
                name += " · Checked report times"
            return f"{name} · {entry['test_start']} to {entry['test_end']}"

        selected = st.selectbox("Trading test", paths, format_func=label)
        result = reports[selected]
        if result.get("stressed_liquidity"):
            st.caption(f"Both policies use a fill cap of {result['volume_share']:.2%} of the opposite side’s cleared volume.")
        if "price_band_eur_mwh" in result:
            st.caption(f"Both policies cap simulated fills by the published simple-order volume within "
                       f"€{result['price_band_eur_mwh']:g}/MWh of the clearing price. This is a stress test of available volume.")
        if result.get("test") in ("inventory", "curve"):
            st.caption(f"The test raises the maximum end-of-day charge difference from "
                       f"{result.get('base_terminal_error_mwh', 2):g} to "
                       f"{result['max_terminal_error_mwh']:g} MWh. This allows larger trades and can increase the cost of restoring charge.")
        elif result.get("test") == "recourse":
            st.caption("Before each of the first two intraday auctions, the policy compares keeping, reducing or skipping "
                       "the order. It uses a forecast of the next auction and tests how partial fills could affect it.")
        elif result.get("test") == "tree":
            st.caption("Both policies start from the same day-ahead schedule. The new policy sizes bids at IDA1 and IDA2 "
                       "using correlated forecasts for the remaining auctions. The same-schedule hindsight case uses "
                       "realized prices and volume and ends the day without imbalance.")
        elif result.get("test") == "day-ahead-tree":
            st.caption("Both scenario-based schedules use the same day-ahead prices and risk settings. One also models future "
                       "intraday trades. Every replay resizes its orders at the actual auction gates.")
            status = " · ".join(f"{name} {count}" for name, count in result["solve_status"].items())
            st.caption(f"{result['planning_seconds']:g} seconds per planning solve · {status}")
        elif result.get("test") == "calibration":
            st.caption(f"The same price models and bidding rules run both ways. Recent calibration uses the last "
                       f"{result['calibration_window_days']} days and checks each auction’s publication time.")
            scores = pd.DataFrame([
                {"Auction": market, "Calibration": label, **metrics}
                for market, methods in result["forecast_scores"].items() for label, metrics in methods.items()
            ])
            columns = ["Auction", "Calibration", "q10_q90_coverage", "q10_q90_mean_width_eur_mwh",
                       "median_mae_eur_mwh", "pinball_eur_mwh"]
            st.dataframe(scores[columns], hide_index=True, width="stretch", column_config={
                "q10_q90_coverage": st.column_config.NumberColumn("80% interval coverage", format="percent"),
                "q10_q90_mean_width_eur_mwh": st.column_config.NumberColumn("Mean interval width (€/MWh)", format="%.2f"),
                "median_mae_eur_mwh": st.column_config.NumberColumn("Median forecast MAE (€/MWh)", format="%.2f"),
                "pinball_eur_mwh": st.column_config.NumberColumn("Quantile loss (€/MWh)", format="%.2f"),
            })
            publication_audit({market: methods["Fixed calibration"] for market, methods in result["forecast_scores"].items()})
        elif result.get("test") == "quotes":
            st.caption("Both policies start with the same day-ahead schedule. The new policy sets buy and sell limits "
                       "from the forecast range. Actual fills depend on the market outcome.")
        else:
            st.caption("Both policies start from the same price forecast and use the same intraday bidding rules. "
                       "The test changes how the day-ahead schedule plans for later trades.")
        for window, data in result["summary"].items():
            st.caption(window)
            summary = pd.DataFrame.from_dict(data, orient="index")
            columns = ["profit_eur", "gain_eur", "worst_10pct_eur"]
            if "imbalance_mwh" in summary:
                columns.append("imbalance_mwh")
            if "fixed_schedule_oracle_gap_eur" in summary:
                columns.extend(("fixed_schedule_oracle_gap_eur", "fixed_schedule_oracle_capture"))
            if result.get("test") == "day-ahead-tree" and not result.get("stressed_liquidity"):
                columns.append("capture")
            st.dataframe(summary[columns], width="stretch", column_config={
                "profit_eur": st.column_config.NumberColumn("Net profit", format="€%.2f"),
                "gain_eur": st.column_config.NumberColumn("Change vs current schedule", format="€%.2f"),
                "worst_10pct_eur": st.column_config.NumberColumn("Average on worst 10% of days", format="€%.2f"),
                "imbalance_mwh": st.column_config.NumberColumn("Total imbalance (MWh)", format="%.2f"),
                "fixed_schedule_oracle_gap_eur": st.column_config.NumberColumn("Same-schedule hindsight gap", format="€%.2f"),
                "fixed_schedule_oracle_capture": st.column_config.NumberColumn("Share of same-schedule hindsight", format="percent"),
                "capture": st.column_config.NumberColumn("Share of balanced hindsight", format="percent"),
            })
        if result.get("test") in ("inventory", "curve"):
            daily = pd.read_csv(selected.with_name("daily.csv"))
            if "imbalance_mwh" in daily:
                extra_cost = st.slider("Extra cost to restore charge (€/MWh)", 0, 100, 0, step=5,
                                       key="gap_extra_recovery_cost")
                simulated = daily.loc[~daily["strategy"].eq(DAY_AHEAD_PERFECT)].copy()
                simulated["adjusted_eur"] = simulated["net_eur"] - extra_cost * simulated["imbalance_mwh"]
                adjusted = simulated.groupby("strategy")["adjusted_eur"].agg(["sum", tail_mean])
                adjusted["gain_eur"] = adjusted["sum"] - adjusted.at[DAY_AHEAD_CURRENT, "sum"]
                st.caption("This adds the same fee to each policy’s modeled imbalance volume.")
                st.dataframe(adjusted, width="stretch", column_config={
                    "sum": st.column_config.NumberColumn("Profit after extra cost", format="€%.2f"),
                    "tail_mean": st.column_config.NumberColumn("Average on worst 10% of days", format="€%.2f"),
                    "gain_eur": st.column_config.NumberColumn("Change vs current schedule", format="€%.2f"),
                })
    readiness = ROOT / "runs" / "fresh_validation" / "readiness.json"
    if readiness.exists():
        report = json.loads(readiness.read_text(encoding="utf-8"))
        st.subheader("Fresh replay data")
        if report["test_executed"]:
            st.caption(f"Fresh comparison completed through {report['replay_ready_through']}.")
        st.dataframe(pd.DataFrame([{"Delivery date": row["date"],
                                    "Status": "Ready" if row["ready"] else ", ".join(row["missing"])}
                                   for row in report["coverage"]]), hide_index=True, width="stretch")


def settlement_audit() -> None:
    files = sorted((ROOT / "runs").glob("*/settlement_audit.json"), key=lambda path: path.parent.name)
    if not files:
        st.info("Save a settlement audit in a folder under runs to view it here.")
        return
    selected = st.selectbox("Settlement audit", files, format_func=lambda path: path.parent.name)
    ledger = selected.with_name("settlement_comparison.csv")
    try:
        report = json.loads(selected.read_text(encoding="utf-8"))
        data = read_csv(ledger, ledger.stat().st_mtime_ns, report.get("comparison_sha256"))
    except (OSError, ValueError) as error:
        st.error(f"Could not open the settlement audit. {error}")
        return

    labels = {
        "net_profit_after_wear_eur": "Net profit after wear", "net_adjustment_eur": "Net settlement adjustments",
        "scheduled_mwh": "Scheduled energy", "deviation_mwh": "Energy imbalance", "energy_market_eur": "Energy trading cash after fees",
        "imbalance_eur": "Imbalance cash", "grid_charge_eur": "Grid charges", "energy_tax_eur": "Energy taxes",
        "final_import_fee_eur": "Scheduled import fees", "reserve_eur": "aFRR capacity payments",
        "activation_eur": "aFRR activation payments", "net_afrr_eur": "aFRR cash after penalties",
    }
    metrics = [name for name in labels if name in report["totals"]]
    if data.empty or not metrics:
        st.info("This audit has no settlement intervals to compare.")
        return
    local = data["delivery_utc"].dt.tz_convert(MADRID)
    data = data.assign(Delivery=local.dt.strftime("%Y-%m-%d %H:%M %Z"), Date=local.dt.strftime("%Y-%m-%d"))
    dates = sorted(data["Date"].unique())
    st.caption(f"{dates[0]} to {dates[-1]} · {len(data):,} quarter-hours · Madrid delivery time")
    if report.get("missing_intervals_between_first_and_last"):
        st.warning(f"The audit period has {report['missing_intervals_between_first_and_last']:,} missing intervals.")
    elif report.get("verified_delivery_period"):
        st.caption("The audit verified coverage for the requested delivery dates.")
    left, right = st.columns(2)
    field = left.selectbox("Settlement component", metrics, format_func=labels.get)
    day = right.selectbox("Delivery date", ["Full period", *dates])
    rows = data if day == "Full period" else data.loc[data["Date"].eq(day)]
    columns = {f"{field}_statement": "Statement", f"{field}_modeled": "Reconstructed", f"{field}_difference": "Difference"}
    view = rows[["delivery_utc", "Delivery", "Date", *columns]].rename(columns=columns)
    currency = field.endswith("_eur")
    unit, decimals = ("€", 2) if currency else ("MWh", 3)
    precision = .005 if currency else .0005
    for column, label, amount in zip(st.columns(3), ("Statement", "Reconstructed", "Total absolute difference"),
                                     (*view[["Statement", "Reconstructed"]].sum(), view["Difference"].abs().sum()), strict=True):
        column.metric(label, f"{amount:,.{decimals}f} {unit}")
    if day == "Full period":
        daily = view["Difference"].abs().groupby(view["Date"]).sum().rename("Absolute difference").reset_index()
        chart(px.bar(daily, x="Date", y="Absolute difference"), y=f"Absolute difference ({unit})", height=270)
    else:
        chart(px.bar(view, x="delivery_utc", y="Difference", hover_data=["Delivery"]),
              x="Delivery time (UTC)", y=f"Statement minus reconstructed ({unit})", height=270)
    show_all = st.checkbox("Show all intervals", value=False)
    visible = view if show_all else view.loc[view["Difference"].abs().ge(precision)]
    if visible.empty:
        st.caption("No interval differences at the displayed precision.")
    else:
        st.dataframe(visible[["Delivery", "Statement", "Reconstructed", "Difference"]], hide_index=True, width="stretch",
                     column_config={name: st.column_config.NumberColumn(f"{name} ({unit})", format=f"%.{decimals}f")
                                    for name in columns.values()})


def main() -> None:
    st.set_page_config(page_title="BESS Optimizer | Spain", page_icon="⚡", layout="wide")
    st.title("BESS Optimizer")
    st.caption("Mainland Spain · Auction data and battery dispatch")
    section = st.radio(
        "Dashboard section",
        ["Performance", "Dispatch", "Auction explorer", "Balancing", "Weather test", "Day-ahead study", "Profit gap", "Run details", "Settlement"],
        horizontal=True, label_visibility="collapsed",
    )
    options = sorted((ROOT / "runs").glob("*/run.json"))
    current = [path for path in options if json.loads(path.read_text(encoding="utf-8")).get("planning", {}).get("lookahead_days") == 2]
    if current and not st.sidebar.checkbox("Include historical runs", value=False):
        options = current
    if not options and section in ("Performance", "Dispatch", "Run details"):
        st.info("Run the day-ahead backtest to see battery performance.")
    if options and section != "Settlement":
        with st.sidebar:
            labels = {"two_day_day_ahead": "Day-ahead, two-day lookahead (full year)",
                      "day_ahead": "Day-ahead · Fixed calibration", "day_ahead_rolling": "Day-ahead · Rolling calibration",
                      "ida1": REPLAY, "day_ahead_november": "Day-ahead · November holdout",
                      "ida1_recovery_november": "IDA1 recovery costs · November holdout",
                      "ida1_recovery_development": "IDA1 recovery costs · August–October development",
                      "auction_stack_november": "All auctions · November comparison",
                      "auction_stack_november_inventory_cap": "All auctions · November with 2 MWh inventory tolerance",
                      "auction_stack_november_lower_liquidity": "All auctions · November with lower modeled liquidity",
                      "auction_stack_development": "All auctions · August–October development",
                      "auction_stack_development_inventory_cap": "All auctions · August–October with 2 MWh inventory tolerance",
                      "continuous_august": "Continuous recovery · August transaction replay",
                      "continuous_recovery_july": "Continuous recovery · July afternoon orders",
                      "continuous_recovery_july_near_gate": "Continuous recovery · July near market close",
                      "rolling_continuous_july": "Rolling continuous trading · July",
                      "rolling_continuous_august": "Rolling continuous trading · August 1–16",
                      "rolling_continuous_august_sessions": "Rolling continuous trading · August 1–16 · Both session files",
                      "rolling_continuous_august_extended": "Rolling continuous trading · August 1–26"}
            indices = {path.parent.name: i for i, path in enumerate(options)}
            preferred = next((indices[key] for key in ("two_day_day_ahead", "day_ahead", "auction_stack_november", "ida1_recovery_november", "ida1")
                              if key in indices), 0)
            selected = st.selectbox("Backtest", options, index=preferred, key="backtest",
                                    format_func=lambda path: labels.get(path.parent.name, path.parent.name))
        metadata = json.loads(selected.read_text(encoding="utf-8"))
        rolling = "rolling_continuous" in metadata
        stack = metadata.get("auction_stack", {}).get("strategies")
        intraday = stack is not None or "ida1_assumptions" in metadata
        strategies = (stack or [*metadata.get("ida1_bid_policies", [REPLAY]), BASELINE]) if intraday else (
                      ["Median forecast", "Stochastic", "Stochastic + gas", "Previous week", "Perfect foresight"])
        strategy = st.sidebar.selectbox("Strategy", strategies, key=f"strategy_{selected.parent.name}")
        if section in ("Performance", "Dispatch"):
            dispatch_path = selected.parent / "dispatch.csv"
            data = read_csv(dispatch_path, dispatch_path.stat().st_mtime_ns)
        if section == "Performance":
            summary_path = ROOT / "runs" / "two_day_results" / "summary.csv"
            comparison_path = summary_path.with_name("comparison.csv")
            if comparison_path.is_file():
                with st.expander("Full-year one-day and two-day comparison", expanded=True):
                    comparison = pd.read_csv(comparison_path)
                    comparison["foresight_eur"] = [f"{low:,.2f}" if abs(high - low) < .02 else f"{low:,.2f}-{high:,.2f}"
                        for low, high in zip(comparison.foresight_feasible_eur, comparison.foresight_upper_eur, strict=True)]
                    st.dataframe(comparison[["markets", "one_day_eur", "two_day_eur", "foresight_eur",
                                             "one_day_capture_percent", "two_day_capture_percent"]],
                        hide_index=True, width="stretch", column_config={
                            "markets": "Markets", "one_day_eur": st.column_config.NumberColumn("One-day (EUR)", format="%.2f"),
                            "two_day_eur": st.column_config.NumberColumn("Two-day (EUR)", format="%.2f"),
                            "foresight_eur": "Shared perfect foresight (EUR)",
                            "one_day_capture_percent": "One-day capture (%)", "two_day_capture_percent": "Two-day capture (%)"})
                    st.caption("One-day resets charge daily; two-day carries charge overnight. Both use the same dates, "
                               "market availability, battery limits, costs and full-period foresight reference. "
                               "Ranges cover optimization gaps and the tested aFRR activation orders.")
            elif summary_path.is_file():
                with st.expander("Full-year results with two-day lookahead", expanded=True):
                    summary = pd.read_csv(summary_path)
                    st.dataframe(summary[["markets", "strategy_eur", "foresight_feasible_eur", "foresight_upper_eur", "capture_percent"]],
                        hide_index=True, width="stretch", column_config={
                            "markets": "Markets", "strategy_eur": st.column_config.NumberColumn("Strategy (EUR)", format="%.2f"),
                            "foresight_feasible_eur": st.column_config.NumberColumn("Foresight feasible (EUR)", format="%.2f"),
                            "foresight_upper_eur": st.column_config.NumberColumn("Foresight upper bound (EUR)", format="%.2f"),
                            "capture_percent": "Capture (%)"})
                    st.caption("One year of delivery, with overnight charge carried between days. "
                               "Foresight uses the same market availability, battery limits and costs. "
                               "Ranges cover remaining optimization gaps and the tested aFRR activation orders.")
            st.caption(f"{metadata['market']} · {metadata['test_start']} to {metadata['test_end']} · "
                       f"{metadata['battery']['export_mw']:g} MW / {metadata['battery']['usable_mwh']:g} MWh")
            if rolling:
                st.caption("Orders are replayed against historical trades. Continuous prices and liquidity use earlier trade prints.")
                if metadata["rolling_continuous"].get("prior_session_tape"):
                    st.caption("Includes trades from the preceding OMIE session when its archive is available.")
            elif stack:
                st.caption("Simulated fills. P&L includes modeled wear, fees and residual imbalance settlement.")
            elif intraday:
                st.caption("Simulated IDA1 fills. P&L includes modeled wear, trading fees and imbalance settlement. "
                           "Asset-specific taxes and charges require validation.")
            else:
                st.caption("Price-taker replay. P&L includes modeled wear and configured fees. "
                           "Asset-specific taxes and settlement charges still need validation.")
            performance(data, strategy, intraday, stack, metadata.get("auction_stack"), rolling=rolling)
        elif section == "Dispatch":
            order_file = selected.with_name("orders.csv")
            orders = read_csv(order_file, order_file.stat().st_mtime_ns) if rolling else None
            dispatch_day(data, strategy, metadata, orders)
        elif section == "Run details":
            st.subheader("Forecast scores")
            scores = pd.DataFrame.from_dict(metadata["forecast_scores"], orient="index").drop(
                columns=["published_history", "fundamental_availability"], errors="ignore",
            ).rename(index={
                "without_gas": "Without gas", "with_gas": "With gas",
            })
            st.dataframe(scores, width="stretch", column_config={
                "pinball_eur_mwh": st.column_config.NumberColumn("Mean pinball loss (€/MWh)", format="%.2f"),
                "median_mae_eur_mwh": st.column_config.NumberColumn("Median forecast MAE (€/MWh)", format="%.2f"),
                "q10_q90_coverage": st.column_config.NumberColumn("80% interval coverage", format="percent"),
            })
            publication_audit(metadata["forecast_scores"])
            if history := metadata.get("published_history"):
                st.caption(f"Day-ahead reports available by the cutoff covered {history['training_days']} training days "
                           f"and {history['calibration_days']} calibration days. Excluded "
                           f"{history['excluded_training_days']} training and {history['excluded_calibration_days']} calibration days.")
            if availability := metadata.get("fundamental_availability", {}).get("test"):
                count = availability["intervals"]
                st.caption(f"Forecast receipts before the day-ahead gate covered {availability['demand_d1']:,}/{count:,} "
                           f"demand, {availability['wind_d1']:,}/{count:,} wind, and "
                           f"{availability['solar_d1']:,}/{count:,} solar intervals.")
            st.subheader("Battery and costs")
            fields = ("battery", "costs", "solver", "forecast_mode", "day_ahead_forecast_mode", "price_anchor_model", "rolling_calibration")
            fields += (("auction_stack", "continuous_recovery", "rolling_continuous") if stack else
                       ("ida1_assumptions", "ida1_recovery_model") if intraday else ("scenarios", "risk_weight"))
            st.json({key: metadata[key] for key in fields if key in metadata})
            if metadata.get("planning", {}).get("carry_soc"):
                st.caption("Two-day lookahead: commit one delivery day and carry its closing charge into the next. "
                           "The full evaluation ends at the configured charge target.")
            else:
                st.caption("Historical run: its original horizon and charge-target settings are retained.")
    if section == "Auction explorer":
        auction_explorer()
    elif section == "Balancing":
        balancing_screen()
    elif section == "Weather test":
        weather_experiment()
    elif section == "Day-ahead study":
        day_ahead_fill_studies()
        overnight_market_study()
        day_ahead_horizon()
        stack_study()
        day_ahead_study()
    elif section == "Profit gap":
        profit_gap()
        continuous_forecast_study()
        wear_sensitivity()
    elif section == "Settlement":
        settlement_audit()


if __name__ == "__main__":
    main()
