"""Owner view of a verified day-ahead shadow plan."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.pilot.schedule import plan_status, read_schedule, settled_plan


def schedule_review(path):
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
        schedule = read_schedule(plan)
        health = plan_status(plan, pd.Timestamp.now(tz="UTC"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        st.error(f"Schedule unavailable. {error}")
        return
    st.caption(f"Day-ahead shadow schedule · {plan['delivery_date']} · Spain mainland · Two-day lookahead")
    messages = {"auction_closed": "The auction gate has closed. Use this schedule for historical review.",
                "forecast_stale": "The forecast is stale. Refresh inputs and rebuild the schedule.",
                "future_snapshot": "The forecast snapshot is dated in the future."}
    if health["status"] in messages:
        st.warning(messages[health["status"]])
    st.caption(f"Forecast snapshot {plan['as_of_utc']} · Auction gate {plan['expires_utc']}")
    net, opening, closing = st.columns(3)
    net.metric("Forecast net profit", f"€{plan['expected_net_eur']:,.2f}")
    opening.metric("Projected opening charge", f"{plan['battery']['initial_soc_mwh']:.2f} MWh")
    closing.metric("Projected closing charge", f"{plan['closing_soc_mwh']:.2f} MWh")
    if plan.get("adverse_net_eur") is not None:
        st.metric("Net profit under adverse prices", f"€{plan['adverse_net_eur']:,.2f}",
                  f"€{plan['adverse_price_eur_mwh']:g}/MWh dearer purchases and cheaper sales", delta_color="off")
    plots = schedule.assign(import_mw=-4 * schedule.imported_mwh, export_mw=4 * schedule.exported_mwh)
    power, charge = st.columns(2)
    power.subheader("Scheduled power (MW)")
    power.line_chart(plots, x="delivery_utc", y=["import_mw", "export_mw"])
    charge.subheader("State of charge (MWh)")
    charge.line_chart(plots, x="delivery_utc", y="soc_mwh")
    st.subheader("Schedule")
    st.dataframe(schedule, hide_index=True)
    st.download_button("Download shadow schedule CSV", schedule.to_csv(index=False), "shadow-schedule.csv", "text/csv")
    with st.expander("Input and solve checks"):
        source = health["opening_soc_source"]
        if source["kind"] == "prior_shadow_plan":
            st.write(f"Opening charge carries the verified projection for {source['delivery_date']}.")
        else:
            st.write("Opening charge uses the operator's projection.")
        st.write(f"Oldest forecast received {plan['oldest_forecast_received_utc']}. "
                 f"Forecast age limit {plan['max_forecast_age_hours']:g} hours.")
        st.write(f"{plan['schedule_intervals']} scheduled intervals and {plan['planning_intervals']} planning intervals. "
                 f"Validation checked power, charge and expected cash. {plan['solver']} replay took {plan['runtime_seconds']:.2f} seconds.")
    st.subheader("Clearing review")
    clearing = st.file_uploader("Upload clearing prices CSV", type="csv")
    if clearing is not None:
        try:
            actual = settled_plan(plan, clearing.getvalue())
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not value the shadow schedule. {error}")
        else:
            cash = actual.shadow_net_eur.sum()
            difference = cash - plan["expected_net_eur"]
            st.metric("Clearing-valued net profit", f"€{cash:,.2f}", f"€{difference:+,.2f} versus forecast")
            st.download_button("Download modeled settlement CSV", actual.to_csv(index=False), "shadow-settlement.csv", "text/csv")


def portfolio_review(path):
    cash_columns = [f"cash_{market}" for market in MARKET_CASH_FIELDS]
    keys = ["date", "mode", "variant", "export_first"]
    try:
        data = pd.read_csv(path, usecols=[*keys, *cash_columns, "net_eur", "verified"])
        data["date"] = pd.to_datetime(data.date, format="%Y-%m-%d")
        if (data.empty or data[keys].isna().any().any() or data.duplicated(keys).any() or not data.verified.eq(True).all()
                or not data.export_first.isin([True, False]).all()
                or not np.isfinite(data[[*cash_columns, "net_eur"]]).all().all()
                or not np.allclose(data[cash_columns].sum(axis=1), data.net_eur, atol=.02, rtol=0)):
            raise ValueError("Every portfolio case needs unique verified dates and a reconciling market ledger")
    except (OSError, KeyError, TypeError, ValueError) as error:
        st.error(f"Portfolio unavailable. {error}")
        return

    scope, policy, activation = st.columns(3)
    names = {"auctions": "Day-ahead and IDA1–3", "all_markets": "Combined markets"}
    mode = scope.selectbox("Market scope", sorted(data["mode"].unique()), format_func=lambda value: names.get(value, value))
    data = data.loc[data["mode"].eq(mode)]
    label = {"current": "Current two-day", "one_day": "One-day baseline", "da_recent": "Recent day-ahead calibration",
             "ida2_recent": "Recent IDA2 calibration", "ida3_recent": "Recent IDA3 calibration", "all_recent": "All recent calibrations",
             "da_recent_fixed_overnight": "Recent day-ahead with matched charge", "forward_aligned": "Aligned second-day forecast",
             "forward_recent": "Recent second-day correction", "forward_cash_screen": "Cash-screened second-day alignment"}
    variants = sorted(data.variant.unique(), key=lambda variant: (variant != "current", variant))
    strategy = policy.selectbox("Policy", variants, format_func=lambda value: label.get(value, value))
    data = data.loc[data.variant.eq(strategy)]
    if data.export_first.nunique() > 1:
        order = activation.selectbox("Modeled aFRR activation", [False, True], format_func=lambda value: "Export first" if value else "Import first")
        data = data.loc[data.export_first.eq(order)]
    data = data.sort_values("date")
    first, last = data.date.iloc[[0, -1]].dt.strftime("%d %b %Y")
    st.caption(f"Historical replay · {len(data)} delivery dates · {first} to {last}")
    values = np.sort(data.net_eur.to_numpy())
    weights = np.clip(len(values) * .10 - np.arange(len(values)), 0., 1.)
    net, worst, tail = st.columns(3)
    net.metric("Net profit", f"€{values.sum():,.2f}")
    worst.metric("Worst day", f"€{values[0]:,.2f}")
    tail.metric("Worst 10% of days", f"€{weights @ values / weights.sum():,.2f}")
    st.subheader("Cumulative net profit (EUR)")
    st.line_chart(data.assign(cumulative_eur=data.net_eur.cumsum()), x="date", y="cumulative_eur")
    st.subheader("Contribution by market and cost (EUR)")
    cash = data[cash_columns].sum().rename_axis("market").rename("net_eur").reset_index()
    cash["market"] = cash.market.str.removeprefix("cash_")
    st.bar_chart(cash, x="market", y="net_eur", horizontal=True)
    st.download_button("Download this replay CSV", data.to_csv(index=False), "portfolio-replay.csv", "text/csv")


def main(path, portfolio=None):
    st.set_page_config(page_title="Battery dispatch review", layout="wide")
    st.title("Battery dispatch review")
    if portfolio is None:
        schedule_review(path)
        return
    schedule, replay = st.tabs(["Shadow schedule", "Portfolio replay"])
    with schedule:
        schedule_review(path)
    with replay:
        portfolio_review(portfolio)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
