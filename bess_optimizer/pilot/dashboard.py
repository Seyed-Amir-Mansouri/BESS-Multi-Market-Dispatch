"""Owner view of a verified day-ahead shadow plan."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.pilot.backtest_dashboard import backtest_panel
from bess_optimizer.pilot.forecast_dashboard import forecast_panel
from bess_optimizer.pilot.balancing import balancing_status, read_balancing_preview
from bess_optimizer.pilot.capacity import capacity_status, read_capacity_preview
from bess_optimizer.pilot.continuous import continuous_status, read_continuous_preview
from bess_optimizer.pilot.delivery import MARKETS, SOC_TOLERANCE_MWH, delivery_audit
from bess_optimizer.pilot.intraday import intraday_status, read_preview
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


def delivery_review(path):
    st.subheader("Delivery audit")
    markets = st.multiselect("Markets in the fill ledger", MARKETS, default=["DA"])
    price_source, trades, telemetry = st.columns(3)
    prices = price_source.file_uploader("Clearing and imbalance prices", type="csv")
    fills = trades.file_uploader("Actual fills and market cash", type="csv")
    meter = telemetry.file_uploader("Meter energy and state of charge", type="csv")
    reserve = st.file_uploader("aFRR statement, when applicable", type="csv")
    tolerance = st.number_input("Charge measurement tolerance (MWh)", min_value=0., value=SOC_TOLERANCE_MWH, step=.01)
    if prices is None or fills is None or meter is None:
        return
    try:
        evidence = delivery_audit(path.read_bytes(), prices.getvalue(), fills.getvalue(), meter.getvalue(), markets=markets,
                                  reserve_payload=reserve.getvalue() if reserve is not None else None,
                                  soc_tolerance_mwh=tolerance)
        payload = json.dumps(evidence, indent=2, allow_nan=False)
    except (OSError, KeyError, TypeError, ValueError) as error:
        st.error(f"Could not audit delivery. {error}")
        return
    scope = ", ".join(evidence["energy_markets"])
    if evidence["afrr_statement_included"]:
        scope += " and aFRR"
    st.caption(f"{scope} · {evidence['interval_count']} intervals · {evidence['delivery_date']}")
    net, imbalance, charge = st.columns(3)
    net.metric("Metered cash after configured costs", f"€{evidence['metered_net_eur']:,.2f}",
               f"€{evidence['difference_vs_shadow_eur']:+,.2f} versus DA shadow")
    imbalance.metric("Imbalance cash", f"€{evidence['imbalance_eur']:,.2f}",
                     f"{evidence['absolute_imbalance_mwh']:.3f} MWh absolute deviation", delta_color="off")
    charge.metric("Closing charge difference", f"{evidence['closing_charge_difference_mwh']:+.3f} MWh")
    if evidence["flagged_intervals"]:
        st.warning(f"{evidence['flagged_intervals']} intervals need meter or battery-limit review.")
    cash = {**evidence["energy_market_net_eur"], "Imbalance": evidence["imbalance_eur"],
            "Operating costs": -evidence["operating_cost_eur"]}
    if evidence["afrr_statement_included"]:
        cash.update({"aFRR capacity": evidence["afrr_capacity_eur"], "aFRR energy": evidence["afrr_activation_eur"],
                     "aFRR penalties": -evidence["afrr_penalties_eur"]})
    st.bar_chart(pd.Series(cash, name="Net EUR").rename_axis("Market or cost").reset_index(),
                 x="Market or cost", y="Net EUR")
    rows = pd.DataFrame(evidence["intervals"])
    rows["delivery_utc"] = pd.to_datetime(rows.delivery_utc, utc=True)
    st.line_chart(rows, x="delivery_utc", y=["meter_closing_soc_mwh", "planned_closing_soc_mwh"])
    with st.expander("Interval cash and telemetry checks"):
        st.dataframe(rows, hide_index=True)
    st.download_button("Download delivery audit JSON", payload, "delivery-audit.json", "application/json")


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


def order_review(path, preview, *, continuous=False):
    try:
        report = json.loads(preview.read_bytes())
        plan = path.read_bytes()
        if report["input_sha256"]["plan"] != sha256(plan).hexdigest():
            raise ValueError("The intraday preview belongs to a different day-ahead plan")
        parent = json.loads(plan)
        read_schedule(parent)
        expected_battery = {**parent["battery"], "terminal_soc_mwh": parent["closing_soc_mwh"],
                            "initial_soc_mwh": report["battery"]["initial_soc_mwh"]}
        if report["delivery_date"] != parent["delivery_date"] or report["battery"] != expected_battery:
            raise ValueError("The preview changed the day-ahead delivery day, battery limits or closing charge target")
        preview_reader = read_continuous_preview if continuous else read_preview
        status_reader = continuous_status if continuous else intraday_status
        rows = preview_reader(report)
        health = status_reader(report, pd.Timestamp.now(tz="UTC"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        st.error(f"Could not review shadow orders. {error}")
        return
    st.caption(f"{report['market']} · {report['delivery_date']} · Expires {report['expires_utc']}")
    messages = {"auction_closed": "The auction gate is closed.",
                "input_stale": "The input snapshot is stale.",
                "future_snapshot": "The input snapshot is dated in the future.",
                "historical_snapshot": "Historical order preview.",
                "snapshot_expired": "The continuous book or position snapshot has expired."}
    if health["status"] in messages:
        st.warning(messages[health["status"]])
    orders, expected, downside = st.columns(3)
    orders.metric("Order intervals", str(report["active_orders"]))
    if continuous:
        expected.metric("Displayed-fill incremental cash", f"€{report['forecast_cash']['displayed_fill_increment_eur']:,.2f}")
        downside.metric("Worst tested fill outcome", f"€{report['forecast_cash']['worst_tested_increment_eur']:,.2f}")
    else:
        expected.metric("Modeled incremental cash", f"€{report['forecast_cash']['mean_increment_eur']:,.2f}")
        downside.metric("Worst-decile scenario cash", f"€{report['forecast_cash']['worst_decile_increment_eur']:,.2f}")
    st.line_chart(rows, x="delivery_utc", y=["confirmed_soc_mwh", "minimum_fill_soc_mwh", "maximum_fill_soc_mwh"])
    st.subheader("Shadow order limits")
    st.dataframe(rows, hide_index=True)
    st.download_button("Download shadow order review CSV", rows.to_csv(index=False),
                       f"{report['market'].lower()}-shadow-orders.csv", "text/csv", key=f"orders-{report['market']}")


def capacity_review(path, preview):
    try:
        report = json.loads(preview.read_bytes())
        plan = path.read_bytes()
        if report["input_sha256"]["plan"] != sha256(plan).hexdigest():
            raise ValueError("The capacity preview belongs to a different day-ahead plan")
        parent = json.loads(plan)
        read_schedule(parent)
        expected = {**parent["battery"], "terminal_soc_mwh": parent["closing_soc_mwh"],
                    "initial_soc_mwh": report["battery"]["initial_soc_mwh"]}
        if report["delivery_date"] != parent["delivery_date"] or report["battery"] != expected:
            raise ValueError("The preview changed the day-ahead delivery day, battery limits or closing charge target")
        rows = read_capacity_preview(report)
        health = capacity_status(report, pd.Timestamp.now(tz="UTC"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        st.error(f"Could not review capacity offers. {error}")
        return
    st.caption(f"aFRR capacity · {report['delivery_date']} · Expires {report['expires_utc']}")
    messages = {"capacity_preview_expired": "The capacity gate or input snapshot has expired.",
                "future_snapshot": "The input snapshot is dated in the future.",
                "historical_snapshot": "Historical capacity preview."}
    if health["status"] in messages:
        st.warning(messages[health["status"]])
    upward, downward, receipts = st.columns(3)
    upward.metric("Peak upward offer", f"{rows.offer_up_mw.max():g} MW")
    downward.metric("Peak downward offer", f"{rows.offer_down_mw.max():g} MW")
    receipts.metric("Modeled capacity receipts", f"€{report['modeled_capacity_receipts_eur']:,.2f}")
    st.line_chart(rows, x="delivery_utc", y=["offer_up_mw", "offer_down_mw"])
    st.dataframe(rows, hide_index=True)
    st.download_button("Download capacity offer review CSV", rows.to_csv(index=False), "capacity-shadow-offers.csv", "text/csv")


def balancing_review(path, preview, capacity=None):
    try:
        report = json.loads(preview.read_bytes())
        plan = path.read_bytes()
        if report["input_sha256"]["plan"] != sha256(plan).hexdigest():
            raise ValueError("The energy preview belongs to a different day-ahead plan")
        if capacity is not None and report["input_sha256"]["capacity"] != sha256(capacity.read_bytes()).hexdigest():
            raise ValueError("The energy preview belongs to a different capacity review")
        parent = json.loads(plan)
        read_schedule(parent)
        expected = {**parent["battery"], "terminal_soc_mwh": parent["closing_soc_mwh"],
                    "initial_soc_mwh": report["battery"]["initial_soc_mwh"]}
        if report["delivery_date"] != parent["delivery_date"] or report["battery"] != expected:
            raise ValueError("The preview changed the day-ahead delivery day, battery limits or closing charge target")
        rows = read_balancing_preview(report)
        health = balancing_status(report, pd.Timestamp.now(tz="UTC"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        st.error(f"Could not review balancing quotes. {error}")
        return
    st.caption(f"aFRR energy · {report['mode'].capitalize()} · {report['delivery_date']} · Expires {report['expires_utc']}")
    messages = {"balancing_preview_expired": "The balancing-energy deadline or input snapshot has expired.",
                "future_snapshot": "The input snapshot is dated in the future.",
                "historical_snapshot": "Historical balancing-energy preview."}
    if health["status"] in messages:
        st.warning(messages[health["status"]])
    if report["delivery_blocker"]:
        st.error(report["delivery_blocker"])
    elif report["quote_exceptions"]:
        st.warning(f"{report['quote_exceptions']} directional quotes fall short of break-even within the configured price limits.")
    obligations, quotes, exceptions = st.columns(3)
    obligations.metric("Awarded directions", len(rows))
    quotes.metric("Reviewed quotes", int(rows.quote_eur_mwh.notna().sum()))
    exceptions.metric("Price exceptions", report["quote_exceptions"])
    st.dataframe(rows, hide_index=True)
    st.download_button("Download balancing-energy review CSV", rows.to_csv(index=False), "balancing-shadow-quotes.csv", "text/csv")


def main(path=None, portfolio=None, intraday=None, continuous=None, capacity=None, balancing=None, *, workspace=None):
    st.set_page_config(page_title="Battery dispatch pilot", layout="wide")
    st.title("Battery dispatch pilot")
    labels = []
    if path is not None:
        labels.append("Shadow schedule")
    if portfolio is not None:
        labels.append("Portfolio replay")
    if intraday is not None:
        labels.append("Intraday review")
    if continuous is not None:
        labels.append("Continuous review")
    if capacity is not None:
        labels.append("aFRR capacity review")
    if balancing is not None:
        labels.append("aFRR energy review")
    if path is not None:
        labels.append("Delivery audit")
    labels.extend(("New backtest", "Forecasters"))
    tabs = dict(zip(labels, st.tabs(labels), strict=True))
    if path is not None:
        with tabs["Shadow schedule"]:
            schedule_review(path)
    if portfolio is not None:
        with tabs["Portfolio replay"]:
            portfolio_review(portfolio)
    if intraday is not None:
        with tabs["Intraday review"]:
            order_review(path, intraday)
    if continuous is not None:
        with tabs["Continuous review"]:
            order_review(path, continuous, continuous=True)
    if capacity is not None:
        with tabs["aFRR capacity review"]:
            capacity_review(path, capacity)
    if balancing is not None:
        with tabs["aFRR energy review"]:
            balancing_review(path, balancing, capacity)
    if path is not None:
        with tabs["Delivery audit"]:
            delivery_review(path)
    with tabs["New backtest"]:
        backtest_panel(workspace or Path.cwd())
    with tabs["Forecasters"]:
        forecast_panel(workspace or Path.cwd())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan_file", type=Path, nargs="?")
    parser.add_argument("portfolio_file", type=Path, nargs="?")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--portfolio", type=Path)
    parser.add_argument("--intraday", type=Path)
    parser.add_argument("--continuous", type=Path)
    parser.add_argument("--capacity", type=Path)
    parser.add_argument("--balancing", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    arguments = parser.parse_args()
    main(arguments.plan or arguments.plan_file, arguments.portfolio or arguments.portfolio_file,
         arguments.intraday, arguments.continuous, arguments.capacity, arguments.balancing, workspace=arguments.workspace)
