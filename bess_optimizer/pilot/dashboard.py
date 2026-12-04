"""Owner view of a verified day-ahead shadow plan."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from bess_optimizer.pilot.schedule import plan_status, read_schedule, settled_plan


def main(path):
    st.set_page_config(page_title="Battery dispatch review", layout="wide")
    st.title("Battery dispatch review")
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


if __name__ == "__main__":
    main(Path(sys.argv[1]))
