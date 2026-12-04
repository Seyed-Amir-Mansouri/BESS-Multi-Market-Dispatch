"""Forecast update and model-version review for dashboard users."""

import json
import os
from datetime import date, datetime, timedelta

import pandas as pd
import streamlit as st

from bess_optimizer.balancing import CAPACITY_PRICES
from bess_optimizer.market import DA_QUARTER_HOUR, MADRID

from .backtest_dashboard import DEFAULTS, data_help, delivery_dates, launch_job, show_error
from .forecast_refresh import RefreshRequest, saved_versions

GROUP_NAMES = {"DA": "Day-ahead", "Second day": "Day-ahead lookahead",
               "afrr_reserve_up_price": "Upward aFRR capacity", "afrr_reserve_down_price": "Downward aFRR capacity"}
SOURCE_NAMES = {"demand_d1": "Day-ahead demand forecast", "wind_d1": "Day-ahead wind forecast",
                "solar_d1": "Day-ahead solar forecast", "imbalance_up": "Upward imbalance price",
                "imbalance_down": "Downward imbalance price", **GROUP_NAMES}


def source_label(source):
    provider, _, field = source.partition(" ")
    if provider != "ESIOS" or not field:
        return source
    return f"ESIOS · {SOURCE_NAMES.get(field, field.replace('_', ' '))}"


def show_coverage(folder):
    report = folder / "coverage.json"
    if not report.is_file():
        return
    coverage = json.loads(report.read_bytes())
    with st.expander("Data coverage and downloads", expanded=bool(coverage["issues"])):
        st.dataframe(pd.DataFrame([{
            "Source": source_label(row["source"]),
            "Latest complete day": row["through"] or "Unavailable",
            "Complete days": row["available_days"],
            "Missing days": row["missing_days"],
        } for row in coverage["sources"]]), hide_index=True)
        for source, dates, error in coverage["issues"][:10]:
            st.warning(f"{source_label(source)} · {dates} · {error}")
        if coverage["issues"]:
            st.caption("For access errors, open Data access and API setup below. For missing provider files, add a local archive or try a shorter period.")
        st.download_button("Download missing date ranges", (folder / "gaps.csv").read_bytes(), "forecast-data-gaps.csv",
                           mime="text/csv", key=f"forecast_gaps_{folder.parent.name}")


def version_review(path, manifest):
    st.success(f'Forecasts trained on {manifest["version"]}.')
    columns = st.columns(2)
    columns[0].write(f'**Training dates**  \n{delivery_dates(manifest["history_start"], manifest["train_end"])}')
    columns[1].write(f'**Calibration dates**  \n{delivery_dates((date.fromisoformat(manifest["train_end"]) + timedelta(days=1)).isoformat(), manifest["calibration_end"])}')
    st.caption(f'This version can be selected in New backtest for delivery dates on or after {manifest["first_delivery_date"]}.')
    if manifest["requested_through"] > manifest["calibration_end"]:
        st.warning(f'Sources were checked through {manifest["requested_through"]}. '
                   f'The latest day shared by the required sources was {manifest["calibration_end"]}.')
    with st.expander("Dates used by each forecaster"):
        st.dataframe(pd.DataFrame([{
            "Forecaster": GROUP_NAMES.get(name, name),
            "Trained from": record["training_from"], "Trained through": record["training_through"],
            "Calibration through": record["calibration_through"],
            "Training days": record["training_days"], "Calibration days": record["calibration_days"],
        } for name, record in manifest["models"].items()]), hide_index=True)
    show_coverage(path)


def refresh_status(job):
    result = job / "results"
    status_path = result / "status.json"
    status = json.loads((status_path if status_path.is_file() else job / "job.json").read_bytes())
    process = st.session_state.get("forecaster_process") if st.session_state.get("forecaster_job") == job.name else None
    if status["phase"] not in ("complete", "failed") and process is not None and process.poll() not in (0, None):
        return {"phase": "failed", "error": "The forecast update stopped before saving a version.",
                "action": "Check the paths under Local archives and verify the ESIOS token before retrying."}
    return status


@st.fragment(run_every="3s")
def watch_refresh(job):
    status = refresh_status(job)
    if status["phase"] in ("complete", "failed"):
        st.rerun()
    st.info("Training and calibrating the price forecasters." if status["phase"] == "fitting"
            else "Checking local archives and looking for missing dates.")


def forecast_panel(workspace):
    root = workspace / "runs" / "owner_forecasts"
    versions = saved_versions(root)
    st.header("Forecasters")
    if versions:
        folder, info = versions[0]
        version_review(folder, info)
    else:
        st.info("No saved forecast version yet. Update the forecasters here, or fit them for a particular backtest in New backtest.")
    jobs = sorted((job for job in (root / "jobs").glob("*") if (job / "job.json").is_file()),
                  key=lambda job: job.stat().st_mtime_ns, reverse=True)
    if jobs:
        status = refresh_status(jobs[0])
        if status["phase"] == "failed":
            st.error(status["error"])
            st.info(status["action"])
            show_coverage(jobs[0] / "results")
        elif status["phase"] != "complete":
            watch_refresh(jobs[0])
    st.write("Update the day-ahead and intraday auction forecasters using available historical data. "
             "Continuous intraday uses recent trades during each backtest.")
    yesterday = datetime.now(MADRID).date() - timedelta(days=1)
    with st.form("forecast_update_form"):
        a, b = st.columns(2)
        default_start = date.fromisoformat(versions[0][1]["history_start"]) if versions else max(
            DA_QUARTER_HOUR, yesterday - timedelta(days=364))
        start = a.date_input("History starts", default_start, min_value=DA_QUARTER_HOUR, max_value=yesterday)
        end = b.date_input("Check data through", yesterday, min_value=DA_QUARTER_HOUR, max_value=yesterday,
                           help="Forecasts use dates with complete data from the required sources.")
        extra_reserve = a.checkbox("Include aFRR capacity forecasts", value=bool(versions and CAPACITY_PRICES[0] in versions[0][1]["models"]))
        download = b.checkbox("Download missing data", value=True, help="Reuse local observations and request only missing dates from the sources.")
        with st.expander("Local archives and calibration"):
            reuse = st.checkbox("Reuse the previous downloaded archive", value=True) if versions else False
            inputs = {}
            for name, label in (("auctions", "OMIE auction CSV"), ("esios", "ESIOS forecast and imbalance CSV"),
                                ("gas", "MIBGAS index CSV"), ("reserve", "ESIOS balancing CSV for aFRR")):
                default = DEFAULTS.get(name, "data/balancing.csv")
                inputs[name] = st.text_input(label, default if (workspace / default).is_file() else "",
                                             help="Leave blank to reuse the saved archive or download available data.")
            days = st.number_input("Calibration period (days)", 12, 120, 28,
                                   help="The days at the end of the history used to calibrate the forecast ranges.")
        go = st.form_submit_button("Update and retrain forecasters", type="primary")
    if not os.environ.get("ESIOS_API_KEY"):
        st.caption("New ESIOS downloads require a personal token. You can train using existing CSVs.")
    data_help()
    if go:
        try:
            process = st.session_state.get("forecaster_process")
            if process is not None and process.poll() is None:
                raise ValueError("A forecast update is already running in this session.")
            paths = {name: str((workspace / value).resolve()) for name, value in inputs.items()
                     if value and (name != "reserve" or extra_reserve)}
            payload = {"version": 1, "history_start": start.isoformat(), "through": end.isoformat(), "calibration_days": days,
                       "download_missing": download, "include_reserve": extra_reserve, "inputs": paths}
            RefreshRequest.parse(payload, workspace)
            arguments = ["--previous", str(versions[0][0])] if versions and reuse else []
            job, process = launch_job(root, payload, "update-forecasts", arguments)
            st.session_state.update(forecaster_process=process, forecaster_job=job.name)
            st.rerun()
        except (OSError, KeyError, TypeError, ValueError) as error:
            show_error(error)
