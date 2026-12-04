"""Local battery-owner backtest interface."""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

from bess_optimizer.market import MADRID
from bess_optimizer.market_inputs import read_market_inputs

from .backtest_inputs import BacktestRequest, LOCAL_FILES, calendar_window, eligible_windows
from .backtest_run import POLICY, write_json

SCOPES = {"day_ahead": "Day-ahead only", "four_auctions": "Day-ahead + IDA1, IDA2 and IDA3"}
SOURCES = ("Local CSV archives", "Download from market sources")
DEFAULTS = {
    "auctions": "data/omie_2025-10-01_2026-10-31.csv",
    "esios": "data/esios_2025-09-28_2026-10-31.csv",
    "gas": "data/mibgas_2025-09-28_2026-10-31.csv",
}


@st.cache_data(show_spinner=False, max_entries=8)
def source_coverage(sources, scope):
    paths = [Path(path) for path, _ in sources]
    frames, _ = read_market_inputs(*paths)
    return eligible_windows(calendar_window(*frames[:2], scope))


def start_job(root, request, *, prepare_only=False, refresh_data=False):
    job = root / "jobs" / uuid4().hex
    job.mkdir(parents=True, exist_ok=False)
    write_json(job / "request.json", request.payload())
    write_json(job / "job.json", {"phase": "starting"})
    cmd = [sys.executable, "-m", "bess_optimizer.pilot", "backtest", "--request", str(job / "request.json"),
           "--output", str(job / "results"), "--cache", str(root / "market_data")]
    if prepare_only:
        cmd.append("--prepare-only")
    if refresh_data:
        cmd.append("--refresh-data")
    try:
        with (job / "run.log").open("wb") as log:
            process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except OSError as error:
        write_json(job / "job.json", {"phase": "failed", "error": str(error)})
        raise
    return job, process


def asset_inputs():
    left, middle, right = st.columns(3)
    usable = left.number_input("Usable energy (MWh)", min_value=.001, value=40., format="%.3f")
    import_power = middle.number_input("Maximum charging power (MW)", min_value=.001, value=20., format="%.3f")
    export_power = right.number_input("Maximum discharging power (MW)", min_value=.001, value=20., format="%.3f")
    charge_eff = left.number_input("Charging efficiency (%)", min_value=.01, max_value=100., value=95.)
    discharge_eff = middle.number_input("Discharging efficiency (%)", min_value=.01, max_value=100., value=95.)
    opening = right.number_input("Opening charge (%)", min_value=0., max_value=100., value=50.)
    closing = right.number_input("Closing charge (%)", min_value=0., max_value=100., value=50.)
    with st.expander("Tariffs, taxes and battery wear"):
        buy, sell = st.columns(2)
        costs = {
            "import_eur_mwh": buy.number_input("Import tariff (EUR/MWh)", min_value=0.),
            "export_eur_mwh": sell.number_input("Export tariff (EUR/MWh)", min_value=0.),
            "import_tax_eur_mwh": buy.number_input("Import energy tax (EUR/MWh)", min_value=0.),
            "export_tax_eur_mwh": sell.number_input("Export energy tax (EUR/MWh)", min_value=0.),
            "wear_eur_mwh_discharged": buy.number_input("Wear cost per MWh discharged (EUR)", min_value=0., value=5.),
            "revenue_tax_fraction": sell.number_input("Tax on positive sales revenue (%)", min_value=0., max_value=99.99) / 100,
        }
        auction = {
            "final_import_fee_eur_mwh": buy.number_input("Fee on scheduled imports (EUR/MWh)", min_value=0.,
                                                         value=.04070, format="%.5f"),
            "fee_eur_mwh": sell.number_input("Intraday fee per MWh traded (EUR)", min_value=0., value=.10),
        }
    return {"usable_mwh": usable, "import_mw": import_power, "export_mw": export_power,
            "charge_efficiency": charge_eff / 100, "discharge_efficiency": discharge_eff / 100,
            "initial_soc_mwh": usable * opening / 100, "terminal_soc_mwh": usable * closing / 100}, costs, auction


def money(value):
    return f"€{value:,.2f}" if value >= 0 else f"−€{-value:,.2f}"


def metric_interval(low, high, display):
    if low is None:
        return "—"
    if abs(high - low) < .02:
        return display(low)
    return f"{display(low)} to {display(high)}"


def result_report(folder):
    summary = json.loads((folder / "report.json").read_bytes())
    st.subheader(summary["asset"])
    st.write(f'{SCOPES[summary["scope"]]} · {summary["start"]} through {summary["end"]} · '
             f'{summary["days"]} delivery days · {summary["runtime_seconds"]:,.1f} s')
    st.caption(f'{summary["policy"]} · {summary["solver"]} solver · {summary["reference"]}')
    actual, reference, capture, gap = st.columns(4)
    actual.metric("Strategy net profit", money(summary["strategy_eur"]))
    reference.metric("Hindsight net profit", metric_interval(summary["reference_eur"], summary["reference_upper_eur"], money))
    capture.metric("Hindsight captured", metric_interval(summary["capture_pct"], summary["capture_upper_pct"], lambda n: f"{n:.1f}%"))
    gap.metric("Profit gap", metric_interval(summary["gap_eur"], summary["gap_upper_eur"], money))
    if summary["scope"] == "four_auctions":
        st.caption("The auction hindsight shares the strategy’s daily charge handoffs. A range shows the best feasible "
                   "hindsight schedule found and the solver’s upper bound. Hindsight can optimize same-direction terminal "
                   "repair inside the last two hours. The strategy restores charge as late as feasible.")
    performance, dispatch = st.tabs(["Profit and downside", "Battery schedule"])
    with performance:
        market = pd.read_csv(folder / "market.csv")
        market.insert(1, "Strategy cash (% of hindsight)", [
            money(row.strategy_eur) + (f" ({row.capture_pct:.1f}%)" if pd.notna(row.capture_pct) else "")
            for row in market.itertuples()
        ])
        st.dataframe(market[["market", "Strategy cash (% of hindsight)", "reference_eur", "reference_minus_strategy_eur", "traded_mwh"]],
                     hide_index=True, column_config={
                         "market": "Market or cost", "reference_eur": st.column_config.NumberColumn("Hindsight cash (€)", format="accounting"),
                         "reference_minus_strategy_eur": st.column_config.NumberColumn("Hindsight minus strategy (€)", format="accounting"),
                         "traded_mwh": st.column_config.NumberColumn("Strategy volume (MWh)", format="%.2f"),
                     })
        st.caption("Market cash comes from the same portfolio schedules. Percentages use positive hindsight market cash. "
                   "Traded volume counts both purchases and sales. Download the market ledger for the numeric percentages.")
        loss, worst, tail = st.columns(3)
        loss.metric("Loss days", f'{summary["loss_days"]} of {summary["days"]}')
        worst.metric("Worst day", money(summary["worst_day_eur"]))
        tail.metric("Worst 10% of days, average", money(summary["worst_10pct_daily_mean_eur"]))
        daily = pd.read_csv(folder / "daily.csv", parse_dates=["date"]).set_index("date")
        cash = daily[["strategy_eur", "reference_eur"]].rename(
            columns={"strategy_eur": "Strategy", "reference_eur": "Hindsight schedule"})
        st.line_chart(cash.cumsum(), y_label="Cumulative net profit (€)", x_label="Delivery date")
        st.write("Monthly net profit and downside")
        st.dataframe(pd.read_csv(folder / "monthly.csv"), hide_index=True, column_config={
            "month": "Month", "days": "Delivery days", "strategy_eur": st.column_config.NumberColumn("Strategy (€)", format="accounting"),
            "reference_eur": st.column_config.NumberColumn("Hindsight schedule (€)", format="accounting"),
            "reference_upper_eur": st.column_config.NumberColumn("Hindsight bound (€)", format="accounting"),
            "capture_pct": st.column_config.NumberColumn("Capture low (%)", format="%.1f"),
            "capture_upper_pct": st.column_config.NumberColumn("Capture high (%)", format="%.1f"),
            "gap_eur": st.column_config.NumberColumn("Gap to hindsight schedule (€)", format="accounting"),
            "gap_upper_eur": st.column_config.NumberColumn("Gap to hindsight bound (€)", format="accounting"),
            "worst_day_eur": st.column_config.NumberColumn("Worst day (€)", format="accounting"),
            "worst_10pct_daily_mean_eur": st.column_config.NumberColumn("Worst 10% average (€)", format="accounting"),
            "loss_days": "Loss days",
        })
        with st.expander("Forecast accuracy and data coverage"):
            st.caption(f'Training dates {summary["history_start"]} through {summary["train_end"]}. '
                       f'Calibration ends {summary["calibration_end"]}. Second-day planning uses data through '
                       f'{summary["planning_end"]}.')
            st.dataframe(pd.DataFrame([
                {"Market": name, "Median forecast MAE (EUR/MWh)": scores.get("median_mae_eur_mwh"),
                 "Intervals scored": scores.get("observations")}
                for name, scores in summary["forecast_scores"].items()
            ]), hide_index=True)
    with dispatch:
        schedule = pd.read_csv(folder / "schedule.csv")
        chosen = st.selectbox("Delivery date", schedule.date.unique(), key=f"delivery_{folder.parent.name}")
        day = schedule.loc[schedule.date.eq(chosen)].copy()
        delivery = pd.to_datetime(day.delivery_utc, utc=True, format="mixed")
        day["Delivery time"] = delivery.dt.tz_convert(MADRID).dt.strftime("%H:%M %z")
        day["Import (MW)"] = day.imported_mwh * 4
        day["Export (MW)"] = day.exported_mwh * 4
        charts = day.set_index(delivery.rename("Delivery time (UTC)"))
        st.line_chart(charts[["soc_mwh"]].rename(columns={"soc_mwh": "Stored energy"}), y_label="Charge (MWh)")
        st.line_chart(charts[["Import (MW)", "Export (MW)"]], y_label="Power (MW)")
        st.dataframe(day[["Delivery time", "Import (MW)", "Export (MW)", "soc_mwh", "scheduled_mwh", "net_eur"]],
                     hide_index=True, column_config={"soc_mwh": "Charge (MWh)", "scheduled_mwh": "Scheduled energy (MWh)",
                                                     "net_eur": st.column_config.NumberColumn("Net cash (€)", format="accounting")})
    st.write("Download run files")
    for label, file in (("Battery schedule", "schedule.csv"), ("Market cash", "market.csv"), ("Daily cash", "daily.csv"),
                        ("Monthly cash", "monthly.csv"), ("Run summary", "report.json"), ("Run configuration", "request.json")):
        st.download_button(label, (folder / file).read_bytes(), file_name=file, key=f"{folder.parent.name}_{file}")


def job_status(job):
    results = job / "results"
    status_path = results / "status.json"
    status = json.loads((status_path if status_path.is_file() else job / "job.json").read_bytes())
    process = st.session_state.get("owner_process") if st.session_state.get("owner_job") == job.name else None
    if process is not None and process.poll() not in (0, None) and status["phase"] != "failed":
        return {"phase": "failed", "error": "The backtest stopped before writing a result. Review the run log below."}
    return status


@st.fragment(run_every="3s")
def watch_job(job):
    status = job_status(job)
    if status["phase"] in ("complete", "data_ready", "failed"):
        st.rerun()
    job_progress(job, status)


def job_progress(job, status):
    results = job / "results"
    phase = status["phase"]
    coverage = results / "coverage.csv"
    if phase == "complete":
        result_report(results)
        return
    if phase == "data_ready":
        st.success("The selected dates passed delivery coverage and forecast history checks.")
        st.download_button("Download prepared data paths and checksums", (results / "inputs.json").read_bytes(),
                           file_name="inputs.json", key=f"input_{job.name}")
    elif phase == "failed":
        st.error(status["error"])
    else:
        st.info({"starting": "Starting the local backtest.", "preparing": "Preparing and checking market data.",
                 "running": "Fitting forecasts, replaying trades and solving hindsight."}[phase])
    if coverage.is_file():
        st.dataframe(pd.read_csv(coverage), hide_index=True)
    if (job / "run.log").is_file() and phase != "data_ready":
        with (job / "run.log").open("rb") as log:
            log.seek(max((job / "run.log").stat().st_size - 4000, 0))
            recent = log.read().decode(errors="replace").strip()
        if recent:
            with st.expander("Recent run log"):
                st.code(recent, language=None)


def backtest_panel(workspace):
    st.header("New backtest")
    st.caption(f"{POLICY} for mainland Spain using historical market data.")
    scope = st.radio("Markets to replay", tuple(SCOPES), format_func=SCOPES.get, horizontal=True)
    st.caption("Continuous intraday and aFRR are available in the project’s research replays and separate dispatch review workflows.")
    source = st.radio("Market data source", SOURCES, horizontal=True)
    local = source == SOURCES[0]
    paths = None
    refresh = False
    if local:
        columns = st.columns(3)
        paths = {key: columns[i].text_input(label, DEFAULTS[key]) for i, (key, label) in enumerate(
            zip(LOCAL_FILES, ("OMIE auction CSV", "ESIOS forecast and imbalance CSV", "MIBGAS index CSV"), strict=True))}
        if st.button("Check archive dates"):
            try:
                files = [(workspace / path).resolve() for path in paths.values()]
                with st.spinner("Checking complete market days and the two-day planning buffer…"):
                    coverage = source_coverage(tuple((str(file), file.stat().st_mtime_ns) for file in files), scope)
                st.session_state["owner_coverage"] = (tuple(paths.values()), scope, coverage)
            except (OSError, KeyError, TypeError, ValueError) as error:
                st.session_state.pop("owner_coverage", None)
                st.error(str(error))
        checked = st.session_state.get("owner_coverage")
        if checked is not None and checked[:2] == (tuple(paths.values()), scope):
            st.write("Continuous runs of eligible delivery dates")
            st.dataframe(checked[2], hide_index=True)
            st.caption("The date check includes the extra day-ahead planning day. The run also checks training and calibration coverage.")
    else:
        st.caption("The downloader uses OMIE, ESIOS and MIBGAS for the requested period. Set ESIOS_API_KEY before "
                   "starting the dashboard and use data you are permitted to use. Downloaded files remain in this workspace.")
        if not os.environ.get("ESIOS_API_KEY"):
            st.info("New downloads require an ESIOS API key. Previously downloaded files are available from the local cache.")
        refresh = st.checkbox("Refresh previously downloaded data")
    with st.form("owner_backtest_form"):
        name = st.text_input("Battery name", "My battery")
        left, middle, right = st.columns(3)
        start = left.date_input("Backtest starts", date(2026, 7, 18))
        end = middle.date_input("Backtest ends (inclusive)", date(2026, 7, 19))
        right.caption("Select mainland Spain delivery dates. The two-day plan uses the following day as well.")
        battery, costs, auction = asset_inputs()
        with st.expander("Forecast history"):
            first, final = st.columns(2)
            history = first.date_input("Training starts", date(2025, 10, 1))
            train_end = final.date_input("Training ends", date(2026, 5, 31))
            st.caption("Calibration uses the following days through the day before the backtest.")
        controls = st.columns(3)
        go = controls[0].form_submit_button("Run backtest" if local else "Prepare data and run", type="primary")
        prepare = controls[1].form_submit_button("Check selected dates" if local else "Download and check dates")
        export = controls[2].form_submit_button("Prepare request for review")
    root = workspace / "runs" / "owner_backtests"
    if go or prepare or export:
        try:
            request = BacktestRequest.parse({"version": 1, "asset_name": name, "scope": scope, "history_start": history.isoformat(),
                                             "train_end": train_end.isoformat(), "start": start.isoformat(), "end": end.isoformat(),
                                             "battery": battery, "costs": costs, "auction": auction, "inputs": paths}, workspace)
            if go or prepare:
                active = st.session_state.get("owner_process")
                if active is not None and active.poll() is None:
                    raise ValueError("A backtest is already running in this session.")
                job, process = start_job(root, request, prepare_only=prepare, refresh_data=refresh)
                st.session_state.update(owner_job=job.name, owner_process=process)
            if export:
                st.session_state["owner_request_payload"] = request.payload()
        except (OSError, KeyError, TypeError, ValueError) as error:
            st.error(str(error))
    if "owner_request_payload" in st.session_state:
        st.download_button("Download backtest request", json.dumps(st.session_state["owner_request_payload"], indent=2),
                           file_name="backtest-request.json", mime="application/json")
    jobs = root / "jobs"
    existing = sorted((job for job in jobs.glob("*") if (job / "job.json").is_file()),
                      key=lambda job: job.stat().st_mtime_ns, reverse=True)[:50]
    if existing:
        def display_job(job):
            try:
                spec = json.loads((job / "request.json").read_bytes())
                return f'{spec["asset_name"]} · {spec["start"]} through {spec["end"]} · {job.name[:8]}'
            except (OSError, KeyError, ValueError):
                return job.name

        st.subheader("Backtest runs")
        active = st.session_state.get("owner_job")
        initial = next((i for i, job in enumerate(existing) if job.name == active), 0)
        selected = st.selectbox("Run", existing, index=initial, format_func=display_job)
        status = job_status(selected)
        if status["phase"] in ("complete", "data_ready", "failed"):
            job_progress(selected, status)
        else:
            watch_job(selected)
