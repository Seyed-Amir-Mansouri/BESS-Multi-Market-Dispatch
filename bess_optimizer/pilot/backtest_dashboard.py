"""Local battery-owner backtest interface."""

import json
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from bess_optimizer.market import MADRID
from bess_optimizer.market_inputs import read_market_inputs

from .backtest_charts import MARKET_NAMES, battery_schedule, market_contribution, monthly_profit, profit_history, schedule_intervals
from .backtest_errors import BacktestError, describe_error
from .backtest_inputs import BacktestRequest, CONTINUOUS_SCOPES, LOCAL_FILES, RESERVE_SCOPES, SCOPE_LABELS, calendar_window, eligible_windows
from .backtest_markets import TradeSessions
from .backtest_run import write_json
from .forecast_refresh import ARCHIVE_FILES, saved_versions

SCOPES = SCOPE_LABELS
SCOPE_CHOICES = {**SCOPE_LABELS, "with_continuous": "Auctions + continuous intraday",
                 "with_afrr": "Auctions + aFRR", "all_markets": "All markets"}
SOURCES = ("Local CSV archives", "Download from market sources")
DEFAULTS = {
    "auctions": "data/omie_2025-10-01_2026-10-31.csv",
    "esios": "data/esios_2025-09-28_2026-10-31.csv",
    "gas": "data/mibgas_2025-09-28_2026-10-31.csv",
}


@st.cache_data(show_spinner=False, max_entries=8)
def source_coverage(sources, scope, trades_source):
    paths = [Path(path) for path, _ in sources]
    frames, _ = read_market_inputs(*paths)
    calendar = calendar_window(*frames[:2], scope)
    if scope in CONTINUOUS_SCOPES:
        path, _ = trades_source
        trades = TradeSessions(Path(path))
        calendar["Continuous intraday"] = [trades.available(day) for day in calendar.index]
    return eligible_windows(calendar)


def launch_job(root, payload, command, arguments):
    job = root / "jobs" / uuid4().hex
    job.mkdir(parents=True, exist_ok=False)
    write_json(job / "request.json", payload)
    write_json(job / "job.json", {"phase": "starting"})
    cmd = [sys.executable, "-m", "bess_optimizer.pilot", command, "--request", str(job / "request.json"),
           "--output", str(job / "results"), "--cache", str(root / "market_data"), *arguments]
    try:
        with (job / "run.log").open("wb") as log:
            process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except OSError as error:
        write_json(job / "job.json", {"phase": "failed", "error": str(error)})
        raise
    return job, process


def start_job(root, request, *, prepare_only=False, refresh_data=False):
    flags = [flag for flag, enabled in (("--prepare-only", prepare_only), ("--refresh-data", refresh_data)) if enabled]
    return launch_job(root, request.payload(), "backtest", flags)


def asset_inputs():
    left, middle, right = st.columns(3)
    usable = left.number_input("Usable energy (MWh)", min_value=.001, value=40., format="%.3f",
                               help="Energy you can use between the battery’s operating limits.")
    import_power = middle.number_input("Maximum charging power (MW)", min_value=.001, value=20., format="%.3f",
                                       help="The battery’s maximum grid import while charging.")
    export_power = right.number_input("Maximum discharging power (MW)", min_value=.001, value=20., format="%.3f",
                                       help="The battery’s maximum grid export while discharging.")
    charge_eff = left.number_input("Charging efficiency (%)", min_value=.01, max_value=100., value=95.,
                                   help="The share of energy bought from the grid that is stored in the battery.")
    discharge_eff = middle.number_input("Discharging efficiency (%)", min_value=.01, max_value=100., value=95.,
                                         help="The share of energy removed from the battery that reaches the grid. Enter one-way efficiency.")
    opening = right.number_input("Opening charge (%)", min_value=0., max_value=100., value=50.,
                                help="Share of usable energy stored at the start of the first delivery day.")
    closing = right.number_input("Closing charge (%)", min_value=0., max_value=100., value=50.,
                                 help="Required share of usable energy stored at the end of the last delivery day.")
    with st.expander("Tariffs, taxes and battery wear"):
        buy, sell = st.columns(2)
        costs = {
            "import_eur_mwh": buy.number_input("Import tariff (EUR/MWh)", min_value=0., help="Flat network charge per MWh imported at the meter."),
            "export_eur_mwh": sell.number_input("Export tariff (EUR/MWh)", min_value=0., help="Flat network charge per MWh exported at the meter."),
            "import_tax_eur_mwh": buy.number_input("Import energy tax (EUR/MWh)", min_value=0., help="Fixed tax per MWh physically imported."),
            "export_tax_eur_mwh": sell.number_input("Export energy tax (EUR/MWh)", min_value=0., help="Fixed tax per MWh physically exported."),
            "wear_eur_mwh_discharged": buy.number_input("Wear cost per MWh discharged (EUR)", min_value=0., value=5.,
                                                      help="Your assumed variable cost of battery degradation."),
            "revenue_tax_fraction": sell.number_input("Tax on positive sales revenue (%)", min_value=0., max_value=99.99,
                                                     help="Percentage levy on eligible positive energy sales revenue.") / 100,
        }
        auction = {
            "final_import_fee_eur_mwh": buy.number_input("Fee on scheduled imports (EUR/MWh)", min_value=0.,
                                                         value=.04070, format="%.5f",
                                                         help="Charge per MWh of scheduled imports after the selected energy markets."),
            "fee_eur_mwh": sell.number_input("Intraday fee per MWh traded (EUR)", min_value=0., value=.10,
                                             help="Charge per MWh filled in intraday auctions or continuous trading."),
        }
    return {"usable_mwh": usable, "import_mw": import_power, "export_mw": export_power,
            "charge_efficiency": charge_eff / 100, "discharge_efficiency": discharge_eff / 100,
            "initial_soc_mwh": usable * opening / 100, "terminal_soc_mwh": usable * closing / 100}, costs, auction


def money(value):
    return f"€{value:,.2f}" if value >= 0 else f"−€{-value:,.2f}"


def metric_interval(low, high, display):
    if low is None:
        return "—"
    lower, upper = display(low), display(high)
    return lower if lower == upper else f"{lower} to {upper}"


def delivery_dates(start, end):
    first, last = map(date.fromisoformat, (start, end))
    if first == last:
        return f"{first.day} {first:%B %Y}"
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day}–{last.day} {last:%B %Y}"
    if first.year == last.year:
        return f"{first.day} {first:%B}–{last.day} {last:%B %Y}"
    return f"{first.day} {first:%B %Y}–{last.day} {last:%B %Y}"


def saved_report_label(request, *, example, created=None):
    market = "All markets" if request["scope"] == "all_markets" else SCOPES[request["scope"]]
    dates = delivery_dates(request["start"], request["end"])
    if example:
        return f"{market} · {dates}"
    label = f"{request['asset_name']} · {market} · {dates}"
    return f"{label} · saved {created}" if created else label


def report_metrics(summary):
    cards = (
        ("Your net profit", money(summary["strategy_eur"])),
        ("Perfect-foresight net profit", metric_interval(summary["reference_eur"], summary["reference_upper_eur"], money)),
        ("Share of perfect-foresight profit", metric_interval(summary["capture_pct"], summary["capture_upper_pct"], lambda n: f"{n:.1f}%")),
        ("Profit gap (€)", metric_interval(summary["gap_eur"], summary["gap_upper_eur"], money)),
    )
    content = "".join(f'<div class="dispatch-card"><div>{label}</div><strong>{value}</strong></div>' for label, value in cards)
    st.html("""
        <style>
        .dispatch-metrics {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
            gap: .75rem;
        }
        .dispatch-card {
            min-width: 0;
            padding: .8rem 1rem;
            border: 1px solid var(--st-border-color, #b8c5ce);
            border-radius: .6rem;
        }
        .dispatch-card strong {
            font-size: clamp(1.15rem, 2.2vw, 1.65rem);
            font-variant-numeric: tabular-nums;
            overflow-wrap: anywhere;
        }
        </style>
    """ + f'<section class="dispatch-metrics" aria-label="Profit summary">{content}</section>')


def show_figure(figure, filename, key):
    st.plotly_chart(
        figure, width="stretch", key=key,
        config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"],
                "toImageButtonOptions": {"format": "svg", "filename": filename}},
    )


def result_report(folder):
    summary = json.loads((folder / "report.json").read_bytes())
    st.subheader(summary["asset"])
    st.write(f'{SCOPES[summary["scope"]]} · {summary["start"]} through {summary["end"]} · '
             f'{summary["days"]} delivery days · {summary["runtime_seconds"]:,.1f} s')
    report_metrics(summary)
    if summary["scope"] != "day_ahead":
        st.caption("Hindsight shares the strategy’s daily charge handoffs. A range runs from the best verified "
                   "schedule to the full-scope solver’s upper bound. Hindsight can optimize same-direction terminal "
                   "repair inside the last two hours. The strategy restores charge as late as feasible.")
    if summary.get("afrr_eligible_days") is not None:
        st.caption(f'aFRR evidence verified on {summary["afrr_eligible_days"]} of {summary["days"]} delivery days. '
                   f'Capacity awarded on {summary["afrr_awarded_days"]} days. The report uses import-first activation.')
    with st.expander("How to read these results"):
        st.markdown(
            "- **Your net profit** is simulated market cash after the configured variable fees, tariffs, taxes and wear.\n"
            "- **Perfect-foresight net profit** uses observed outcomes with the same "
            "battery and available market actions. A range shows what a verified schedule achieved and the solver’s "
            "upper limit on possible profit.\n"
            "- **Share of perfect-foresight profit** is your net profit divided by perfect-foresight net profit. "
            "**Profit gap** is the difference in euros.\n"
            "- **Market cash** allocates the combined schedule’s cash by market. A zero trade volume means the "
            "strategy had no fills. Use **Market coverage** to see where inputs were missing."
        )
    with st.expander("Model and assumptions"):
        st.caption(f'{summary["solver"]} solver · {summary["reference"]}')
        st.write("The optimizer plans two delivery days at a time and commits one day at a time. "
                 "It checks forecast scenarios to avoid a schedule with excessive downside.")
        if summary.get("forecast_version"):
            st.write(f'Saved forecast version {summary["forecast_version"]}.')
    performance, dispatch = st.tabs(["Profit and downside", "Battery schedule"])
    daily = pd.read_csv(folder / "daily.csv", parse_dates=["date"]).set_index("date")
    key = folder.parent.name
    with performance:
        st.markdown("#### Net profit and downside")
        loss, worst, tail = st.columns(3)
        loss.metric("Loss days", f'{summary["loss_days"]} of {summary["days"]}')
        worst.metric("Worst day", money(summary["worst_day_eur"]))
        tail.metric("Worst 10% of days, average", money(summary["worst_10pct_daily_mean_eur"]))
        show_figure(profit_history(daily), "backtest-profit-and-downside", f"{key}_profit")
        st.caption("The top chart adds up profit across the backtest. The lower chart shows each day separately, "
                   "with losing days in red. When present, shading marks the range between verified hindsight "
                   "and the solver’s upper bound.")

        monthly = pd.read_csv(folder / "monthly.csv")
        if len(monthly) > 1:
            st.markdown("#### Monthly consistency")
            show_figure(monthly_profit(monthly), "backtest-monthly-profit", f"{key}_monthly")
            st.caption("Each bar covers only the delivery days included in the backtest. "
                       "Hover to see the number of days in each month.")

        st.markdown("#### Where profit came from")
        market = pd.read_csv(folder / "market.csv")
        show_figure(market_contribution(market), "backtest-market-cash", f"{key}_market")
        st.caption("These are cash contributions within the combined schedule, including costs and imbalance. "
                   "Hindsight may shift trading from one market to another.")
        market.insert(1, "Strategy cash (% of hindsight)", [
            money(row.strategy_eur) + (f" ({row.capture_pct:.1f}%)" if pd.notna(row.capture_pct) else "")
            for row in market.itertuples()
        ])
        columns = ["market", "Strategy cash (% of hindsight)", "reference_eur", "reference_minus_strategy_eur", "traded_mwh"]
        if summary.get("afrr_eligible_days") is not None:
            columns.append("reserved_mw_hours")
        market["market"] = market.market.replace(MARKET_NAMES)
        with st.expander("Market cash, capture percentages and traded volumes"):
            st.dataframe(market[columns], hide_index=True, column_config={
                "market": "Market or cost", "reference_eur": st.column_config.NumberColumn("Hindsight cash (€)", format="accounting"),
                "reference_minus_strategy_eur": st.column_config.NumberColumn("Hindsight minus strategy (€)", format="accounting"),
                "traded_mwh": st.column_config.NumberColumn("Strategy volume (MWh)", format="%.2f"),
                "reserved_mw_hours": st.column_config.NumberColumn("Awarded capacity (MW·h)", format="%.2f"),
            })
            st.caption("Market percentages use the verified hindsight schedule. Traded volume counts purchases and sales.")
        with st.expander("Monthly net profit and downside table"):
            st.dataframe(monthly, hide_index=True, column_config={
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
            st.caption("MAE is the average absolute error of the median price forecast. "
                       "It measures price accuracy in EUR/MWh. Hindsight capture measures trading performance.")
            if (folder / "market_coverage.csv").is_file():
                coverage = pd.read_csv(folder / "market_coverage.csv").set_index("date")
                if "afrr_status" in daily and "aFRR evidence" in coverage:
                    coverage["aFRR result"] = daily.afrr_status.set_axis(daily.index.strftime("%Y-%m-%d")).where(
                        coverage["aFRR evidence"].eq("Verified"), "Reserve inactive")
                st.dataframe(coverage.reset_index(), hide_index=True)
            if summary.get("afrr_eligible_days") is not None and "export_first_strategy_eur" in daily:
                st.caption(f'Net profit under export-first activation was {money(float(daily.export_first_strategy_eur.sum()))}.')
            if "reference_schedule" in daily:
                st.write("Which schedule sets the hindsight lower bound")
                st.dataframe(daily[["reference_schedule"]].rename(columns={"reference_schedule": "Verified schedule"}), hide_index=False)
    with dispatch:
        schedule = pd.read_csv(folder / "schedule.csv")
        chosen = st.selectbox("Delivery date", schedule.date.unique(), key=f"delivery_{key}",
                              format_func=lambda value: delivery_dates(value, value))
        day = schedule_intervals(schedule.loc[schedule.date.eq(chosen)])
        request = folder / "request.json"
        battery = json.loads(request.read_bytes()).get("battery", {}) if request.is_file() else {}
        opening = daily.at[pd.Timestamp(chosen), "opening_soc_mwh"]
        st.markdown("#### Stored energy and dispatch")
        show_figure(battery_schedule(day, opening=opening, battery=battery), f"battery-schedule-{chosen}", f"{key}_schedule")
        limits = "Dotted lines show the configured limits. " if battery else ""
        st.caption("Discharging to the grid is above zero. Charging from the grid is below zero. "
                   + limits + "If reserve was awarded, the bottom panel shows "
                   "the power held for upward and downward balancing.")
        st.write(f'Imported **{day.imported_mwh.sum():,.2f} MWh** · Exported **{day.exported_mwh.sum():,.2f} MWh** '
                 f'· Stored energy **{opening:,.2f} → {day.soc_mwh.iat[-1]:,.2f} MWh**')
        day["Delivery time"] = day.Start.dt.strftime("%H:%M %Z")
        with st.expander("Quarter-hour schedule table"):
            st.dataframe(day[["Delivery time", "Import (MW)", "Export (MW)", "soc_mwh", "scheduled_mwh", "net_eur"]],
                         hide_index=True, column_config={
                             "soc_mwh": "End-of-interval stored energy (MWh)", "scheduled_mwh": "Scheduled energy (MWh)",
                             "net_eur": st.column_config.NumberColumn("Net cash (€)", format="accounting"),
                         })
    st.write("Download run files")
    for label, file in (("Battery schedule", "schedule.csv"), ("Market cash", "market.csv"), ("Daily cash", "daily.csv"),
                        ("Monthly cash", "monthly.csv"), ("Run summary", "report.json"), ("Run configuration", "request.json"),
                        ("Market coverage", "market_coverage.csv")):
        if not (folder / file).is_file():
            continue
        st.download_button(label, (folder / file).read_bytes(), file_name=file, key=f"{folder.parent.name}_{file}")


def job_status(job):
    results = job / "results"
    status_path = results / "status.json"
    status = json.loads((status_path if status_path.is_file() else job / "job.json").read_bytes())
    process = st.session_state.get("owner_process") if st.session_state.get("owner_job") == job.name else None
    if process is not None and process.poll() not in (0, None) and status["phase"] != "failed":
        return {"phase": "failed", "error": "The backtest stopped before writing a result.",
                "action": "Open Recent run log. Check your archive paths and dates, then try the smallest eligible date range."}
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
        st.info(status.get("action", "Check the selected dates and archive paths. If the run still fails, share the Recent run log and your backtest request."))
        st.download_button("Download run request", (job / "request.json").read_bytes(),
                           file_name="backtest-request.json", key=f"failed_request_{job.name}")
    else:
        st.info({"starting": "Starting the local backtest.", "preparing": "Preparing and checking market data.",
                 "running": "Fitting forecasts, replaying trades and solving hindsight."}[phase])
    if coverage.is_file():
        st.dataframe(pd.read_csv(coverage), hide_index=True)
    detailed = results / "market_coverage.csv"
    if detailed.is_file():
        st.write("Market coverage on the requested dates")
        st.dataframe(pd.read_csv(detailed), hide_index=True)
    if (job / "run.log").is_file() and phase != "data_ready":
        with (job / "run.log").open("rb") as log:
            log.seek(max((job / "run.log").stat().st_size - 4000, 0))
            recent = log.read().decode(errors="replace").strip()
        if recent:
            with st.expander("Recent run log"):
                st.code(recent, language=None)


def show_error(error):
    message, action = describe_error(error)
    st.error(message)
    st.info(action)


def data_help():
    with st.expander("Data access and API setup"):
        st.markdown(
            "**ESIOS forecasts, imbalance and aFRR.** Open the [ESIOS API page](https://www.esios.ree.es/es/pagina/api). "
            "Choose **Solicitud de Token** (Request a token) in the upper-right corner. Once you receive your personal token, "
            "set it in PowerShell and start the dashboard from that same window. Keep the token out of requests and shared files."
        )
        st.code('$env:ESIOS_API_KEY = "paste-token-here"\n.\\.venv\\Scripts\\python.exe -m bess_optimizer.pilot dashboard',
                language="powershell")
        st.markdown(
            "**OMIE continuous intraday.** Download the original [Transactions made in the continuous intraday market]"
            "(https://www.omie.es/en/file-access-list?realdir=trades) ZIPs. Select one ZIP or a folder of monthly ZIPs. "
            "A delivery date needs its own session and the preceding session."
        )
        st.markdown(
            "**aFRR archives.** Supply an ESIOS balancing CSV and a folder with the dated Excel offer curves. "
            "If you have a separate historical system activation CSV, enter it as well. "
            "[ESIOS offer curves](https://www.esios.ree.es/es/curvas-de-ofertas) · "
            "[Source terms](https://www.esios.ree.es/es/aviso-legal-y-politica-de-privacidad)"
        )
        st.code(
            ".\\.venv\\Scripts\\python.exe -m bess_optimizer.balancing download --start 2026-03-01 --end 2026-07-19 --output data/balancing.csv\n"
            ".\\.venv\\Scripts\\python.exe -m bess_optimizer.afrr_public download --start 2026-07-18 --end 2026-07-19 --output data/afrr_public",
            language="powershell",
        )
        st.caption("Use dates that cover your training and backtest windows. These historical backtests use source data you are authorized to use.")


def backtest_panel(workspace):
    st.header("New backtest")
    scope = st.selectbox("Markets to replay", tuple(SCOPE_CHOICES), format_func=SCOPE_CHOICES.get)
    if scope in CONTINUOUS_SCOPES or scope in RESERVE_SCOPES:
        st.caption(SCOPES[scope])
    with st.expander("What each market does"):
        st.markdown(
            "- **Day-ahead** sets the battery’s initial energy position for the next delivery day.\n"
            "- **IDA1, IDA2 and IDA3** are three scheduled intraday auctions that can adjust that position. "
            "IDA3 covers the afternoon and evening.\n"
            "- **Continuous intraday** adjusts positions between auctions using timestamped trade data and modeled fills.\n"
            "- **aFRR capacity** pays the battery to keep power available for frequency restoration. "
            "**aFRR balancing energy** settles the energy delivered when that capacity is activated."
        )
    if scope in RESERVE_SCOPES:
        st.caption("aFRR capacity and balancing energy run on dates with verified reserve evidence. "
                   "The other selected markets run throughout the backtest. The results list coverage by date.")
    st.subheader("Market data")
    st.caption("Mainland Spain · Historical market data")
    source = st.radio("Market data source", SOURCES, horizontal=True)
    local = source == SOURCES[0]
    paths = None
    refresh = False
    versions = saved_versions(workspace / "runs" / "owner_forecasts")
    if local:
        if versions and st.button("Use latest saved market archives"):
            folder, latest = versions[0]
            for name in LOCAL_FILES:
                st.session_state[f"owner_file_{name}"] = str(folder / ARCHIVE_FILES[name])
            if "reserve" in latest["archive_sha256"]:
                st.session_state["owner_reserve_archive"] = str(folder / ARCHIVE_FILES["reserve"])
        columns = st.columns(3)
        paths = {key: columns[i].text_input(label, DEFAULTS[key], key=f"owner_file_{key}") for i, (key, label) in enumerate(
            zip(LOCAL_FILES, ("OMIE auction CSV", "ESIOS forecast and imbalance CSV", "MIBGAS index CSV"), strict=True))}
    extras = {}
    if scope in CONTINUOUS_SCOPES:
        combined = "runs/_verification/annual_market_availability/continuous.zip"
        extras["trades"] = st.text_input("OMIE trade ZIP or monthly ZIP folder",
                                        combined if (workspace / combined).is_file() else "data/raw/continuous")
    if scope in RESERVE_SCOPES:
        extra_columns = st.columns(2)
        extras["reserve_prices"] = extra_columns[0].text_input("ESIOS balancing CSV", "data/balancing.csv", key="owner_reserve_archive")
        extras["reserve_curves"] = extra_columns[1].text_input("ESIOS offer curves folder", "data")
        activation = "runs/_verification/share_readiness_longest_joint/activation_inputs.csv"
        extras["reserve_activation"] = st.text_input("Separate activation CSV (optional)", activation if (workspace / activation).is_file() else "")
    data_help()
    if local:
        checked_key = (tuple(paths.values()), scope, tuple(extras.values()))
        if st.button("Check archive dates"):
            try:
                files = [(workspace / path).resolve() for path in paths.values()]
                tape_source = None
                with st.spinner("Checking complete market days and the two-day planning buffer…"):
                    if scope in CONTINUOUS_SCOPES:
                        if not extras.get("trades"):
                            raise BacktestError("Continuous intraday needs a trade archive.", "Enter the OMIE trade ZIP or ZIP folder first.")
                        tape_path = (workspace / extras["trades"]).resolve()
                        tapes = sorted(tape_path.glob("trades*.zip")) if tape_path.is_dir() else [tape_path]
                        tape_source = (str(tape_path), tuple((str(path), path.stat().st_mtime_ns) for path in tapes))
                    coverage = source_coverage(tuple((str(file), file.stat().st_mtime_ns) for file in files), scope, tape_source)
                st.session_state["owner_coverage"] = (checked_key, coverage)
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, BadZipFile) as error:
                st.session_state.pop("owner_coverage", None)
                show_error(error)
        checked = st.session_state.get("owner_coverage")
        if checked is not None and checked[0] == checked_key:
            if checked[1].empty:
                st.warning("No eligible delivery dates overlap. Choose archives with overlapping dates and include the following day’s day-ahead inputs.")
            else:
                st.write("Uninterrupted delivery windows")
                st.dataframe(checked[1], hide_index=True)
            st.caption("This check covers auction inputs and continuous ZIP sessions where applicable. "
                       "Check selected dates to also verify forecast history and aFRR evidence.")
    else:
        st.caption("This downloads OMIE auction data, ESIOS fundamentals and imbalance prices, and the MIBGAS index. "
                   "Continuous trade ZIPs and aFRR archives are supplied above.")
        if not os.environ.get("ESIOS_API_KEY"):
            st.info("New downloads require an ESIOS API key. Previously downloaded files are available from the local cache.")
        refresh = st.checkbox("Refresh previously downloaded data")
    model_path = None
    model_info = None
    if versions:
        model_options = {None: "Fit for these backtest dates", **{path: (
            f'{manifest["version"]} · calibration through {manifest["calibration_end"]}'
        ) for path, manifest in versions}}
        model_path = st.selectbox("Price forecasts", tuple(model_options), format_func=model_options.get,
                                  help="Save or update model versions under Forecasters.")
        if model_path:
            model_info = dict(versions)[model_path]
            st.caption(f'This version can be used for delivery dates on or after {model_info["first_delivery_date"]}. '
                       "The training history in your market archives must agree with the saved version.")
    with st.form("owner_backtest_form"):
        st.subheader("Battery and delivery dates")
        name = st.text_input("Battery name", "My battery")
        left, middle, right = st.columns(3)
        start = left.date_input("Backtest start", date(2026, 7, 18))
        end = middle.date_input("Backtest end (inclusive)", date(2026, 7, 19))
        right.caption("Include day-ahead data for the day after your end date so the optimizer can plan the final schedule.")
        battery, costs, auction = asset_inputs()
        if model_info is None:
            with st.expander("Forecast history"):
                first, final = st.columns(2)
                history = first.date_input("Training starts", date(2025, 10, 1),
                                           help="The first historical delivery date the price models may learn from.")
                train_end = final.date_input("Training ends", date(2026, 5, 31),
                                             help="The last date used to fit the price models. The following days calibrate their forecast ranges.")
                st.caption("Training fits the model. Calibration tunes its forecast range using later historical data. "
                           "The selected backtest dates measure trading performance.")
        else:
            history = date.fromisoformat(model_info["history_start"])
            train_end = date.fromisoformat(model_info["train_end"])
        st.caption("Check selected dates verifies date coverage and forecast history. Run backtest produces the report. "
                   "Prepare request for review exports your settings for someone else to run.")
        controls = st.columns(3)
        go = controls[0].form_submit_button("Run backtest" if local else "Prepare data and run", type="primary")
        prepare = controls[1].form_submit_button("Check selected dates" if local else "Download and check dates")
        export = controls[2].form_submit_button("Prepare request for review")
    root = workspace / "runs" / "owner_backtests"
    if go or prepare or export:
        try:
            request = BacktestRequest.parse({"version": 1, "asset_name": name, "scope": scope, "history_start": history.isoformat(),
                                             "train_end": train_end.isoformat(), "start": start.isoformat(), "end": end.isoformat(),
                                             "battery": battery, "costs": costs, "auction": auction, "inputs": paths,
                                             "forecast_version": str(model_path) if model_path else None, **extras}, workspace)
            if go or prepare:
                active = st.session_state.get("owner_process")
                if active is not None and active.poll() is None:
                    raise ValueError("A backtest is already running in this session.")
                job, process = start_job(root, request, prepare_only=prepare, refresh_data=refresh)
                st.session_state.update(owner_job=job.name, owner_process=process)
                st.session_state["owner_report_group"] = "Your backtests"
            if export:
                st.session_state["owner_request_payload"] = request.payload()
        except (OSError, KeyError, TypeError, ValueError) as error:
            show_error(error)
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
                created = datetime.fromtimestamp((job / "request.json").stat().st_mtime, MADRID).strftime("%d %b %Y %H:%M")
                return saved_report_label(spec, example=job.name.startswith("demo-"), created=created)
            except (OSError, KeyError, ValueError):
                return "Saved run with unavailable settings"

        st.subheader("Backtest reports")
        groups = {"Your backtests": [job for job in existing if not job.name.startswith("demo-")],
                  "Example reports": [job for job in existing if job.name.startswith("demo-")]}
        available = [group for group, jobs in groups.items() if jobs]
        group = (st.radio("Report collection", available, horizontal=True, key="owner_report_group")
                 if len(available) > 1 else available[0])
        if group == "Example reports":
            st.caption("Completed examples you can open without starting a new backtest.")
        matches = groups[group]
        active = st.session_state.get("owner_job")
        initial = next((i for i, job in enumerate(matches) if job.name == active), 0)
        selected = st.selectbox("Open a saved report", matches, index=initial, format_func=display_job)
        status = job_status(selected)
        if status["phase"] in ("complete", "data_ready", "failed"):
            job_progress(selected, status)
        else:
            watch_job(selected)
