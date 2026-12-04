"""Build a two-day plan from timestamped forecast vintages."""

from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.backtest import asset_settings
from bess_optimizer.dispatch import Battery, Dispatch, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.market import Market


def utc_timestamp(value):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("Every timestamp must include a UTC offset")
    return timestamp.tz_convert("UTC")


def forecast_at(payload, timeline, as_of, max_age):
    data = pd.read_csv(BytesIO(payload), usecols=["delivery_utc", "received_utc", "price_eur_mwh"])
    for column in ("delivery_utc", "received_utc"):
        data[column] = data[column].map(utc_timestamp)
    data = data.loc[data.delivery_utc.isin(timeline) & data.received_utc.le(as_of)].copy()
    if data.duplicated(["delivery_utc", "received_utc"]).any():
        raise ValueError("Forecast vintages must have unique delivery and receipt pairs")
    selected = data.sort_values("received_utc").drop_duplicates("delivery_utc", keep="last").set_index("delivery_utc")
    selected = selected.reindex(timeline)
    price = pd.to_numeric(selected.price_eur_mwh, errors="coerce")
    if not np.isfinite(price).all():
        raise ValueError("Every planning interval needs a finite forecast available at the snapshot time")
    if (as_of - selected.received_utc).gt(max_age).any():
        raise ValueError("At least one selected forecast is older than the permitted age")
    selected["price_eur_mwh"] = price
    return selected


def verify_dispatch(dispatch, battery):
    imported, exported, soc = dispatch.imported_mwh, dispatch.exported_mwh, dispatch.soc_mwh
    tolerance = 1e-6
    expected = battery.initial_soc_mwh + np.cumsum(imported * battery.charge_efficiency - exported / battery.discharge_efficiency)
    if (not np.isfinite(np.r_[imported, exported, soc]).all()
            or min(imported.min(), exported.min(), soc.min()) < -tolerance
            or imported.max() > battery.import_mw / 4 + tolerance
            or exported.max() > battery.export_mw / 4 + tolerance
            or np.minimum(imported, exported).max() > tolerance
            or soc.max() > battery.usable_mwh + tolerance
            or not np.allclose(soc, expected, atol=tolerance, rtol=0)
            or abs(soc[-1] - battery.target_soc_mwh) > tolerance):
        raise ValueError("The schedule failed independent battery limit and closing charge checks")


def build_plan(args):
    start = perf_counter()
    first = args.delivery_date
    as_of = utc_timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(first))
    if as_of >= gate:
        raise ValueError("The snapshot must precede the day-ahead gate")
    if not np.isfinite(args.max_forecast_age_hours) or args.max_forecast_age_hours <= 0:
        raise ValueError("The maximum forecast age must be a positive finite number of hours")
    shock = args.adverse_price_eur_mwh
    if shock is not None and (not np.isfinite(shock) or shock < 0.):
        raise ValueError("The price stress must be nonnegative and finite")
    expected = pd.DatetimeIndex(Market.DAY_AHEAD.periods(first))
    following = first + timedelta(days=1)
    timeline = expected.append(pd.DatetimeIndex(Market.DAY_AHEAD.periods(following)))
    payload = args.forecast.read_bytes()
    forecast = forecast_at(payload, timeline, as_of, pd.Timedelta(hours=args.max_forecast_age_hours))
    asset_payload = args.asset_config.read_bytes()
    battery, costs, assumptions, _ = asset_settings(SimpleNamespace(
        asset_config=args.asset_config, import_mw=None, export_mw=None, usable_mwh=None,
        import_cost=None, export_cost=None, import_tax=None, export_tax=None, wear_cost=None,
    ))
    if args.asset_config.read_bytes() != asset_payload:
        raise ValueError("The asset configuration changed while the plan was being built")
    asset = replace(battery, initial_soc_mwh=args.opening_soc_mwh, terminal_soc_mwh=battery.target_soc_mwh)
    fee = assumptions.final_import_fee_eur_mwh if assumptions else 0.
    objective_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    prices = forecast.price_eur_mwh.to_numpy()
    hours = np.full(len(prices), .25)
    dispatch = solve_dispatch(prices, hours, asset, objective_costs, make_solver(args.solver))
    verify_dispatch(dispatch, asset)
    if args.as_of is None and pd.Timestamp.now(tz="UTC") >= gate:
        raise ValueError("The auction gate closed while the schedule was being built")
    periods = len(expected)
    net = dispatch.settle(prices, objective_costs, hours=hours)
    scheduled = pd.DataFrame({"delivery_utc": expected, "forecast_received_utc": forecast.received_utc.iloc[:periods].to_numpy(),
                              "price_eur_mwh": prices[:periods], "imported_mwh": dispatch.imported_mwh[:periods],
                              "exported_mwh": dispatch.exported_mwh[:periods], "soc_mwh": dispatch.soc_mwh[:periods],
                              "expected_net_eur": net[:periods]})
    for column in ("delivery_utc", "forecast_received_utc"):
        scheduled[column] = scheduled[column].map(pd.Timestamp.isoformat)
    stress_profit = None
    if shock is not None:
        stressed = prices + np.where(dispatch.exported_mwh > 1e-8, -shock, shock)
        stress_profit = float(dispatch.settle(stressed, objective_costs, hours=hours)[:periods].sum())
    return {"schema_version": 1, "kind": "day_ahead_shadow_plan", "delivery_date": first.isoformat(),
            "as_of_utc": as_of.isoformat(), "expires_utc": gate.isoformat(), "solver": dispatch.solver,
            "lookahead_days": 2, "schedule_intervals": periods, "planning_intervals": len(timeline),
            "battery": asdict(asset), "costs": asdict(objective_costs), "scheduled_import_fee_eur_mwh": fee,
            "expected_net_eur": float(net[:periods].sum()), "closing_soc_mwh": float(dispatch.soc_mwh[periods - 1]),
            "oldest_forecast_received_utc": forecast.received_utc.min().isoformat(),
            "max_forecast_age_hours": args.max_forecast_age_hours, "runtime_seconds": perf_counter() - start,
            "adverse_price_eur_mwh": shock, "adverse_net_eur": stress_profit,
            "asset_sha256": sha256(asset_payload).hexdigest(), "forecast_sha256": sha256(payload).hexdigest(),
            "schedule": scheduled.to_dict("records")}


def settled_plan(plan, payload):
    """Value the saved schedule at cleared DA prices under the shadow fill assumption."""
    schedule = read_schedule(plan)
    prices = pd.read_csv(BytesIO(payload), usecols=["delivery_utc", "price_eur_mwh"])
    prices["delivery_utc"] = prices.delivery_utc.map(utc_timestamp)
    prices = prices.set_index("delivery_utc", verify_integrity=True).price_eur_mwh.reindex(schedule.delivery_utc)
    realized = pd.to_numeric(prices, errors="coerce").to_numpy()
    if not np.isfinite(realized).all():
        raise ValueError("Every scheduled interval needs a finite clearing price")
    dispatch = Dispatch(schedule.imported_mwh.to_numpy(), schedule.exported_mwh.to_numpy(),
                        schedule.soc_mwh.to_numpy(), plan["solver"])
    cash = dispatch.settle(realized, TradingCosts(**plan["costs"]), hours=np.full(len(schedule), .25))
    return schedule.assign(cleared_price_eur_mwh=realized, shadow_net_eur=cash)


def read_schedule(plan):
    if plan.get("schema_version") != 1 or plan.get("kind") != "day_ahead_shadow_plan":
        raise ValueError("Choose a supported day-ahead shadow plan")
    rows = pd.DataFrame(plan["schedule"])
    for column in ("delivery_utc", "forecast_received_utc"):
        rows[column] = rows[column].map(utc_timestamp)
    date = pd.Timestamp(plan["delivery_date"]).date()
    expected = pd.DatetimeIndex(Market.DAY_AHEAD.periods(date))
    if not pd.DatetimeIndex(rows.delivery_utc).equals(expected) or len(rows) != plan["schedule_intervals"]:
        raise ValueError("The saved schedule has an incomplete or unordered delivery day")
    as_of = utc_timestamp(plan["as_of_utc"])
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(date))
    if utc_timestamp(plan["expires_utc"]) != gate or as_of >= gate or rows.forecast_received_utc.gt(as_of).any():
        raise ValueError("The saved schedule contains invalid decision or source receipt times")
    values = rows[["imported_mwh", "exported_mwh", "soc_mwh"]].to_numpy(dtype=float).T
    asset = Battery(**{**plan["battery"], "terminal_soc_mwh": plan["closing_soc_mwh"]})
    dispatch = Dispatch(*values, plan["solver"])
    verify_dispatch(dispatch, asset)
    cash = dispatch.settle(rows.price_eur_mwh.to_numpy(dtype=float), TradingCosts(**plan["costs"]), hours=np.full(len(rows), .25))
    if (not np.isfinite(cash).all() or not np.allclose(cash, rows.expected_net_eur, atol=1e-6, rtol=0)
            or not np.isclose(cash.sum(), plan["expected_net_eur"], atol=1e-6, rtol=0)):
        raise ValueError("The saved schedule's expected cash does not reconcile")
    return rows


def plan_status(plan, now):
    read_schedule(plan)
    gate = utc_timestamp(plan["expires_utc"])
    oldest = utc_timestamp(plan["oldest_forecast_received_utc"])
    age_hours = (now - oldest).total_seconds() / 3600
    if now < utc_timestamp(plan["as_of_utc"]):
        state = "future_snapshot"
    elif now >= gate:
        state = "auction_closed"
    elif age_hours > plan["max_forecast_age_hours"]:
        state = "forecast_stale"
    else:
        state = "ready_for_shadow_review"
    return {"status": state, "checked_utc": now.isoformat(), "expires_utc": gate.isoformat(),
            "oldest_forecast_age_hours": age_hours, "schedule_intervals": plan["schedule_intervals"]}
