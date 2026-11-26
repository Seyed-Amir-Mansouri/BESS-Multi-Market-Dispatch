"""Size aFRR capacity against consecutive activations on a known energy schedule."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .activation_risk import REPEAT_FIELDS, protect_repeated_calls, read_activation_history, repeat_call_fractions, repeat_guard_settings
from .afrr_public import QUOTE_FIELDS
from .auction_history import confirmed_issues, gate_times, report_times
from .auction_stack import STACK_LABELS
from .balancing import CAPACITY_GATE, CAPACITY_QUANTILE_FIELDS, expected_capacity_payment
from .dispatch import DELIVERY_SOC_COLUMNS, Battery, battery_for_delivery, load_solution, make_solver
from .market import MADRID, Market, afrr_capacity_times
from .omie import atomic_write
from .reserve_acceptance import BID_QUANTILES, CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, capacity_offers, read_capacity_books
from .reserve_commitment import ReserveCommitment, charge_change

QUARTER_HOURS = 0.25
RESERVE_DURATIONS = (15, 30, 60)
PRICE_FIELDS = ("afrr_reserve_up_price_q50", "afrr_reserve_down_price_q50")


def stress_margins(schedule, up, down, battery, periods, terminal_margin):
    """Recalculate the smallest physical and terminal margins over every possible burst."""
    low, high = battery.initial_soc_mwh, battery.initial_soc_mwh
    target = battery.target_soc_mwh
    low_end, high_end = target, target
    for first in range(len(schedule)):
        stop = min(first + periods, len(schedule))
        for direction, reserve in ((1, up), (-1, down)):
            net = schedule.copy()
            net[first:stop] += direction * QUARTER_HOURS * reserve[first:stop]
            if np.any(net > battery.export_mw * QUARTER_HOURS + 1e-6) or np.any(net < -battery.import_mw * QUARTER_HOURS - 1e-6):
                raise ValueError("Reserve activation would exceed the battery's power limit")
            soc = battery.initial_soc_mwh + np.cumsum(charge_change(net, battery))
            low, high = min(low, soc.min()), max(high, soc.max())
            low_end, high_end = min(low_end, soc[-1]), max(high_end, soc[-1])
    physical = min(low, battery.usable_mwh - high)
    terminal = terminal_margin - max(target - low_end, high_end - target)
    return float(physical), float(terminal)


def bid_menu_cash(model, limits, menu):
    choices = {(t, side): [bid for bid in menu[t, side] if bid.mw <= limits[t, side]]
               for t in model.period for side in range(2)}
    model.offers = pyo.Block(choices.keys())
    payment = 0.
    for (t, side), bids in choices.items():
        block = model.offers[t, side]
        quantity = model.up[t] if side == 0 else model.down[t]
        block.selected = pyo.Var(range(len(bids)), domain=pyo.Binary)
        if len(bids) > 1:
            block.one_offer = pyo.Constraint(expr=sum(block.selected.values()) <= 1)
        block.quantity = pyo.Constraint(expr=quantity == sum(bid.mw * block.selected[i] for i, bid in enumerate(bids)))
        payment += sum(bid.expected_capacity_eur * block.selected[i] for i, bid in enumerate(bids))
    return payment


def reserve_plan(schedule, price, battery, periods, terminal_margin, solver, *, allow_mode_switch=False, qualified_mw=None,
                 recovery_periods=0, repeat_fractions=None, offer_menu=None, combine_full_call=False):
    """Maximize forecast-weighted MW subject to activation and recovery limits."""
    schedule = np.asarray(schedule, dtype=float)
    price = np.asarray(price, dtype=float)
    if combine_full_call and repeat_fractions is None:
        raise ValueError("A combined full and repeated call needs activation history")
    if (schedule.ndim != 1 or not len(schedule) or price.shape != (len(schedule), 2)
            or not np.isfinite(schedule).all() or not np.isfinite(price).all()
            or not 1 <= periods <= len(schedule) or not 0 <= recovery_periods < len(schedule)
            or not np.isfinite(terminal_margin) or terminal_margin < 0):
        raise ValueError("Reserve planning needs a valid schedule, price weights, duration and terminal margin")
    power = schedule / QUARTER_HOURS
    baseline = charge_change(schedule, battery)
    soc = battery.initial_soc_mwh + np.cumsum(baseline)
    target = battery.target_soc_mwh
    if ((power < -battery.import_mw - 1e-6).any() or (power > battery.export_mw + 1e-6).any()
            or soc.min() < -1e-6 or soc.max() > battery.usable_mwh + 1e-6
            or abs(soc[-1] - target) > terminal_margin + 1e-6):
        raise ValueError("The energy schedule must satisfy power, inventory and terminal limits before reserving capacity")
    qualified = (battery.export_mw, battery.import_mw) if qualified_mw is None else qualified_mw
    if len(qualified) != 2 or not np.isfinite(qualified).all() or min(qualified) < 0:
        raise ValueError("Qualified upward and downward limits must be finite and nonnegative")
    up_cap = (battery.export_mw - power).clip(0, qualified[0])
    down_cap = (battery.import_mw + power).clip(0, qualified[1])
    if not allow_mode_switch:
        up_cap = np.where(power < -1e-8, np.minimum(up_cap, -power), up_cap)
        down_cap = np.where(power > 1e-8, np.minimum(down_cap, power), down_cap)
    up_cap, down_cap = np.floor(up_cap + 1e-7), np.floor(down_cap + 1e-7)
    if offer_menu is None:
        up_cap, down_cap = np.where(price[:, 0] > 0, up_cap, 0), np.where(price[:, 1] > 0, down_cap, 0)
    if recovery_periods:
        up_cap[-recovery_periods:] = 0
        down_cap[-recovery_periods:] = 0
    charge, discharge = battery.charge_efficiency, 1 / battery.discharge_efficiency
    # A charge shift persists after a burst. Track the tightest margin still ahead.
    lower = np.clip(soc, 0, None)
    upper = np.clip(battery.usable_mwh - soc, 0, None)
    lower[-1] = max(0, min(lower[-1], soc[-1] - target + terminal_margin))
    upper[-1] = max(0, min(upper[-1], target + terminal_margin - soc[-1]))
    if recovery_periods:
        t = len(schedule) - recovery_periods - 1
        remaining = recovery_periods * QUARTER_HOURS
        recoverable_low = soc[t] - target + remaining * battery.import_mw * charge
        recoverable_high = target - soc[t] + remaining * battery.export_mw * discharge
        if min(recoverable_low, recoverable_high) < -1e-6:
            raise ValueError("The energy position requires a longer final charge recovery window")
        lower[t] = min(lower[t], max(0, recoverable_low))
        upper[t] = min(upper[t], max(0, recoverable_high))
    remaining_lower = np.minimum.accumulate(lower[::-1])[::-1]
    remaining_upper = np.minimum.accumulate(upper[::-1])[::-1]
    if offer_menu is not None:
        # Every admissible burst must also survive the shift from any individual full quarter.
        def energy_at_charge_change(change):
            return np.where(change >= 0, -change / charge, -change / discharge)

        up_bound = (energy_at_charge_change(baseline - remaining_lower) - schedule) / QUARTER_HOURS
        down_bound = (schedule - energy_at_charge_change(baseline + remaining_upper)) / QUARTER_HOURS
        up_cap = np.minimum(up_cap, np.floor(np.maximum(0., up_bound) + 1e-6))
        down_cap = np.minimum(down_cap, np.floor(np.maximum(0., down_bound) + 1e-6))
    model = pyo.ConcreteModel()
    model.period = pyo.RangeSet(0, len(schedule) - 1)
    # Menu amounts are integer by construction through their binary selection.
    domain = pyo.NonNegativeIntegers if offer_menu is None else pyo.NonNegativeReals
    model.up = pyo.Var(model.period, domain=domain, bounds=lambda _, t: (0, up_cap[t]))
    model.down = pyo.Var(model.period, domain=domain, bounds=lambda _, t: (0, down_cap[t]))
    model.loss = pyo.Var(model.period, domain=pyo.NonNegativeReals)
    model.gain = pyo.Var(model.period, domain=pyo.NonNegativeReals)
    model.margins = pyo.ConstraintList()
    crossing = [t for t in model.period if schedule[t] > 1e-8 and down_cap[t] * QUARTER_HOURS > schedule[t] + 1e-8]
    model.charging = pyo.Var(crossing, domain=pyo.Binary)
    for t in model.period:
        increased = schedule[t] + QUARTER_HOURS * model.up[t]
        for slope in (charge, discharge):
            model.margins.add(model.loss[t] >= baseline[t] + slope * increased)
        if t in crossing:
            reduced = schedule[t] - QUARTER_HOURS * model.down[t]
            model.margins.add(reduced <= schedule[t] * (1 - model.charging[t]))
            model.margins.add(reduced >= (schedule[t] - down_cap[t] * QUARTER_HOURS) * model.charging[t])
            for slope, relax in ((charge, 1 - model.charging[t]), (discharge, model.charging[t])):
                # The inactive line may exceed the physical gain by at most the power-range slope difference.
                slack = (discharge - charge) * QUARTER_HOURS * max(battery.import_mw, battery.export_mw)
                model.margins.add(model.gain[t] >= -slope * reduced - baseline[t] - slack * relax)
        else:
            slope = discharge if schedule[t] > 1e-8 else charge
            model.margins.add(model.gain[t] >= slope * QUARTER_HOURS * model.down[t])
    for first in model.period:
        last = min(first + periods, len(schedule)) - 1
        for end in range(first, last + 1):
            loss_limit, gain_limit = ((remaining_lower[end], remaining_upper[end]) if end == last
                                      else (lower[end], upper[end]))
            model.margins.add(sum(model.loss[t] for t in range(first, end + 1)) <= loss_limit)
            model.margins.add(sum(model.gain[t] for t in range(first, end + 1)) <= gain_limit)
    recovery_start = len(schedule) - recovery_periods if recovery_periods else 0
    if repeat_fractions is not None:
        protect_repeated_calls(model, soc, model.up, model.down, repeat_fractions, battery, terminal_margin, recovery_start,
                               combine_full_call=combine_full_call, allow_mode_switch=allow_mode_switch)
    payment = (sum(price[t, 0] * model.up[t] + price[t, 1] * model.down[t] for t in model.period)
               if offer_menu is None else bid_menu_cash(model, np.column_stack((up_cap, down_cap)), offer_menu))
    model.objective = pyo.Objective(expr=payment, sense=pyo.maximize)
    load_solution(model, solver)
    up, down = (np.rint([pyo.value(var[t]) for t in model.period]).astype(int) for var in (model.up, model.down))
    margins = stress_margins(schedule, up, down, battery, periods, terminal_margin)
    if min(margins) < -1e-6:
        raise RuntimeError("Independent activation replay failed the reserve schedule's charge limits")
    if repeat_fractions is not None:
        commitment = ReserveCommitment(up, down, periods, terminal_margin, allow_mode_switch, repeat_fractions, combine_full_call)
        if not commitment.baseline_is_feasible(schedule, np.full(len(schedule), QUARTER_HOURS), battery, recovery_start, None):
            raise RuntimeError("Independent charge check failed the repeated-call limits")
    return up, down, margins


def run(args):
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    forecast = json.loads((args.forecast / "screen.json").read_text(encoding="utf-8"))
    if not forecast["train_end"] < forecast["calibration_end"] < metadata["test_start"]:
        raise ValueError("The reserve replay must start after the forecast's training and calibration periods")
    at_capacity_gate = forecast["price_feature_cutoff"] == CAPACITY_GATE
    if at_capacity_gate and any(forecast[key] != metadata[key] for key in ("train_end", "calibration_end")):
        raise ValueError("The reserve gate forecast must use the same training and calibration dates")
    if args.curve_history and not at_capacity_gate:
        raise ValueError("Historical auction books need the capacity gate price quantiles")
    asset = Battery(**metadata["battery"])
    qualified = (asset.export_mw if args.max_up_mw is None else args.max_up_mw,
                 asset.import_mw if args.max_down_mw is None else args.max_down_mw)
    auction = pd.read_csv(args.auctions, usecols=["market", "delivery_utc", "volume_report_issued_at", "status"])
    da = auction.loc[auction["market"].eq(Market.DAY_AHEAD)].copy()
    da["delivery_utc"] = report_times(da["delivery_utc"])
    days = da["delivery_utc"].dt.tz_convert(MADRID).dt.tz_localize(None).dt.normalize()
    da["da_available_at"] = confirmed_issues(da["volume_report_issued_at"], gate_times(days, Market.DAY_AHEAD)).where(da["status"].eq("cleared"))
    da = da.set_index("delivery_utc")
    dispatch = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"])
    in_window = dispatch["date"].between(forecast["test_start"], forecast["test_end"])
    dispatch = dispatch.loc[dispatch["strategy"].eq(STACK_LABELS[0]) & in_window].copy()
    dispatch["delivery_utc"] = report_times(dispatch["delivery_utc"])
    columns = [name for side in CAPACITY_QUANTILE_FIELDS for name in side] if at_capacity_gate else list(PRICE_FIELDS)
    values = pd.read_csv(args.forecast / "intervals.csv", usecols=["delivery_utc", *columns])
    values["delivery_utc"] = report_times(values["delivery_utc"])
    dispatch = dispatch.join(da[["da_available_at"]], on="delivery_utc", validate="one_to_one")
    dispatch = dispatch.merge(values, on="delivery_utc", validate="one_to_one", how="left").sort_values("delivery_utc")
    solver = make_solver(args.solver)
    history = read_activation_history(args.activation_history) if args.activation_history else None
    books = read_capacity_books(args.curve_history, args.curve_indicators) if args.curve_history else None
    entries, capacity, skipped = [], [], []
    book_audit = []
    for day, rows in dispatch.groupby("date", sort=True):
        battery = battery_for_delivery(asset, rows)
        if (not rows["duration_minutes"].eq(15).all()
                or not pd.DatetimeIndex(rows["delivery_utc"]).equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))):
            raise ValueError(f"{day:%Y-%m-%d}: the energy schedule must cover the full delivery day")
        cutoff, _ = afrr_capacity_times(day.date())
        ida_published = report_times(rows["ida1_position_known_at"])
        ida_submitted = rows["ida1_bid_mw"].ne(0)
        prior_known = rows["da_available_at"].lt(cutoff).all() and ida_published.loc[ida_submitted].lt(cutoff).all()
        price = rows[list(PRICE_FIELDS)].to_numpy()
        if not prior_known:
            skipped.append({"date": day.date().isoformat(), "reason": "Energy position unverified at reserve cutoff"})
            continue
        if not np.isfinite(price).all():
            skipped.append({"date": day.date().isoformat(), "reason": "Missing reserve price forecast"})
            continue
        schedule = rows["scheduled_mwh"].to_numpy()
        terminal = battery.initial_soc_mwh + charge_change(schedule, battery).sum()
        if abs(terminal - battery.target_soc_mwh) > args.terminal_margin + 1e-6:
            skipped.append({"date": day.date().isoformat(), "reason": "Energy schedule already uses more than the terminal charge margin"})
            continue
        last_issue = pd.concat([rows["da_available_at"], ida_published.loc[ida_submitted]]).max()
        evidence = rows[["date", "delivery_utc", "scheduled_mwh", *(c for c in DELIVERY_SOC_COLUMNS if c in rows)]]
        menu = None
        if at_capacity_gate:
            quantiles = np.stack([rows[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
            if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=2) < 0).any():
                raise ValueError("Reserve gate price quantiles must be finite and ordered")
            quotes = price
            price = expected_capacity_payment(quantiles)
            evidence = evidence.assign(**dict(zip(QUOTE_FIELDS, quotes.T, strict=True)))
        duty = None
        if history is not None:
            duty = repeat_call_fractions(history, pd.DatetimeIndex(rows["delivery_utc"]))
            if duty is None:
                skipped.append({"date": day.date().isoformat(), "reason": "Insufficient prior activation history"})
                continue
            evidence = evidence.assign(**dict(zip(REPEAT_FIELDS, duty.T, strict=True)))
        if books is not None:
            inputs = capacity_offers(books, pd.DatetimeIndex(rows["delivery_utc"]), quantiles, qualified)
            if inputs is None:
                skipped.append({"date": day.date().isoformat(), "reason": "Insufficient earlier auction books"})
                continue
            menu, used = inputs
            book_audit.append({"date": day.date().isoformat(), **used})
        for minutes in args.minutes:
            up, down, (physical, terminal) = reserve_plan(schedule, price, battery, minutes // 15,
                                                          args.terminal_margin, solver, allow_mode_switch=args.allow_mode_switch,
                                                          qualified_mw=qualified, recovery_periods=args.recovery_quarters,
                                                          repeat_fractions=duty, offer_menu=menu,
                                                          combine_full_call=args.combined_call_guard)
            bids = evidence.assign(duration_minutes=minutes, reserve_up_mw=up, reserve_down_mw=down)
            if menu is not None:
                selected_quotes = quotes.copy()
                expected_awards, expected_cash = np.zeros_like(quotes), np.zeros_like(quotes)
                for t, side in np.argwhere(np.column_stack((up, down)) > 0):
                    size = up[t] if side == 0 else down[t]
                    selected = next(bid for bid in menu[t, side] if bid.mw == size)
                    selected_quotes[t, side] = selected.quote_eur_mw
                    expected_awards[t, side] = selected.expected_award_mw
                    expected_cash[t, side] = selected.expected_capacity_eur
                bids = bids.assign(**dict(zip(QUOTE_FIELDS, selected_quotes.T, strict=True)),
                                   expected_reserve_up_mw=expected_awards[:, 0], expected_reserve_down_mw=expected_awards[:, 1],
                                   expected_capacity_eur=expected_cash.sum(axis=1))
            entries.append(bids)
            capacity.append({"date": day.date().isoformat(), "duration_minutes": minutes, "min_soc_margin_mwh": physical,
                             "min_terminal_margin_mwh": terminal, "decision_cutoff_utc": pd.Timestamp(cutoff).tz_convert("UTC"),
                             "last_position_issue_utc": last_issue})
        check = ", ".join(str(minutes) for minutes in args.minutes)
        print(f"Checked {check} minute reserve on {day:%Y-%m-%d}", flush=True)
    if not entries:
        raise ValueError("No full day has a verified pre-reserve position and forecast")
    data = pd.concat(entries, ignore_index=True)
    reports = {}
    for minutes, rows in data.groupby("duration_minutes"):
        reports[str(minutes)] = {**rows[["reserve_up_mw", "reserve_down_mw"]].mean().to_dict(),
                                 "days": rows["date"].nunique(), "intervals": len(rows)}
    report = {"first": data["date"].min().date().isoformat(), "last": data["date"].max().date().isoformat(),
              "capacity": reports, "skipped": skipped, "terminal_margin_mwh": args.terminal_margin,
              "allow_mode_switch": args.allow_mode_switch, "solver": solver[0],
              "max_up_mw": qualified[0], "max_down_mw": qualified[1],
              "recovery_quarters": args.recovery_quarters,
              "train_end": forecast["train_end"], "calibration_end": forecast["calibration_end"]}
    if history is not None:
        report["repeat_call_guard"] = repeat_guard_settings(args.combined_call_guard)
    if at_capacity_gate:
        report["capacity_gate_forecast"] = forecast["capacity_gate_features"]
        report["capacity_payment_model"] = "Expected marginal-price receipts above the median quote"
    if books is not None:
        report["capacity_payment_model"] = "Expected marginal payment from earlier auction book scenarios"
        report["capacity_book_scenarios"] = {"lookback_days": CURVE_LOOKBACK_DAYS, "minimum_lag_days": CURVE_DELAY_DAYS,
                                              "bid_quantiles": BID_QUANTILES, "history_used": book_audit}
    for name, result in (("reserve_intervals.csv", data), ("reserve_daily.csv", pd.DataFrame(capacity))):
        atomic_write(args.output / name, result.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "reserve_screen.json", json.dumps(report, indent=2).encode("utf-8"))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, path in {"baseline": "runs/auction_stack_november_inventory_cap", "forecast": "runs/balancing_november",
                       "auctions": "data/fresh/omie_combined.csv", "output": "runs/reserve_november"}.items():
        parser.add_argument(f"--{name}", type=Path, default=Path(path))
    parser.add_argument("--terminal-margin", type=float, default=2.0)
    parser.add_argument("--minutes", nargs="+", type=int, choices=RESERVE_DURATIONS, default=RESERVE_DURATIONS,
                        help="Reserve durations to size in minutes")
    parser.add_argument("--allow-mode-switch", action="store_true", help="Allow full activation to reverse charge or discharge")
    parser.add_argument("--max-up-mw", type=float, help="Site's qualified upward capacity")
    parser.add_argument("--max-down-mw", type=float, help="Site's qualified downward capacity")
    parser.add_argument("--recovery-quarters", type=int, default=0, help="Leave these final periods free of reserve awards")
    parser.add_argument("--activation-history", type=Path, help="Guard against repeated calls using prior public system activations")
    parser.add_argument("--combined-call-guard", action="store_true", help="Protect against one full call alongside repeated activations")
    parser.add_argument("--curve-history", type=Path, nargs="+", help="Use earlier public auction books to choose price and MW")
    parser.add_argument("--curve-indicators", type=Path, default=Path("data/balancing.csv"))
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    args = parser.parse_args()
    args.minutes = sorted(set(args.minutes))
    if args.combined_call_guard and args.activation_history is None:
        parser.error("Combined call protection needs --activation-history")
    limits = [args.terminal_margin, *(mw for mw in (args.max_up_mw, args.max_down_mw) if mw is not None)]
    if not np.isfinite(limits).all() or min(limits) < 0:
        parser.error("Terminal margin and reserve limits must be finite and nonnegative")
    if args.recovery_quarters < 0:
        parser.error("The final recovery interval count must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
