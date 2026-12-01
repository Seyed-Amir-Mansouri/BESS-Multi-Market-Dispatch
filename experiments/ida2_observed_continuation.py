"""Learn how the usual IDA3 policy changes the value of an IDA2 commitment."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import counterfactual, load_study, market_opportunities
from bess_optimizer.auction_lsmc import recovery_index, ridge_fit, robust_portfolio, settled_position_value
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_stack import AUCTIONS, clear_auction_at_gate, settle
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_execution_calibration import calibration_history, price_and_depth
from experiments.ida2_later_value import later_forecasts
from experiments.ida2_paired_cycles import code_fingerprint as pair_fingerprint, scenario_utility, select_pair
from experiments.ida2_recourse import candidate_orders


ROOT = Market.IDA2
POLICIES = ("menu_without_continuation", "observed_ida3_continuation")
PATH_COUNT = 32
MIN_GAIN_EUR = 1.50
MIN_TRAINING_DAYS = 15
LABEL_BUFFER_DAYS = 5
RIDGE_PENALTY = .10
FEATURES = ("shortage", "excess", "shortage_squared", "excess_squared", "shortage_price_relief",
            "excess_price_relief", "late_imports", "late_exports")


def code_fingerprint():
    files = (Path(__file__), Path(__file__).with_name("ida2_recourse.py"), Path(__file__).with_name("ida2_later_value.py"))
    content = b"".join(path.read_text(encoding="utf-8").encode() for path in files)
    return sha256(content + pair_fingerprint().encode()).hexdigest()


def available_forecast(study, timeline, stage, later):
    rows = stage[0]
    if not timeline.equals(rows.index):
        raise ValueError("IDA2 and the overnight charge plan must share the same delivery quarters")
    index, quantiles, depth = later
    periods = timeline.get_indexer(index)
    if (periods < 0).any():
        raise ValueError("IDA3 forecasts must cover quarters in the linked plan")
    premium = stage[2][1]
    anchor = rows["da_price"].iat[-1]
    median = quantiles[:, 4]
    willingness = np.column_stack((anchor + premium[0] - median, median - (anchor - premium[1])))
    willingness = np.clip(willingness - study.auction.fee_eur_mwh, 0., 80.) / 40.
    caps = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-8) / 40.
    return periods, willingness, caps


def state_basis(positions, battery, forecast):
    positions = np.atleast_2d(positions)
    total = battery.initial_soc_mwh + charge_change(positions, battery).sum(axis=1)
    shortage = np.maximum(0., battery.target_soc_mwh - total)
    excess = np.maximum(0., total - battery.target_soc_mwh)
    where, edge, caps = forecast
    later = positions[:, where]
    charge_room = np.minimum(caps[:, 0], np.maximum(0., battery.import_mw / 4. + later))
    discharge_room = np.minimum(caps[:, 1], np.maximum(0., battery.export_mw / 4. - later))
    buy_relief = np.max(edge[:, 0] * np.minimum(1., charge_room), axis=1)
    sell_relief = np.max(edge[:, 1] * np.minimum(1., discharge_room), axis=1)
    return np.column_stack((shortage, excess, shortage ** 2, excess ** 2, shortage * buy_relief, excess * sell_relief,
                            np.maximum(0., -later[:, -16:]).sum(axis=1), np.maximum(0., later[:, -16:]).sum(axis=1)))


def order_alternatives(study, timeline, position, battery, original, stage, paths):
    menu = candidate_orders(study, timeline, position, battery, original, stage)
    pair, _ = select_pair(study, timeline, position, battery, stage, paths, *original)
    menu["new_pair"] = pair
    unique = {}
    seen = set()
    recovery = recovery_index(timeline)
    for label, (volumes, limits) in menu.items():
        key = tuple(volumes)
        if key in seen:
            continue
        if not robust_portfolio(position, volumes, battery, recovery):
            raise ValueError("A candidate exceeds power or charge limits under independent partial fills")
        unique[label] = volumes, limits
        seen.add(key)
    return unique


def history_and_forward(study):
    history, historic_audit = calibration_history(study)
    forwards, forward_audit = later_forecasts(study)
    return history, forwards, {"execution": historic_audit, "ida3": forward_audit}


def earlier_paths(day, stage, history):
    rows, quantiles, (depth, _, _) = stage
    return price_and_depth(day, rows["gate"].iat[0], rows["da_price"].to_numpy(), quantiles,
                           depth, rows["quarter"].to_numpy(), history, PATH_COUNT)


def collect(args):
    if not "2026-01-01" <= args.start <= args.end <= DESIGN_END:
        raise ValueError("Collect realized outcomes only in development and its winter warm-up")
    study = load_study(args)
    control = read_control(study, args.control_replay)
    fixed = control.loc[control["policy"].eq(CONTROL)].set_index("date")
    history, forwards, history_audit = history_and_forward(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for day in study.dates:
        stage = study.stages[ROOT][day]
        if stage[2] is None or day not in forwards:
            continue
        reports = [study.stages[market][day][0]["ida_published_at"] for market in AUCTIONS]
        if any(report.isna().any() for report in reports):
            continue
        paths, _ = earlier_paths(day, stage, history)
        if paths is None:
            continue
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        captured = {}

        def capture(_market, delivery, position, offered, limits):
            captured.update(timeline=delivery, position=position.copy(), offered=offered, limits=limits)
            return offered, limits

        replay = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={ROOT: capture})
        date = day.strftime("%Y-%m-%d")
        original_net = float(replay["net_eur"].sum())
        if abs(original_net - fixed.at[date, "net_eur"]) > .02:
            raise ValueError(f"{date}: cannot reproduce the fixed four-auction settlement")
        if not captured:
            continue
        timeline, position = captured["timeline"], captured["position"]
        quotes = captured["offered"], captured["limits"]
        eligible = timeline.get_indexer(stage[0].index)
        forward = available_forecast(study, timeline, stage, forwards[day])
        recovery = recovery_index(timeline)
        opportunities = market_opportunities(study, day, schedule, battery)
        verify_auction_execution(study, day, schedule, replay, battery, opportunities)
        context = SimpleNamespace(market=ROOT, timeline=timeline, battery=battery, committed_mwh=position, eligible=eligible)
        da = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
        ida1_cash = (replay["ida1_trade_eur"] - replay["ida1_fee_eur"] - replay["ida1_revenue_tax_eur"]).to_numpy()
        ida1_issue = replay["ida1_position_known_at"].iat[0]
        latest = max(report.max() for report in reports)
        cache, transitions = {}, {}
        for action, (offered, limits) in order_alternatives(study, timeline, position, battery, quotes, stage, paths).items():
            filled, _, cash, fee, tax, issue = clear_auction_at_gate(stage[0], eligible, offered, limits, ROOT,
                                                                    study.costs, study.auction, ida1_issue)
            key = tuple(filled), str(issue)
            if key in transitions:
                continue
            net = position + filled
            with_later = counterfactual(study, day, schedule, context, replay, (offered, limits), opportunities, cache)
            without_later = settle(schedule, da, net, ida1_cash + cash - fee - tax,
                                   battery, study.costs, study.auction, study.solver, recovery)
            actual_value = with_later - float(without_later["net_eur"].sum())
            basis = state_basis(net, battery, forward)[0]
            transitions[key] = action
            if action == "current":
                if abs(with_later - original_net) > .02:
                    raise ValueError(f"{date}: the original position must reproduce the archived IDA3 outcome")
                origin, before = basis, actual_value
                continue
            delta = basis - origin
            if np.linalg.norm(delta) > 1e-8:
                records.append({"date": date, "latest_auction_issue_utc": latest, "action": action,
                                "target_eur": actual_value - before, "total_gain_eur": with_later - original_net,
                                **dict(zip(FEATURES, delta, strict=True))})
        if (day - study.dates[0]).days % 14 == 0:
            print(f"Measured actual IDA3 continuation through {date}", flush=True)
    frame = pd.DataFrame(records)
    atomic_write(args.output / "observations.csv", frame.to_csv(index=False).encode())
    write_json(args.output / "collection.json", {**study.contract, "dates": [args.start, args.end], "days": frame["date"].nunique(),
               "samples": len(frame), "code_sha256": code_fingerprint(), "reference_sha256": fingerprint(args.control_replay / "daily.csv"),
               "forecast_audit": {**audits, "stage_history": history_audit}})
    print(f"Collected {len(frame)} distinct position changes on {frame['date'].nunique()} dates")


def fit_before(observations, date):
    gate = pd.Timestamp(ROOT.auction_gate(date.date()))
    known = observations.loc[observations["date"].le(date - pd.Timedelta(days=LABEL_BUFFER_DAYS))
                             & observations["latest_auction_issue_utc"].lt(gate)]
    days = known["date"].nunique()
    if days < MIN_TRAINING_DAYS:
        return None, {"days": days}
    fit = ridge_fit(known[list(FEATURES)].to_numpy(), known["target_eur"].to_numpy(), RIDGE_PENALTY)
    return fit, {"days": days, "examples": len(known), "forecast_gate_utc": gate.isoformat(),
                 "latest_issue_utc": known["latest_auction_issue_utc"].max().isoformat(),
                 "latest_delivery_date": known["date"].max().strftime("%Y-%m-%d")}


def choose_order(study, timeline, position, battery, stage, paths, forward, current, coefficients):
    menu = order_alternatives(study, timeline, position, battery, current, stage, paths)
    recovery = recovery_index(timeline)
    rows, _, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()
    idx = np.arange(len(timeline))
    cache, values = {}, {}
    for action, (order, quotes) in menu.items():
        fills, cash = project_joint_fills(ROOT, idx, order, quotes, paths, study.costs, study.auction)
        states = position + fills
        settled = []
        for net in states:
            key = net.tobytes()
            if key not in cache:
                cache[key] = settled_position_value(net, study, battery, recovery, anchor, premium)
            settled.append(cache[key])
        values[action] = cash + np.asarray(settled), state_basis(states, battery, forward)
    baseline, basis = values["current"]
    action, best, diagnostic = "current", MIN_GAIN_EUR, {}
    for name, (value, design) in values.items():
        if name == "current":
            continue
        gain = value - baseline
        correction = np.zeros(len(gain)) if coefficients is None else np.clip((design - basis) @ coefficients, -40., 40.)
        score = float(scenario_utility(gain + correction))
        if score > best:
            action, best = name, score
            diagnostic = {"expected_gain_eur": score, "expected_ida3_adjustment_eur": float(correction.mean())}
    return menu[action], {"action": action, "alternatives": len(menu) - 1, **diagnostic}


def fit_diagnostics(observations):
    results = []
    for date, rows in observations.loc[observations["date"].between(START, DESIGN_END)].groupby("date"):
        fit, _ = fit_before(observations, date)
        if fit is not None:
            estimated = np.clip(rows[list(FEATURES)].to_numpy() @ fit, -40., 40.)
            results.extend(zip(rows["target_eur"].to_numpy(), estimated, strict=True))
    if not results:
        return {}
    actual, forecast = np.asarray(results).T
    return {"examples": len(results), "zero_rmse_eur": float(np.sqrt(np.mean(actual ** 2))),
            "model_rmse_eur": float(np.sqrt(np.mean((actual - forecast) ** 2)))}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
                "features": list(FEATURES), "forecast_paths": PATH_COUNT, "ridge": RIDGE_PENALTY}
    if development:
        if not args.observations:
            raise ValueError("Development requires measured continuation outcomes")
        samples = pd.concat([pd.read_csv(path, parse_dates=["date", "latest_auction_issue_utc"]) for path in args.observations])
        if not samples["date"].between("2026-01-01", DESIGN_END).all():
            raise ValueError("Continuation outcomes must come from the warm-up or development")
        diagnostic = fit_diagnostics(samples)
        frozen, fit_audit = fit_before(samples, pd.Timestamp(PRIMARY_DATES[0]))
        if frozen is None:
            raise ValueError("Too few independent daily transitions to freeze a fit")
        selection = {**settings, "coefficients": frozen.tolist(), "training_audit": fit_audit,
                     "observation_sha256": [fingerprint(path) for path in args.observations]}
    else:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Historical evaluation requires frozen coefficients and the linked benchmark")
        selection = read_json(args.selection)
        if any(selection.get(key) != value for key, value in settings.items()):
            raise ValueError("Historical replay must match the development selection")
        frozen = np.asarray(selection["coefficients"], dtype=float)
        diagnostic = {}
    study = load_study(args)
    control = read_control(study, args.control_replay)
    history, forwards, history_audit = history_and_forward(study)
    decisions, cache = [], {}

    def options_for_day(policy, day, _i, stage):
        if stage[2] is None or day not in forwards:
            return {"auction_scenario_policy": auction_paths}
        if day not in cache:
            coeff, trained = fit_before(samples, day) if development else (frozen, selection["training_audit"])
            paths, release = earlier_paths(day, stage, history)
            cache[day] = coeff, paths, {"fit": trained, **release}
        coeff, paths, audit = cache[day]
        if paths is None or coeff is None:
            return {"auction_scenario_policy": auction_paths}
        targets = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=targets["opening_soc_mwh"], terminal_soc_mwh=targets["closing_soc_mwh"])

        def choose(_market, timeline, position, offered, limits):
            forward = available_forecast(study, timeline, stage, forwards[day])
            adjusted = coeff if policy == POLICIES[1] else None
            order, decision = choose_order(study, timeline, position, battery, stage, paths, forward, (offered, limits), adjusted)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, **audit, **decision})
            return order

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: choose}}

    daily, audit = replay_cases(study, control, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": selection, "fit_diagnostics": diagnostic,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "history": history_audit, "order_decisions": decisions})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--observations", type=Path, nargs="+")
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    args = parser.parse_args()
    (collect if args.collect else run)(args)


if __name__ == "__main__":
    main()
