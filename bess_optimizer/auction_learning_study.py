"""Collect, train and replay auction bid revisions on linked four-market days."""

import argparse
import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .auction_bid_review import ACTIONS, CALIBRATION_LAG_DAYS, bid_candidates, calibrate_market, review_policy
from .auction_execution_audit import auction_profit_breakdown, verify_auction_execution
from .auction_gate_diagnosis import control_day_plan, load_control
from .auction_rule_report import benchmark_bounds, summarize
from .auction_scenario_paths import GATES, collect_history, day_ahead_horizon, intraday_horizons, load_history, save_history
from .auction_stack import AUCTIONS, bid_at_gate, clear_auction_at_gate, settle, shrink_bids
from .auction_lsmc import fit_backward, intraday_policies, revise_day_ahead
from .day_ahead_bid_review import DA_ACTIONS, day_ahead_candidates, day_ahead_reviewer
from .day_ahead_horizon import forward_forecast
from .dispatch import Battery, TradingCosts, make_solver
from .five_market_benchmark import auction_opportunities
from .ida1 import AuctionAssumptions
from .ida1_bid_review import IDA1_ACTIONS, ida1_candidates, ida1_reviewer
from .ida1_fill_guard import calibrate_charge_guard, charge_risks
from .intraday_quarter_study import verify_dispatch
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS
from .omie import atomic_write
from .overnight_target_study import (
    TOLERANCE_MWH, asset_settings, auction_paths, baseline_rows, replay_contract, stages_for_days, verify_reference,
)
from .rolling_continuous import replay_day

IDA1_FIXED_ADJUSTMENT = "ida1_fixed_adjustment"
IDA1_CHARGE_GUARD = "ida1_charge_guard"
IDA1_SIZED_GUARD = "ida1_sized_guard"


@dataclass
class Study:
    control: pd.DataFrame
    dates: pd.DatetimeIndex
    last: pd.Timestamp
    settings: dict
    contract: dict
    battery: Battery
    costs: TradingCosts
    auction: AuctionAssumptions
    solver: tuple
    stages: dict
    sessions: dict
    forward: pd.Series
    market_inputs: tuple
    imbalance: pd.DataFrame

    def plan(self, day):
        da_costs = replace(self.costs, import_eur_mwh=self.costs.import_eur_mwh + self.auction.final_import_fee_eur_mwh)
        return control_day_plan(day, self.sessions, self.forward, self.last, self.control.loc[day], self.battery,
                                da_costs, self.contract["overnight_bounds_mwh"], self.solver)

    def replay(self, day, schedule, battery, **hooks):
        result, _ = replay_day(schedule, day, self.stages, {}, np.zeros(2), battery, self.costs, self.auction,
                               self.auction, self.solver, self.settings["risk_weight"], TOLERANCE_MWH, None, 0.,
                               eligible_auctions=AUCTIONS, **hooks)
        return result


def load_study(args):
    control, days = load_control(args.control / "daily.csv")
    first, last = pd.Timestamp(args.start or days[0]), pd.Timestamp(args.end or days[-1])
    if not days[0] <= first <= last <= days[-1]:
        raise ValueError("Choose dates within the linked four-auction control")
    options = SimpleNamespace(**vars(args), reference=None, replay_window=[days[0], days[-1]])
    settings, _, inputs, hashes, imbalance, rows = baseline_rows(options)
    battery, costs, auction, bounds = asset_settings(settings, None)
    contract = replay_contract(settings, hashes, bounds, AUCTIONS)
    verify_reference(args.control, control, contract)
    stages = stages_for_days(inputs, imbalance, settings, first, last)
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    forward, actual, _ = forward_forecast(inputs, settings, timeline)
    np.testing.assert_allclose(actual, rows["price_eur_mwh"], atol=1e-8, rtol=0)
    return Study(control, pd.date_range(first, last), days[-1], settings, contract, battery, costs, auction,
                 make_solver(args.solver), stages, dict(tuple(rows.groupby("date", sort=True))),
                 pd.Series(forward, index=timeline), inputs, imbalance)


def build_horizons(study):
    first, last = study.dates[[0, -1]].strftime("%Y-%m-%d")
    settings = {**study.settings, "test_start": first, "test_end": last}
    horizons = intraday_horizons(study.market_inputs, study.imbalance, settings, study.stages)
    horizons[Market.DAY_AHEAD] = day_ahead_horizon(study.market_inputs, study.imbalance, settings, study.sessions, study.dates)
    return horizons


def build_paths(args):
    study = load_study(args)
    horizons = build_horizons(study)
    first, last = study.dates[[0, -1]].strftime("%Y-%m-%d")
    samples, histories = {}, {}
    for gate, stages in horizons.items():
        samples[gate], histories[gate] = collect_history(gate, stages)
        print(f"{gate}: archived {len(samples[gate])} correlated price and liquidity blocks", flush=True)
    save_history(args.output / "joint_paths.npz", histories)
    report = {**study.contract, "development_dates": [first, last], "sample_dates": samples,
              "requires_previous_result_before_next_gate": True}
    atomic_write(args.output / "joint_paths.json", json.dumps(report, indent=2, allow_nan=False).encode())


def known_case(study, day, schedule, battery):
    known = {}

    def remember(context):
        known[context.market] = context
        return np.ones(len(context.timeline))

    result = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_bid_reviewer=remember)
    if abs(result["net_eur"].sum() - study.control.at[day, "net_eur"]) >= .02:
        raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the control's after-cost profit")
    return result, known


def market_opportunities(study, day, schedule, battery):
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    return {market: {item.period: item for item in auction_opportunities(study.stages[market][day], timeline,
                                                                        battery, study.auction)} for market in AUCTIONS}


def counterfactual(study, day, schedule, context, control, orders, opportunities, cache):
    market, timeline, battery = context.market, context.timeline, context.battery
    stage_number = AUCTIONS.index(market)
    prior_markets = AUCTIONS[:stage_number]
    fields = ("trade_eur", "fee_eur", "revenue_tax_eur", "filled_mwh")
    ledger = {f"{item.lower()}_{name}": control[f"{item.lower()}_{name}"].to_numpy() for item in prior_markets for name in fields}
    issue = control[f"{prior_markets[-1].lower()}_position_known_at"].iat[0] if prior_markets else None
    da = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
    previous_net = da + sum(ledger[f"{item.lower()}_filled_mwh"] for item in prior_markets)
    np.testing.assert_allclose(previous_net, context.committed_mwh, atol=1e-8, rtol=0)
    net = context.committed_mwh.copy()
    cash = np.zeros(len(timeline))
    for item in prior_markets:
        tag = item.lower()
        cash += ledger[f"{tag}_trade_eur"] - ledger[f"{tag}_fee_eur"] - ledger[f"{tag}_revenue_tax_eur"]
    current_rows = study.stages[market][day][0]
    filled, _, trade, fees, tax, issue = clear_auction_at_gate(current_rows, context.eligible, *orders, market,
                                                               study.costs, study.auction, issue)
    cache_key = (filled.tobytes(), str(issue))
    if cache_key in cache:
        return cache[cache_key]
    ledger.update({f"{market.lower()}_{field}": values for field, values in zip(fields, (trade, fees, tax, filled), strict=True)})
    net += filled
    cash += trade - fees - tax
    recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
    for later in AUCTIONS[stage_number + 1:]:
        rows, estimates, inputs = study.stages[later][day]
        if inputs is not None:
            volume, premiums, paths = inputs
            inputs = volume, premiums, auction_paths(later, timeline, net, rows["da_price"], estimates, volume, paths)
        fills, settled, entries, issue = bid_at_gate(later, (rows, estimates, inputs), timeline, net, battery,
                                                     study.costs, study.auction, study.solver, study.settings["risk_weight"],
                                                     issue, TOLERANCE_MWH, recovery_start=recovery)
        net += fills
        cash += settled
        ledger.update(entries)
    physical = settle(schedule, da, net, cash, battery, study.costs, study.auction, study.solver, recovery)
    result = schedule.assign(**physical, **ledger, continuous_trade_eur=0., continuous_fee_eur=0., continuous_revenue_tax_eur=0.)
    verify_dispatch(result, day, opportunities, battery, eligible_auctions=AUCTIONS)
    profit = float(result["net_eur"].sum())
    cache[cache_key] = profit
    return profit


def collect(args):
    study = load_study(args)
    records = []
    for day in study.dates:
        schedule, battery = study.plan(day)
        control, pre_gate = known_case(study, day, schedule, battery)
        original = float(control["net_eur"].sum())
        opportunities = market_opportunities(study, day, schedule, battery)
        for market, context in pre_gate.items():
            proposals, features = bid_candidates(context, study.auction)
            cache, gains = {}, []
            for action, weights in proposals.items():
                orders = shrink_bids(context.proposed_mw, context.limit_eur_mwh, weights)
                profit = counterfactual(study, day, schedule, context, control, orders, opportunities, cache)
                if action == "keep" and abs(profit - original) >= .02:
                    raise ValueError(f"{day:%Y-%m-%d}: replaying from {market} alters the original cash")
                gains.append(profit - original)
            records.append(features.assign(date=day.date().isoformat(), market=market, gain_eur=gains))
        print(f"{day:%Y-%m-%d}: verified counterfactual bids at {len(pre_gate)} auction gates", flush=True)
    paths = pd.concat(records, ignore_index=True)
    atomic_write(args.output / "counterfactuals.csv", paths.to_csv(index=False).encode())
    audit = {**study.contract, "dates": study.dates.strftime("%Y-%m-%d").tolist(), "actions": ACTIONS,
             "gates": int(paths[["date", "market"]].drop_duplicates().shape[0])}
    atomic_write(args.output / "collection.json", json.dumps(audit, indent=2, allow_nan=False).encode())


def read_collection(folders):
    reports = [json.loads((folder / "collection.json").read_text(encoding="utf-8")) for folder in folders]
    dates = [day for report in reports for day in report.pop("dates")]
    for report in reports:
        report.pop("gates")
    if (not dates or dates != pd.date_range(dates[0], dates[-1]).strftime("%Y-%m-%d").tolist()
            or any(report != reports[0] for report in reports) or reports[0]["actions"] != list(ACTIONS)):
        raise ValueError("Use contiguous development records with the same market and asset settings")
    data = pd.concat([pd.read_csv(folder / "counterfactuals.csv") for folder in folders], ignore_index=True)
    if (not data["date"].isin(dates).all() or not set(data["market"]).issubset(AUCTIONS)
            or data.duplicated(["date", "market", "action"]).any() or not np.isfinite(data["gain_eur"]).all()
            or not data.groupby(["date", "market"])["action"].agg(set).map(lambda group: group == set(ACTIONS)).all()):
        raise ValueError("The development ledger must contain one outcome per candidate at each recorded gate")
    return dates, reports[0], data


def train(args):
    dates, contract, data = read_collection(args.development)
    models = {market: calibrate_market(rows) for market, rows in data.groupby("market", sort=False)
              if rows["date"].nunique() >= 40}
    if not models:
        raise ValueError("Collect at least 40 distinct bidding dates for one market")
    report = {**contract, "development_dates": [dates[0], dates[-1]], "markets_trained": models}
    atomic_write(args.output / "review_model.json", json.dumps(report, indent=2, allow_nan=False).encode())
    for market, result in models.items():
        print(f"{market}: {result['training_days']} bidding days. Validation gain €{result['gain_eur']:.2f}. "
              f"Fixed adjustment gain €{result['simple_gain_eur']:.2f}.")


def train_day_ahead(args):
    study = load_study(args)
    records = []
    for day in study.dates:
        schedule, battery = study.plan(day)
        base = float(study.control.at[day, "net_eur"])
        portfolios, features = day_ahead_candidates(study, schedule, battery)
        opportunities = market_opportunities(study, day, schedule, battery)
        cash = {}
        for action, alternative in portfolios.items():
            key = (alternative["exported_mwh"].to_numpy() - alternative["imported_mwh"].to_numpy()).tobytes()
            if key not in cash:
                result = study.replay(day, alternative, battery, auction_scenario_policy=auction_paths)
                verify_dispatch(result, day, opportunities, battery, eligible_auctions=AUCTIONS)
                cash[key] = float(result["net_eur"].sum())
            if action == "keep" and abs(cash[key] - base) > .02:
                raise ValueError(f"{day:%Y-%m-%d}: day-ahead review cannot reproduce the control")
            features.loc[features["action"].eq(action), "gain_eur"] = cash[key] - base
        records.append(features.assign(date=day.date().isoformat()))
        print(f"{day:%Y-%m-%d}: settled {len(cash)} distinct day-ahead portfolios", flush=True)
    outcomes = pd.concat(records, ignore_index=True)
    atomic_write(args.output / "da_counterfactuals.csv", outcomes.to_csv(index=False).encode())
    model = calibrate_market(outcomes, DA_ACTIONS)
    report = {**study.contract, "development_dates": study.dates[[0, -1]].strftime("%Y-%m-%d").tolist(),
              "actions": DA_ACTIONS, "model": model}
    atomic_write(args.output / "da_reviewer.json", json.dumps(report, indent=2, allow_nan=False).encode())


def train_ida1(args):
    study = load_study(args)
    records = []
    for day in study.dates:
        stage = study.stages[Market.IDA1][day]
        if stage[2] is None:
            continue
        schedule, battery = study.plan(day)
        control, _ = known_case(study, day, schedule, battery)
        timeline = pd.DatetimeIndex(schedule["delivery_utc"])
        position = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
        original = float(control["net_eur"].sum())
        proposals, features, context = ida1_candidates(study, day, timeline, position, battery,
                                                       control["ida1_bid_mw"].to_numpy(), control["ida1_limit_eur_mwh"].to_numpy())
        if args.charge_guard:
            features = features.join(charge_risks(context, proposals, study.costs, study.auction), on="action")
        opportunities = market_opportunities(study, day, schedule, battery)
        cache, gains = {}, []
        for action, orders in proposals.items():
            profit = counterfactual(study, day, schedule, context, control, orders, opportunities, cache)
            if action == "keep" and abs(profit - original) > .02:
                raise ValueError(f"{day:%Y-%m-%d}: first-auction review cannot reproduce the control")
            gains.append(profit - original)
        records.append(features.assign(date=day.date().isoformat(), gain_eur=gains))
        print(f"{day:%Y-%m-%d}: verified {len(cache)} executable first-auction portfolios", flush=True)
    outcomes = pd.concat(records, ignore_index=True)
    atomic_write(args.output / "ida1_counterfactuals.csv", outcomes.to_csv(index=False).encode())
    model = calibrate_charge_guard(outcomes) if args.charge_guard else calibrate_market(outcomes, IDA1_ACTIONS)
    report = {**study.contract, "development_dates": study.dates[[0, -1]].strftime("%Y-%m-%d").tolist(),
              "actions": IDA1_ACTIONS, "model": model}
    filename = "ida1_charge_guard.json" if args.charge_guard else "ida1_reviewer.json"
    atomic_write(args.output / filename, json.dumps(report, indent=2, allow_nan=False).encode())


def lsmc_replay(study, day, schedule, battery, histories, horizons, models, scale, reviewer=None, da_review=None, ida1_review=None):
    hooks, used = intraday_policies(study, day, battery, histories, horizons, models, scale)
    adjusted, da_revised = revise_day_ahead(study, day, schedule, battery, histories[Market.DAY_AHEAD], horizons, models, scale)
    if da_review is not None:
        adjusted, action = da_review(study, adjusted, battery)
        da_revised |= action != "keep"
    else:
        action = None
    order_policies = ida1_review(study, day, battery) if ida1_review is not None else None
    result = study.replay(day, adjusted, battery, **hooks, auction_bid_reviewer=reviewer, auction_order_policies=order_policies)
    return result, used, da_revised, adjusted, action


def fit_lsmc(args):
    study = load_study(args)
    split = int(.72 * len(study.dates))
    first_validation = study.dates[split]
    fitting = study.dates[study.dates <= first_validation - pd.Timedelta(days=CALIBRATION_LAG_DAYS)]
    validation = study.dates[split:]
    if args.stride < 1 or len(fitting[::args.stride]) < 40 or len(validation) < 15:
        raise ValueError("Use enough development days for a separate fitting and validation window")
    horizons = build_horizons(study)
    sample_dates, histories = {}, {}
    for gate, stages in horizons.items():
        sample_dates[gate], histories[gate] = collect_history(gate, stages)
    path_file = args.output / "joint_paths.npz"
    save_history(path_file, histories)
    models = fit_backward(study, histories, horizons, fitting, args.stride)
    dates = study.dates[[0, -1]].strftime("%Y-%m-%d").tolist()
    document = {**study.contract, "development_dates": dates, "fit_dates": fitting[[0, -1]].strftime("%Y-%m-%d").tolist(),
                "validation_dates": validation[[0, -1]].strftime("%Y-%m-%d").tolist(), "stride": args.stride,
                "joint_paths_sha256": sha256(path_file.read_bytes()).hexdigest(), "sample_dates": sample_dates,
                "models": models, "scales": [.25, .5, 1.]}
    # Keep the completed regressions if the separate policy validation is interrupted.
    atomic_write(args.output / "lsmc_fitted.json", json.dumps(document, indent=2, allow_nan=False).encode())
    calibrate_continuation(study, histories, horizons, document, args.output)


def calibrate_continuation(study, histories, horizons, document, output):
    dates = pd.date_range(*document["validation_dates"])
    if not dates.isin(study.dates).all() or pd.Timestamp(document["fit_dates"][-1]) > dates[0] - pd.Timedelta(days=CALIBRATION_LAG_DAYS):
        raise ValueError("Continuation validation needs the original dates, after the training cutoff")
    records = []
    for day in dates:
        schedule, battery = study.plan(day)
        opportunities = market_opportunities(study, day, schedule, battery)
        for scale in (0., *document["scales"]):
            result, _, _, adjusted, _ = lsmc_replay(study, day, schedule, battery, histories, horizons, document["models"], scale)
            verify_auction_execution(study, day, adjusted, result, battery, opportunities)
            records.append({"date": day.date().isoformat(), "scale": scale, "net_eur": float(result["net_eur"].sum())})
        print(f"{day:%Y-%m-%d}: validated the continuation value at three strengths", flush=True)
    series = pd.DataFrame(records)
    cash = series.groupby("scale")["net_eur"].sum()
    scale = max(document["scales"], key=lambda choice: (cash[choice], -choice))
    results = {str(choice): float(profit - cash[0.]) for choice, profit in cash.items()}
    trained = {**document, "chosen_scale": scale, "validation_gain_eur_vs_scenarios_only": results}
    atomic_write(output / "lsmc_calibration.csv", series.to_csv(index=False).encode())
    atomic_write(output / "lsmc_model.json", json.dumps(trained, indent=2, allow_nan=False).encode())
    print(f"Frozen continuation scale {scale}: €{results[str(scale)]:.2f} validation difference from joint scenarios alone")


def validate_saved_continuation(args):
    study = load_study(args)
    document = json.loads(args.fitted.read_text(encoding="utf-8"))
    path_file = args.fitted.with_name("joint_paths.npz")
    serialized = path_file.read_bytes()
    if (any(document[key] != value for key, value in study.contract.items())
            or sha256(serialized).hexdigest() != document["joint_paths_sha256"]):
        raise ValueError("Continuation validation must use the original contract and scenario archive")
    histories = load_history(path_file)
    horizons = build_horizons(study)
    atomic_write(args.output / "joint_paths.npz", serialized)
    calibrate_continuation(study, histories, horizons, document, args.output)


def read_review_model(path, actions, contract, cutoff):
    contents = path.read_bytes()
    document = json.loads(contents)
    if (pd.Timestamp(document["development_dates"][-1]) > cutoff or document["actions"] != list(actions)
            or any(document[key] != value for key, value in contract.items())):
        raise ValueError(f"{path.name} must match the four-auction control and finish training before the settlement lag")
    return document, sha256(contents).hexdigest()


def replay(args):
    if args.fixed_ida1_only:
        if args.ida1_review is None or any((args.model, args.da_review, args.lsmc)):
            raise ValueError("Supply only --ida1-review with --fixed-ida1-only")
    elif args.model is None:
        raise ValueError("Supply --model for the full auction review")
    if args.ida1_guard is not None and not args.fixed_ida1_only:
        raise ValueError("Replay the IDA1 charge guard alongside --fixed-ida1-only")
    study = load_study(args)
    cutoff = study.dates[0] - pd.Timedelta(days=CALIBRATION_LAG_DAYS)
    optional, provenance, actions_at_gate = {}, {}, {}
    review_modes = ((IDA1_FIXED_ADJUSTMENT, True),) if args.fixed_ida1_only else (("fixed_adjustment", True), ("reviewer", False))
    for name, path, actions, make_reviewer in (("da", args.da_review, DA_ACTIONS, day_ahead_reviewer),
                                               ("ida1", args.ida1_review, IDA1_ACTIONS, ida1_reviewer)):
        if path is not None:
            document, fingerprint = read_review_model(path, actions, study.contract, cutoff)
            kwargs = {"observe": actions_at_gate.__setitem__} if name == "ida1" else {}
            optional[name] = {policy: make_reviewer(document["model"], simple=simple, **kwargs)
                              for policy, simple in review_modes}
            provenance[f"{name}_review_model_sha256"] = fingerprint
            provenance[f"{name}_review_development_dates"] = document["development_dates"]
    da_policies, ida1_policies = optional.get("da", {}), optional.get("ida1", {})
    reviewers = {"current": None}
    if args.fixed_ida1_only:
        reviewers[IDA1_FIXED_ADJUSTMENT] = None
        development_dates = provenance["ida1_review_development_dates"]
        if args.ida1_guard is not None:
            guard, guard_hash = read_review_model(args.ida1_guard, IDA1_ACTIONS, study.contract, cutoff)
            if guard["development_dates"] != development_dates:
                raise ValueError("Match the fixed rule and charge guard development dates")
            for policy, mode in ((IDA1_CHARGE_GUARD, "screen"), (IDA1_SIZED_GUARD, "resize")):
                reviewers[policy] = None
                ida1_policies[policy] = ida1_reviewer(guard["model"], observe=actions_at_gate.__setitem__, guard_mode=mode)
            provenance["ida1_guard_model_sha256"] = guard_hash
    else:
        frozen, review_sha = read_review_model(args.model, ACTIONS, study.contract, cutoff)
        provenance["review_model_sha256"] = review_sha
        development_dates = frozen["development_dates"]
        for policy, simple in review_modes:
            reviewers[policy] = review_policy(frozen["markets_trained"], study.auction, simple=simple,
                                              observe=actions_at_gate.__setitem__)
    lsmc_bytes = args.lsmc.read_bytes() if args.lsmc else None
    if lsmc_bytes is not None:
        trained = json.loads(lsmc_bytes)
        paths = args.lsmc.with_name("joint_paths.npz")
        if (pd.Timestamp(trained["development_dates"][-1]) > cutoff
                or any(trained[key] != value for key, value in study.contract.items())
                or sha256(paths.read_bytes()).hexdigest() != trained["joint_paths_sha256"]):
            raise ValueError("Replay the continuation model with its frozen paths on strictly later dates")
        histories, horizons = load_history(paths), build_horizons(study)
        if set(histories) != set(GATES):
            raise ValueError("A joint scenario archive must cover all four auction gates")
        reviewers.update(joint_scenarios=None, lsmc=None, combined=reviewers["reviewer"])
    records = []
    settlement = []
    for day in study.dates:
        schedule, battery = study.plan(day)
        typical = study.control.loc[day]
        opportunities = market_opportunities(study, day, schedule, battery)
        for policy, reviewer in reviewers.items():
            started = perf_counter()
            sampled, da_revised = set(), False
            actions_at_gate.clear()
            if policy in ("joint_scenarios", "lsmc", "combined"):
                scale = 0. if policy == "joint_scenarios" else trained["chosen_scale"]
                da_review = da_policies.get("reviewer") if policy == "combined" else None
                ida1_review = ida1_policies.get("reviewer") if policy == "combined" else None
                result, sampled, da_revised, adjusted, action = lsmc_replay(study, day, schedule, battery, histories, horizons,
                                                                           trained["models"], scale, reviewer, da_review, ida1_review)
                if action is not None:
                    actions_at_gate[Market.DAY_AHEAD] = action
            else:
                adjusted = schedule
                if policy in da_policies:
                    adjusted, action = da_policies[policy](study, schedule, battery)
                    da_revised = action != "keep"
                    actions_at_gate[Market.DAY_AHEAD] = action
                orders = ida1_policies[policy](study, day, battery) if policy in ida1_policies else None
                result = study.replay(day, adjusted, battery, auction_scenario_policy=auction_paths, auction_bid_reviewer=reviewer,
                                      auction_order_policies=orders)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, adjusted, result, battery, opportunities)
            net = float(result["net_eur"].sum())
            if policy == "current" and abs(net - typical["net_eur"]) >= .02:
                raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the control on evaluation dates")
            if args.profit_breakdown:
                settlement.append(auction_profit_breakdown(adjusted, result, battery).assign(date=day.date().isoformat(), policy=policy))
            records.append({"date": day.date().isoformat(), "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + typical["inventory_value_change_eur"],
                            "recovery_mwh": float(result["deviation_mwh"].abs().sum()), "runtime_seconds": runtime,
                            "da_revised": da_revised, **execution,
                            **{f"{market.lower()}_review": actions_at_gate.get(market, "inactive") for market in GATES},
                            **{f"sampled_{market.lower()}": market in sampled for market in AUCTIONS},
                            **{f"{market.lower()}_filled_mwh": float(result[f"{market.lower()}_filled_mwh"].abs().sum())
                               for market in AUCTIONS}})
        print(f"{day:%Y-%m-%d}: compared {len(reviewers)} auction policies", flush=True)
    atomic_write(args.output / "daily.csv", pd.DataFrame(records).to_csv(index=False).encode())
    if settlement:
        atomic_write(args.output / "settlement.csv", pd.concat(settlement, ignore_index=True).to_csv(index=False).encode())
    audit = {**study.contract, "dates": study.dates.strftime("%Y-%m-%d").tolist(), "policies": list(reviewers),
             "development_dates": development_dates, "solver": study.solver[0],
             "submission_audit": "partial_fill_extrema", **provenance}
    if lsmc_bytes is not None:
        audit["lsmc_model_sha256"] = sha256(lsmc_bytes).hexdigest()
        audit["lsmc_development_dates"] = trained["development_dates"]
    atomic_write(args.output / "replay.json", json.dumps(audit, indent=2, allow_nan=False).encode())


def score(args):
    audits = [json.loads((run / "replay.json").read_text(encoding="utf-8")) for run in args.replays]
    dates = [day for audit in audits for day in audit.pop("dates")]
    contract = audits[0]
    if (not dates or dates != pd.date_range(dates[0], dates[-1]).strftime("%Y-%m-%d").tolist()
            or any(audit != contract for audit in audits) or contract["development_dates"][-1] >= dates[0]):
        raise ValueError("Score matching runs in delivery-date order after model development")
    results = pd.concat([pd.read_csv(run / "daily.csv") for run in args.replays], ignore_index=True)
    paired = results.pivot(index="date", columns="policy", values="net_eur")
    if (paired.index.tolist() != dates or set(paired) != set(contract["policies"]) or not np.isfinite(paired).all().all()):
        raise ValueError("Every policy must have one complete result on each of the same dates")
    control, _ = load_control(args.control / "daily.csv")
    base = results.loc[results["policy"].eq("current")].set_index("date")
    columns = ["net_eur", "net_with_inventory_eur"]
    np.testing.assert_allclose(base[columns], control.loc[pd.to_datetime(dates), columns], atol=.02, rtol=0)
    audit = json.loads((args.benchmark / "benchmark.json").read_text(encoding="utf-8"))
    for fragment in audit.get("benchmark_audit", [audit]):
        if not fragment["fixed_overnight_target"] or any(fragment[k] != contract[k] for k in ("control_settings", "markets")):
            raise ValueError("The benchmark must use the same four markets and fixed overnight target policy")
    bounds = benchmark_bounds(args.benchmark / "blocks.csv", audit, contract, base, control, paired)
    metrics = summarize(results, benchmark=bounds)
    for policy, rows in results.groupby("policy"):
        metrics[policy]["runtime_seconds"] = float(rows["runtime_seconds"].sum())
        metrics[policy]["ida1_filled_mwh"] = float(rows["ida1_filled_mwh"].sum())
        if "da_revised" in rows:
            metrics[policy]["da_revised_days"] = int(rows["da_revised"].sum())
        reviewed = {}
        for market in GATES:
            field = f"{market.lower()}_review"
            if field in rows:
                reviewed[market] = rows[field].value_counts().to_dict()
        if reviewed:
            metrics[policy]["bid_review_actions"] = reviewed
        for market in AUCTIONS:
            field = f"sampled_{market.lower()}"
            if field in rows:
                metrics[policy][field] = int(rows[field].sum())
            submissions = f"{market.lower()}_submitted_quarters"
            if submissions in rows:
                metrics[policy][submissions] = int(rows[submissions].sum())
    report = {**contract, "dates": [dates[0], dates[-1]], "days": len(dates), "perfect_foresight_eur": bounds,
              "results": metrics}
    atomic_write(args.output / "auction_learning_comparison.json", json.dumps(report, indent=2, allow_nan=False).encode())
    atomic_write(args.output / "paired_daily.csv", results.to_csv(index=False).encode())
    for policy, values in metrics.items():
        print(f"{policy}: €{values['net_profit_eur']:.2f} net, €{values['gain_eur']:.2f} change")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collection = subparsers.add_parser("collect")
    scenarios = subparsers.add_parser("paths")
    training = subparsers.add_parser("train")
    continuation = subparsers.add_parser("lsmc-train")
    continuation_validation = subparsers.add_parser("lsmc-validate")
    day_ahead_training = subparsers.add_parser("da-review-train")
    ida1_training = subparsers.add_parser("ida1-review-train")
    evaluation = subparsers.add_parser("replay")
    scoring = subparsers.add_parser("score")
    training.add_argument("--development", nargs="+", type=Path, required=True)
    evaluation.add_argument("--model", type=Path)
    evaluation.add_argument("--lsmc", type=Path)
    evaluation.add_argument("--da-review", type=Path)
    evaluation.add_argument("--ida1-review", type=Path)
    evaluation.add_argument("--ida1-guard", type=Path, help="Also replay the frozen IDA1 charge guard")
    evaluation.add_argument("--fixed-ida1-only", action="store_true",
                            help="Replay the control and an IDA1-only fixed review with only --ida1-review")
    evaluation.add_argument("--profit-breakdown", action="store_true", help="Save quarter-hour cash, fills and charge corrections")
    continuation.add_argument("--stride", type=int, default=1)
    ida1_training.add_argument("--charge-guard", action="store_true", help="Calibrate limits on additional unmatched charge")
    continuation_validation.add_argument("--fitted", type=Path, required=True)
    scoring.add_argument("--replays", nargs="+", type=Path, required=True)
    scoring.add_argument("--control", type=Path, required=True)
    scoring.add_argument("--benchmark", type=Path, required=True)
    for command in (collection, scenarios, continuation, continuation_validation, day_ahead_training, ida1_training, evaluation):
        for key in ("baseline", "control"):
            command.add_argument(f"--{key}", type=Path, required=True)
        for key in MARKET_INPUT_DEFAULTS:
            command.add_argument(f"--{key}", type=Path)
        command.add_argument("--start")
        command.add_argument("--end")
        command.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    for command in (collection, scenarios, training, continuation, continuation_validation, day_ahead_training, ida1_training, evaluation, scoring):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actions = {"collect": collect, "paths": build_paths, "train": train, "lsmc-train": fit_lsmc, "lsmc-validate": validate_saved_continuation,
               "da-review-train": train_day_ahead,
               "ida1-review-train": train_ida1,
               "replay": replay, "score": score}
    actions[args.command](args)


if __name__ == "__main__":
    main()
