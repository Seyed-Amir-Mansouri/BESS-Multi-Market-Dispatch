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
from .auction_gate_diagnosis import control_day_plan, load_control
from .auction_rule_report import benchmark_bounds, summarize
from .auction_scenario_paths import collect_history, intraday_horizons, save_history
from .auction_stack import AUCTIONS, bid_at_gate, clear_auction_at_gate, settle, shrink_bids
from .day_ahead_horizon import forward_forecast
from .dispatch import Battery, TradingCosts, make_solver
from .five_market_benchmark import auction_opportunities
from .ida1 import AuctionAssumptions
from .intraday_quarter_study import verify_dispatch
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS
from .omie import atomic_write
from .overnight_target_study import (
    TOLERANCE_MWH, asset_settings, auction_paths, baseline_rows, replay_contract, stages_for_days, verify_reference,
)
from .rolling_continuous import replay_day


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


def build_paths(args):
    study = load_study(args)
    first, last = study.dates[[0, -1]].strftime("%Y-%m-%d")
    settings = {**study.settings, "test_start": first, "test_end": last}
    horizons = intraday_horizons(study.market_inputs, study.imbalance, settings, study.stages)
    samples, histories = {}, {}
    for gate, stages in horizons.items():
        samples[gate], histories[gate] = collect_history(gate, stages)
        print(f"{gate}: archived {len(samples[gate])} correlated price and liquidity blocks", flush=True)
    save_history(args.output / "joint_paths.npz", histories)
    report = {**study.contract, "development_dates": [first, last], "sample_dates": samples}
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


def replay(args):
    study = load_study(args)
    model_bytes = args.model.read_bytes()
    frozen = json.loads(model_bytes)
    cutoff = study.dates[0] - pd.Timedelta(days=CALIBRATION_LAG_DAYS)
    if (pd.Timestamp(frozen["development_dates"][-1]) > cutoff or frozen["actions"] != list(ACTIONS)
            or any(frozen[key] != value for key, value in study.contract.items())):
        raise ValueError("Replay a frozen matching model on later dates after the settlement lag")
    reviewers = {"current": None, "fixed_adjustment": review_policy(frozen["markets_trained"], study.auction, simple=True),
                 "reviewer": review_policy(frozen["markets_trained"], study.auction)}
    records = []
    for day in study.dates:
        schedule, battery = study.plan(day)
        typical = study.control.loc[day]
        opportunities = market_opportunities(study, day, schedule, battery)
        for policy, reviewer in reviewers.items():
            started = perf_counter()
            result = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_bid_reviewer=reviewer)
            runtime = perf_counter() - started
            verify_dispatch(result, day, opportunities, battery, eligible_auctions=AUCTIONS)
            net = float(result["net_eur"].sum())
            if policy == "current" and abs(net - typical["net_eur"]) >= .02:
                raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the control on evaluation dates")
            records.append({"date": day.date().isoformat(), "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + typical["inventory_value_change_eur"],
                            "recovery_mwh": float(result["deviation_mwh"].abs().sum()), "runtime_seconds": runtime,
                            **{f"{market.lower()}_filled_mwh": float(result[f"{market.lower()}_filled_mwh"].abs().sum())
                               for market in AUCTIONS}})
        print(f"{day:%Y-%m-%d}: compared current, fixed-adjustment and learned auction bids", flush=True)
    atomic_write(args.output / "daily.csv", pd.DataFrame(records).to_csv(index=False).encode())
    audit = {**study.contract, "dates": study.dates.strftime("%Y-%m-%d").tolist(), "policies": list(reviewers),
             "development_dates": frozen["development_dates"], "solver": study.solver[0],
             "review_model_sha256": sha256(model_bytes).hexdigest()}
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
    evaluation = subparsers.add_parser("replay")
    scoring = subparsers.add_parser("score")
    training.add_argument("--development", nargs="+", type=Path, required=True)
    evaluation.add_argument("--model", type=Path, required=True)
    scoring.add_argument("--replays", nargs="+", type=Path, required=True)
    scoring.add_argument("--control", type=Path, required=True)
    scoring.add_argument("--benchmark", type=Path, required=True)
    for command in (collection, scenarios, evaluation):
        for key in ("baseline", "control"):
            command.add_argument(f"--{key}", type=Path, required=True)
        for key in MARKET_INPUT_DEFAULTS:
            command.add_argument(f"--{key}", type=Path)
        command.add_argument("--start")
        command.add_argument("--end")
        command.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    for command in (collection, scenarios, training, evaluation, scoring):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"collect": collect, "paths": build_paths, "train": train, "replay": replay, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
