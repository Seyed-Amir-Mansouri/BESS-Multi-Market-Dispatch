"""Match historical days using earlier day-ahead and IDA3 clearing prices."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_history import confirmed_issues, confirmed_prices, gate_times
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, match_quality, read_control, score, target_checks
from experiments.auction_timing_error_boost import amplify_nearest, code_fingerprint as boost_fingerprint
from experiments.auction_timing_feedback import feedback_paths, make_observation
from experiments.auction_timing_neighborhood import neighbor_paths


POLICIES = ("lagged_da_match", "lagged_ida_match")


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + boost_fingerprint().encode()).hexdigest()


def lag_market_profiles(auctions):
    raw = auctions.loc[auctions["market"].isin(("DA", "IDA3")) & auctions["duration_minutes"].eq(15)].copy()
    raw["date"] = pd.to_datetime(raw["delivery_date"])
    raw["delivery_utc"] = pd.to_datetime(raw["delivery_utc"], utc=True, format="mixed")
    raw = raw.sort_values("delivery_utc")
    raw["block"] = raw["delivery_utc"].dt.tz_convert(MADRID).dt.hour // 4
    da = raw.loc[raw["market"].eq("DA")].copy()
    one = pd.Timedelta(days=1)
    da["known"] = confirmed_prices(da)
    next_gate = gate_times(da["date"] + one, Market.DAY_AHEAD)
    da = da.loc[da["known"].lt(next_gate)]
    da["price_shape"] = da["price_eur_mwh"] - da.groupby("date")["price_eur_mwh"].transform("median")
    da_shape = da.groupby(["date", "block"])["price_shape"].mean().unstack().clip(-120., 120.)
    da_issue = da.groupby("date")["known"].max()
    ida = raw.loc[raw["market"].eq("IDA3") & raw["status"].eq("cleared")].copy()
    ida["known"] = confirmed_issues(ida["volume_report_issued_at"], gate_times(ida["date"], Market.IDA3))
    ida = ida.loc[ida["known"].lt(gate_times(ida["date"] + one, Market.DAY_AHEAD))]
    ida["spread"] = ida["price_eur_mwh"] - ida["delivery_utc"].map(da.set_index("delivery_utc")["price_eur_mwh"])
    stats = ida.groupby(["date", "block"])["spread"].agg(["count", "mean"])
    spread = stats["mean"].where(stats["count"].eq(16)).unstack().reindex(columns=[3, 4, 5]).dropna().clip(-100., 100.)
    ida_issue = ida.groupby("date")["known"].max().loc[spread.index]
    for array in (da_shape, da_issue, spread, ida_issue):
        array.index += one
    da_shape.columns = pd.MultiIndex.from_product([["lagged_da"], da_shape.columns])
    spread.columns = pd.MultiIndex.from_product([["lagged_ida3"], spread.columns])
    return da_shape * 20., spread * 20., da_issue, ida_issue


def use_market_shape(day, quarters, context, fixed, feedback, history, feature_sets, policies):
    da, ida, da_issue, ida_issue = feature_sets
    raw, issued, profiles = history
    shapes = {"lagged_da_match": profiles.join(da.fillna(0.)),
              "lagged_ida_match": profiles.join(da.fillna(0.)).join(ida.fillna(0.))}
    prices, audit = {}, {}
    for policy in policies:
        columns = shapes[policy].columns.get_level_values(0)
        table = shapes[policy]
        if day not in da_issue.index:
            table = table.loc[:, columns != "lagged_da"]
        if day not in ida_issue.index:
            table = table.loc[:, table.columns.get_level_values(0) != "lagged_ida3"]
        table = table.fillna({name: 0. for name in table.columns if name[0].startswith("lagged_")})
        used = raw, issued, table
        closest, details = neighbor_paths(day, quarters, context, fixed, used, ("nearest_neighbors",))
        match = match_quality(day, quarters, used)
        values, weight = amplify_nearest(context, closest["nearest_neighbors"], fixed, feedback,
                                         details["effective_days"].get("nearest_neighbors", 0.), match)
        prices[policy] = values["reliable_error"]
        audit[policy] = {"weight": weight, "price_issue_utc": details["latest_issue_utc"],
                         "lag_da_issue_utc": da_issue.at[day].isoformat() if day in da_issue.index else None,
                         "lag_ida_issue_utc": ida_issue.at[day].isoformat() if policy == "lagged_ida_match" and day in ida_issue.index else None}
    return prices, audit


def run(args):
    if args.end > HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep historic development and evaluation separate and end in November")
    selection = None
    warmup_hashes = [fingerprint(path) for path in args.warmup]
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policies") != list(args.policies)
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END or not args.benchmark):
            raise ValueError("Use a frozen development selection and the matched benchmark")
        if (args.start, args.end) == PRIMARY_DATES and selection.get("evaluation_warmup_sha256") != warmup_hashes:
            raise ValueError("Use the warm-up forecast errors frozen for the six-month replay")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    observations = []
    for path in args.warmup:
        observations.extend({**row, "day": pd.Timestamp(row["day"]), "issued": pd.Timestamp(row["issued"])} for row in read_json(path))
    if any(row["day"] >= study.dates[0] for row in observations) or len({row["day"] for row in observations}) != len(observations):
        raise ValueError("Warm-up results must be unique and precede the replay window")
    initial = len(observations)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    shapes = price_analogs(study)
    feature_sets = lag_market_profiles(study.market_inputs[0])
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    fixed_rows = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    records, feedback_audit = [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        timeline = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
        quarters = np.asarray(timeline.hour * 4 + timeline.minute // 15)
        context = forecasts[day][-1][1]
        fixed, _ = analog_timing(day, quarters, context, shapes)
        prices, audit = feedback_paths(day, quarters, context, fixed, observations)
        prices, market_audit = use_market_shape(day, quarters, context, fixed, prices["shape_feedback"],
                                               shapes, feature_sets, args.policies)
        audit["market_match"] = market_audit
        feedback_audit.append(audit)
        stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, battery, study.solver)
        opportunities = market_opportunities(study, day, schedule, battery)
        for policy in args.policies:
            started = perf_counter()
            if prices[policy] is fixed:
                records.append({**fixed_rows.loc[label].to_dict(), "date": label, "policy": policy})
                continue
            plan = day_dispatch(study, schedule, battery, costs, hours, prices[policy], stock)
            proposed = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
            result = study.replay(day, proposed, battery, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, proposed, result, battery, opportunities)
            net = float(result["net_eur"].sum())
            records.append({"date": label, "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                            "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()),
                            **execution, **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum())
                                            for m in AUCTIONS}})
        note = make_observation(day, shapes[1].get(day), quarters, context, fixed, schedule["price_eur_mwh"].to_numpy())
        if note is not None:
            observations.append(note)
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {label}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    targets = {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "published_feedback": feedback_audit})
    write_json(args.output / "published_feedback.json", [{**row, "day": row["day"].isoformat(), "issued": row["issued"].isoformat()}
               for row in observations[initial:]])
    write_json(args.output / "timing_market_lag_comparison.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "code_sha256": code_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
               "warmup_sha256": warmup_hashes, "selection": selection, "solver": study.solver[0],
               "submission_audit": "partial_fill_extrema", "perfect_foresight_eur": bounds, "results": metrics, "targets": targets})
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--warmup", nargs="+", type=Path, default=())
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
