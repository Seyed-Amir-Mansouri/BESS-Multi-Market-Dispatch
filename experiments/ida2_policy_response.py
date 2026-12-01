"""Score alternative IDA2 orders using simulated responses from the usual IDA3 policy."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import draw_paths, recovery_index, settled_position_value
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_stack import auction_order, prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.ida1 import AuctionScenarios
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_later_headroom import RESERVE_FRACTION, code_fingerprint as headroom_fingerprint, preserve_headroom
from experiments.ida2_recourse import candidate_orders, recourse_inputs


ROOT, LATER = Market.IDA2, Market.IDA3
RULE = "simulate_ida3_response"
PATHS = 6
MIN_GAIN_EUR = 1.50


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + headroom_fingerprint().encode()).hexdigest()


def ordinary_forecast(study):
    if study.settings.get("auction_calibration", "fixed") != "fixed":
        raise ValueError("The projected IDA3 policy uses the fixed ordinary forecast")
    first, last = study.dates[[0, -1]].strftime("%Y-%m-%d")
    settings = {**study.settings, "test_start": first, "test_end": last}
    _, _, _, model, metadata = prepare_auction_forecast(*study.market_inputs, LATER, study.imbalance, settings)
    return model, metadata["published_history"]


def conditioned_stage(model, root, future, root_prices, path_count, seed):
    """Use the original IDA3 model with earlier features and a hypothetical IDA2 report."""
    rows = future[0]
    if "ida2_known_spread" in rows or not rows["gate"].eq(root[0]["gate"].iat[0]).all():
        raise ValueError("All base forecast inputs must come from the IDA2 gate")
    index = root[0].index.get_indexer(rows.index)
    report = np.asarray(root_prices)
    if report.shape != (len(root[0]),) or (index < 0).any() or not np.isfinite(report).all():
        raise ValueError("The simulated IDA2 result must cover every IDA3 delivery interval")
    # Construct only the model's features. The held IDA3 clearing outcome never enters this frame.
    names = [name for name in model.features if name != "ida2_known_spread"]
    inputs = rows[names].assign(ida2_known_spread=report[index] - rows["da_price"].to_numpy())
    quantiles = model.predict(inputs, None, update_offsets=False) + rows["da_price"].to_numpy()[:, None]
    volume, premiums, _ = future[2]
    paths = model.scenarios(quantiles, rows["quarter"].to_numpy(), path_count, seed)
    return rows, quantiles, (volume, premiums, paths)


def simulated_values(study, day, timeline, position, battery, original, root, future, model, history):
    stages = {ROOT: root, LATER: future}
    paths = draw_paths(history, stages, ROOT, PATHS, seed_offset=821)
    if paths is None:
        return original, {}
    recovery = recovery_index(timeline)
    settings = (battery, study.costs, study.auction, study.solver, study.settings["risk_weight"], TOLERANCE_MWH)
    root_idx = timeline.get_indexer(root[0].index)
    future_idx = timeline.get_indexer(future[0].index)
    day_seed = int(day.strftime("%Y%m%d"))
    n = study.settings["scenarios"]
    anchor = root[0]["da_price"].reindex(timeline).to_numpy()
    premiums = future[2][1]
    menu = candidate_orders(study, timeline, position, battery, original, root)
    median_stage = conditioned_stage(model, root, future, root[1][:, 4], n, day_seed)
    predicted_later, _ = auction_order(median_stage, timeline, position, *settings, market=LATER, recovery_start=recovery)
    if np.any(predicted_later):
        reserved = np.sign(predicted_later) * np.floor(RESERVE_FRACTION * np.abs(predicted_later) * 10. + 1e-7) / 10.
        rows, estimates, (depth, premium, _) = root
        median_root = rows, estimates, (depth, premium, estimates[:, 4][None, :])
        alternate, bounds = auction_order(median_root, timeline, position + reserved / 4., *settings,
                                          market=ROOT, recovery_start=recovery)
        alternate = preserve_headroom(position, alternate, reserved, battery, recovery)
        menu["future_first"] = alternate, np.where(alternate != 0., bounds, np.nan)
    fills = {name: project_joint_fills(ROOT, root_idx, *offer, paths[ROOT], study.costs, study.auction)
             for name, offer in menu.items()}
    gains = {name: [] for name in menu}
    for i, drawn_price in enumerate(paths[ROOT].prices):
        if all(np.array_equal(result[0][i], fills["current"][0][i]) for result in fills.values()):
            for name in menu:
                gains[name].append(0.)
            continue
        projected = conditioned_stage(model, root, future, drawn_price, n, day_seed)
        actual = AuctionScenarios(paths[LATER].prices[i:i + 1], paths[LATER].opposing_volume_mw[i:i + 1])
        responses = {}
        for name, (mwh, cash) in fills.items():
            key = mwh[i].tobytes()
            if key not in responses:
                current = position + mwh[i]
                offered, limits = auction_order(projected, timeline, current, *settings, market=LATER, recovery_start=recovery)
                later_mwh, later_cash = project_joint_fills(LATER, future_idx, offered, limits, actual, study.costs, study.auction)
                delivery = settled_position_value(current + later_mwh[0], study, battery, recovery, anchor, premiums)
                responses[key] = float(later_cash[0]) + delivery
            gains[name].append(float(cash[i]) + responses[key])
    baseline = np.asarray(gains["current"])
    differences = {name: np.asarray(cash) - baseline for name, cash in gains.items()}
    utility = {name: float(.8 * value.mean() + .2 * np.sort(value)[:2].mean()) for name, value in differences.items()}
    action = max(utility, key=utility.get)
    chosen = action if utility[action] >= MIN_GAIN_EUR else "current"
    return menu[chosen], {"selected": chosen, "predicted_gain_eur": utility[chosen]}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policy": RULE, "code_sha256": code_fingerprint(),
                "forecast_paths": PATHS, "minimum_gain_eur": MIN_GAIN_EUR}
    if not development:
        if not DESIGN_END < args.start <= args.end <= HISTORICAL_END or args.selection is None or args.benchmark is None:
            raise ValueError("Historical evaluation requires a frozen development selection and linked benchmark")
        if read_json(args.selection) != settings:
            raise ValueError("The rule and settings must match the development version")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    history, forwards, history_audit = recourse_inputs(replace(study, dates=pd.date_range(START, study.dates[-1])))
    model, fit_audit = ordinary_forecast(study)
    # Freeze the historical scenario library for post-development evaluation.
    freeze_at = pd.Timestamp(ROOT.auction_gate((pd.Timestamp(DESIGN_END) + pd.Timedelta(days=1)).date()))
    use = history.available_at < freeze_at
    if use.sum() < 10:
        raise ValueError("The published development history cannot supply the frozen price scenarios")
    history = replace(history, available_at=history.available_at[use], signals=history.signals[use],
                      ranks={key: ranks[use] for key, ranks in history.ranks.items()},
                      opposing_volume_ratios={key: ratios[use] for key, ratios in history.opposing_volume_ratios.items()})
    decisions = []

    def options_for_day(policy, day, index, root):
        future = forwards[day]
        if root[2] is None or future[2] is None:
            return {"auction_scenario_policy": auction_paths}
        stored = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=stored["opening_soc_mwh"], terminal_soc_mwh=stored["closing_soc_mwh"])

        def choose(market, timeline, position, offered, limits):
            order, audit = simulated_values(study, day, timeline, position, battery, (offered, limits), root, future, model, history)
            decisions.append({"date": day.strftime("%Y-%m-%d"), **audit})
            return order

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: choose}}

    daily, audit = replay_cases(study, known, (RULE,), options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    report = {**study.contract, "dates": [args.start, args.end], "days": len(study.dates), "settings": settings,
              "perfect_foresight_eur": bounds, "results": metrics,
              "targets": target_checks(metrics[RULE]) if (args.start, args.end) == PRIMARY_DATES else {}}
    write_json(args.output / "summary.json", report)
    write_json(args.output / "forecast_audit.json", {"day_ahead": audit, "ida3_fixed_fit": fit_audit,
               "joint_history": history_audit, "latest_joint_scenario_issue_utc": history.available_at.max().isoformat()})
    if development:
        write_json(args.output / "development_settings.json", settings)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    result = metrics[RULE]
    print(f"{RULE}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
