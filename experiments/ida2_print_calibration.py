"""Learn how recorded pre-gate prices correct IDA2 forecasts on earlier dates."""

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, gate_times
from bess_optimizer.market import MADRID, Market
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.rolling_continuous import STEP
from experiments.ida2_market_prints import WIDE_WINDOW, print_hooks


CALIBRATED_PRINT_RULES = ("print_calibrated", "print_calibrated_risk")


def predictors(quarter, spread, width, delta, depth):
    clock = 2. * np.pi * quarter / 96.
    tilt = np.clip(delta, -35., 35.) / 10.
    uncertainty = np.clip(width, 0., 80.) / 30.
    activity = np.clip(np.log1p(depth), 0., 3.)
    return np.column_stack((tilt, tilt * uncertainty, tilt * activity, tilt * np.sin(clock), tilt * np.cos(clock),
                            tilt * np.clip(spread, -30., 30.) / 20., uncertainty, np.sin(clock), np.cos(clock),
                            np.ones(len(quarter))))


def archived_examples(study, tape_path, forecast_path):
    observed = pd.read_csv(tape_path, parse_dates=["date"])
    observed = observed.loc[observed["hours"].eq(4)].copy()
    observed["delivery_utc"] = pd.to_datetime(observed["delivery_utc"], utc=True, format="mixed")
    forecast = pd.read_csv(forecast_path)
    forecast["delivery_utc"] = pd.to_datetime(forecast["delivery_utc"], utc=True, format="mixed")
    fields = ("delivery_utc", "day_ahead_eur_mwh", "q10_eur_mwh", "q50_eur_mwh", "q90_eur_mwh")
    observed = observed.merge(forecast[list(fields)], on="delivery_utc", validate="one_to_one")
    auctions = study.market_inputs[0]
    outcome = auctions.loc[auctions["market"].eq(Market.IDA2) & auctions["status"].eq("cleared"),
                           ["delivery_utc", "price_eur_mwh", "volume_report_issued_at"]]
    observed = observed.merge(outcome, on="delivery_utc", validate="one_to_one")
    gates = gate_times(observed["date"], Market.IDA2)
    observed["issue"] = confirmed_issues(observed["volume_report_issued_at"], gates)
    cut = pd.to_datetime(observed["cutoff_utc"], utc=True, format="mixed")
    latest = pd.to_datetime(observed["latest_trade_utc"], utc=True, format="mixed")
    if not (latest.lt(cut) & cut.lt(gates)).all():
        raise ValueError("Print calibration requires earlier observations and a separate auction result")
    return observed


def train_calibration(study, tape_path, forecast_path):
    observed = archived_examples(study, tape_path, forecast_path)
    models, audits = {}, []
    for first in study.dates.to_period("M").start_time.unique():
        gate = pd.Timestamp(Market.IDA2.auction_gate(first.date()))
        training = observed.loc[observed["date"].lt(first) & observed["issue"].lt(gate)]
        if training["date"].nunique() < 15:
            continue
        local = training["delivery_utc"].dt.tz_convert(MADRID)
        quarter = (local.dt.hour * 4 + local.dt.minute // 15).to_numpy()
        median = training["q50_eur_mwh"].to_numpy()
        spread = median - training["day_ahead_eur_mwh"].to_numpy()
        width = (training["q90_eur_mwh"] - training["q10_eur_mwh"]).to_numpy()
        delta = training["price_signal"].to_numpy() - median
        depth = training["depth_mw"].to_numpy() * (STEP / WIDE_WINDOW)
        design = predictors(quarter, spread, width, delta, depth)
        payoff = np.clip(training["price_eur_mwh"].to_numpy() - median, -35., 35.)
        age = (first - training["date"]).dt.days.to_numpy()
        weights = np.exp(-age / 38.) * (1. + .5 * training["had_bid"].to_numpy())
        matrix = design * weights[:, None] ** .5
        coefficients = np.linalg.solve(matrix.T @ matrix + 100. * np.eye(matrix.shape[1]),
                                       matrix.T @ (payoff * weights ** .5))
        models[first.to_period("M")] = coefficients
        audits.append({"month": first.strftime("%Y-%m"), "training_days": int(training["date"].nunique()),
                       "gate_utc": gate.isoformat(), "latest_target_issue_utc": training["issue"].max().isoformat()})
    return models, audits


def calibrated_hooks(policy, study, day, tape, models):
    pair = tape.get(day, {}).get("wide")
    coefficients = models.get(day.to_period("M"))
    if pair is None or coefficients is None:
        return print_hooks("print_four_hour", study, day, tape)
    signals, observed, depth, known = pair
    stage = study.stages[Market.IDA2][day][0]
    order = signals.get_indexer(stage.index)
    if (order < 0).any():
        raise ValueError(f"{day:%Y-%m-%d}: calibrated price signals must match the IDA2 delivery periods")
    has_print = np.isin(order, known)

    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        baseline = auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)
        if market != Market.IDA2:
            return baseline
        median = estimates[:, 4]
        width = estimates[:, 6] - estimates[:, 2]
        current = predictors(stage["quarter"].to_numpy(), median - anchor, width, observed[order] - median, depth[order])
        correction = np.where(has_print, np.clip(current @ coefficients, -25., 25.), 0.)
        if policy == "print_calibrated_risk":
            return median + .8 * correction + .30 * (scenarios - median) * has_print
        return (median + correction)[None, :]

    return {"auction_scenario_policy": paths}
