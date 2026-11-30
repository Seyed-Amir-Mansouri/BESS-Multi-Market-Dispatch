"""Review day-ahead schedules using forecast-priced, feasible alternatives."""

from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_bid_review import KEEP, estimate
from .auction_lsmc import windows
from .dispatch import solve_dispatch
from .ida1 import scheduled_dispatch

DA_ACTIONS = (KEEP, "da_tail", "da_high_wear", "da_lower_turnover", "da_late_flexibility")


def forecast_shapes(schedule):
    low, mid, high = schedule[["q10", "q50", "q90"]].to_numpy().T
    cheap = mid <= np.median(mid)
    return np.stack((mid, low, high, np.where(cheap, high, low), np.where(cheap, low, high)))


def day_ahead_candidates(study, schedule, battery):
    """Reoptimize complete portfolios around the original fixed overnight target."""
    hours = np.full(len(schedule), .25)
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    bucket = windows(timeline)
    price = forecast_shapes(schedule)
    low, mid, high = (price[i] for i in (1, 0, 2))
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    start = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
    original = scheduled_dispatch(start, hours, battery, study.solver)
    gross_minimum = max(0., battery.initial_soc_mwh - battery.target_soc_mwh) * battery.discharge_efficiency
    turnover_cap = max(gross_minimum + 1e-6, .85 * original.exported_mwh.sum())
    late_flex = bucket[:, -2] * -1.5 + bucket[:, -1] * 1.5
    plans = {
        KEEP: original,
        "da_tail": solve_dispatch(price, hours, battery, costs, study.solver, risk_weight=.15, tail_probability=.2,
                                  risk_reference=original),
        "da_high_wear": solve_dispatch(mid, hours, battery, replace(costs, wear_eur_mwh_discharged=costs.wear_eur_mwh_discharged + 3.),
                                       study.solver),
        "da_lower_turnover": solve_dispatch(mid, hours, battery, costs, study.solver, max_discharge_mwh=turnover_cap),
        "da_late_flexibility": solve_dispatch(mid, hours, battery, costs, study.solver, continuation_eur_per_mwh=late_flex),
    }
    reference_cash = original.settle(price, costs, hours=hours).sum(axis=1)
    common = {"opening_soc": battery.initial_soc_mwh / battery.usable_mwh,
              "closing_target": battery.target_soc_mwh / battery.usable_mwh,
              "da_price_level": float(np.median(mid)), "da_price_spread": float(np.quantile(mid, .9) - np.quantile(mid, .1)),
              "forecast_width": float(np.mean(high - low)), "da_weekday": timeline[0].tz_convert("Europe/Madrid").day_of_week,
              "original_discharge": float(original.exported_mwh.sum()),
              "early_profit_eur": float(original.settle(mid, costs, hours=hours)[bucket[:, 0]].sum())}
    portfolios, features = {}, []
    for action, dispatch in plans.items():
        delta_cash = dispatch.settle(price, costs, hours=hours).sum(axis=1) - reference_cash
        if delta_cash[0] < -30. or delta_cash.min() < -120.:
            dispatch = original
            delta_cash = np.zeros(len(price))
        net = dispatch.exported_mwh - dispatch.imported_mwh
        change = net - start
        portfolios[action] = schedule.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)
        features.append({"action": action, **common, "removed_mwh": float(np.abs(change).sum()),
                         "profit_median_delta_eur": float(delta_cash[0]), "worst_forecast_delta_eur": float(delta_cash.min()),
                         "charge_change_mwh": float(dispatch.imported_mwh.sum() - original.imported_mwh.sum()),
                         "discharge_change_mwh": float(dispatch.exported_mwh.sum() - original.exported_mwh.sum()),
                         "late_delivery_change_mwh": float(change[bucket[:, -2] | bucket[:, -1]].sum()),
                         "midday_delivery_change_mwh": float(change[bucket[:, 2]].sum()),
                         "forecast_exposure_change_eur": float(np.abs(change) @ (high - low))})
    return portfolios, pd.DataFrame(features)


def day_ahead_reviewer(model):
    estimators = tuple(lgb.Booster(model_str=value) for value in model["boosters"])

    def review(study, schedule, battery):
        portfolios, features = day_ahead_candidates(study, schedule, battery)
        values = estimate(features, estimators, model["downside_weight"], DA_ACTIONS)
        index = int(np.argmax(values))
        action = features["action"].iat[index] if values[index] > model["hurdle_eur"] else KEEP
        return portfolios[action], action

    return review
