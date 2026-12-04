"""Reproduce the fixed forecasts and form the three prospective DA policies."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_prices, gate_times, published_history
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast, score_auction_forecast
from bess_optimizer.day_ahead_horizon import forward_forecast
from bess_optimizer.forecast import feature_frame, fit_forecast
from bess_optimizer.fundamental_history import FUNDAMENTALS, as_of_fundamentals
from bess_optimizer.market import Market
from experiments.forecast_calibration_one_day import boundary_plan
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, forecast_scores, simulate_da, verify_control
from experiments.forward_cash_screen_prepare import simulate as simulate_screen


DAY = pd.Timedelta(days=1)
POLICIES = ("one_day", "current", "forward_cash_screen")


def receipt_features(rows, archive, gates, market):
    features = as_of_fundamentals(rows, archive, gates)
    if not np.isfinite(features[FUNDAMENTALS]).all().all():
        missing = features.loc[features[FUNDAMENTALS].isna().any(axis=1), "delivery_utc"].iloc[0]
        raise ValueError(f"{market}: missing a pre-gate fundamental receipt for {missing}")
    return features


def day_ahead(inputs, dates, settings, frozen, battery, costs, fee, solver):
    started = perf_counter()
    archives = inputs.auctions, inputs.fit_esios, inputs.gas
    history = feature_frame(*archives, as_of=Market.DAY_AHEAD)
    history["known_at"] = confirmed_prices(history)
    train, calibration, audit = published_history(history, pd.Timestamp(settings["train_end"]) + DAY,
                                                  pd.Timestamp(settings["calibration_end"]) + DAY)
    if audit != frozen["day_ahead_fit"]:
        raise ValueError("The fixed DA training or calibration window differs from the signed preparation")
    model = fit_forecast(train, calibration, use_gas=False, rolling=False)
    planning = history.loc[history.date.between(dates[0], dates[-1] + DAY)].reset_index(drop=True)
    evaluated = planning.loc[planning.date.le(dates[-1])]
    if inputs.receipts is not None:
        evaluated = receipt_features(evaluated, inputs.receipts, gate_times(evaluated.date, Market.DAY_AHEAD), Market.DAY_AHEAD)
    first = np.full((len(planning), len(model.models)), np.nan)
    first[evaluated.index] = model.predict(evaluated, calibration, update_offsets=False)
    forward, _, audit = forward_forecast(archives, settings, pd.DatetimeIndex(planning.delivery_utc))
    if audit != frozen["second_day_fit"] or not np.isfinite(forward).all() or not np.isfinite(first[evaluated.index]).all():
        raise ValueError("The registered forward fit changed or the DA forecasts are incomplete")
    medians = evaluated.assign(first=first[evaluated.index, 4], forward=forward[evaluated.index]).groupby("date")[["first", "forward"]].median()
    shifts = medians["first"] - medians["forward"]
    opening, closing = battery.initial_soc_mwh, battery.target_soc_mwh
    signed = None
    if inputs.receipts is None:
        signed = pd.read_csv(CALIBRATION / "prepared/da_current_summer.csv", parse_dates=["date"])
        signed["delivery_utc"] = pd.to_datetime(signed.delivery_utc, utc=True, format="mixed")
        signed = signed.loc[signed.date.between(dates[0], dates[-1])].reset_index(drop=True)
        opening, closing = float(signed.opening_soc_mwh.iat[0]), float(signed.target_soc_mwh.iat[-1])
        if not np.allclose(first[evaluated.index][:, [2, 4, 6]], signed[["q10", "q50", "q90"]], atol=1e-8, rtol=0):
            raise ValueError("The rehearsal DA quantiles differ from the signed predictions")
    template = evaluated[["date", "delivery_utc", "duration_minutes", "price_eur_mwh"]].copy()
    template[["q10", "q50", "q90"]] = first[evaluated.index][:, [2, 4, 6]]
    template["opening_soc_mwh"], template["target_soc_mwh"] = opening, closing
    template["decision_utc"] = gate_times(template.date, Market.DAY_AHEAD)
    template = template.join(inputs.imbalance, on="delivery_utc", validate="one_to_one")
    runtime = {"shared_da_fit": perf_counter() - started}
    started = perf_counter()
    one_day = []
    for day, rows in template.groupby("date"):
        asset = replace(battery, initial_soc_mwh=opening if day == dates[0] else battery.target_soc_mwh,
                        terminal_soc_mwh=closing if day == dates[-1] else battery.target_soc_mwh)
        one_day.append(boundary_plan(rows, asset, costs, fee, solver))
    runtime["one_day"] = perf_counter() - started
    started = perf_counter()
    current = simulate_da(planning, first, forward, template, battery, costs, fee, solver,
                          dates[0], dates[-1], opening=opening, closing=closing)
    runtime["current"] = perf_counter() - started
    if signed is not None:
        verify_control(current, signed)
    started = perf_counter()
    challenger, decisions = simulate_screen(planning, model, first, forward, shifts, template, battery,
                                            costs, fee, solver, settings["scenarios"])
    runtime["forward_cash_screen"] = perf_counter() - started
    scores = [{"market": "DA", "lead": "first_day", **forecast_scores(evaluated.price_eur_mwh, first[evaluated.index])}]
    following = planning.loc[planning.date.between(dates[0] + DAY, dates[-1])]
    applied_shifts = (following.date - DAY).map(shifts.mask(decisions.set_index("date").used_original_forward, 0.)).to_numpy()
    for policy, predicted in (("current", forward[following.index]), ("forward_cash_screen", forward[following.index] + applied_shifts)):
        if len(following):
            error = following.price_eur_mwh.to_numpy() - predicted
            scores.append({"market": "DA", "lead": "second_day", "policy": policy, "observations": len(error),
                           "median_mae_eur_mwh": float(np.abs(error).mean()), "median_bias_eur_mwh": float(-error.mean())})
    return dict(zip(POLICIES, (pd.concat(one_day, ignore_index=True), current, challenger), strict=True)), decisions, scores, runtime


def intraday(inputs, dates, settings, frozen_stages):
    window = {**settings, "test_start": dates[0].date().isoformat(), "test_end": dates[-1].date().isoformat()}
    stages, scores = {}, []
    for market in (Market.IDA1, Market.IDA2, Market.IDA3):
        frame, test, quantiles, model, _ = prepare_auction_forecast(inputs.auctions, inputs.fit_esios, inputs.gas,
                                                                  market, inputs.imbalance, window)
        if inputs.receipts is not None:
            test = receipt_features(test, inputs.receipts, test.gate, market)
            known = test.da_known.to_numpy()
            quantiles[known] = model.predict(test.loc[known], test, update_offsets=False) + test.loc[known, "da_price"].to_numpy()[:, None]
        stages[market] = make_auction_stages((frame, test, quantiles, model, None), settings["scenarios"])
        scores.append({"market": market.value, "lead": "own_gate", **score_auction_forecast(test, quantiles)})
        if inputs.receipts is None:
            for day, (_, prices, economics) in stages[market].items():
                _, signed_prices, signed_economics = frozen_stages[market][day]
                if not np.allclose(prices, signed_prices, atol=1e-8, rtol=0, equal_nan=True):
                    raise ValueError(f"{day.date()} {market}: rehearsal quantiles differ from the signed predictions")
                if (economics is None) != (signed_economics is None) or (economics is not None and not all(
                        np.allclose(x, y, atol=1e-8, rtol=0, equal_nan=True)
                        for x, y in zip(economics, signed_economics, strict=True))):
                    raise ValueError(f"{day.date()} {market}: rehearsal scenarios differ from the signed preparation")
    return stages, scores
