"""Historical continuous trading and aFRR inputs for a custom-asset replay."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, offer_updates, rolling_offer_profile
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_history import confirmed_issues, report_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.balancing import CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS, capacity_features, expected_capacity_payment, reserve_price_lags
from bess_optimizer.five_market_benchmark import available_batches
from bess_optimizer.market import Market, afrr_backup_deadline, afrr_capacity_times
from bess_optimizer.market_inputs import read_source
from bess_optimizer.reserve import PRICE_FIELDS, reserve_plan
from bess_optimizer.reserve_activation import system_profiles, activation_ledger
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_replay import replayed_awards
from bess_optimizer.rolling_continuous import RECENT, archive_days, forecast_recovery_prices, read_tape, replay_day, reserve_award_time

from .backtest_errors import BacktestError
from .backtest_inputs import CONTINUOUS_SCOPES, ONE_DAY, RESERVE_SCOPES
from .forecast_models import quantile_fit

SLIPPAGE_EUR_MWH = 2.
RESERVE_PRICE_DELAY_DAYS = 3
RESERVE_LIMITS = EnergyPriceLimits(-1000., 1000.)
RESERVE_FILE_HELP = "Use matching ESIOS capacity prices, assigned MW, activation volumes and energy prices, with the original dated offer curves. See Data access for the file formats."


class TradeSessions:
    def __init__(self, base):
        paths = sorted(base.glob("trades*.zip")) if base.is_dir() else [base]
        self.sessions = {}
        for path in paths:
            with ZipFile(path) as book:
                for day, name in archive_days(book).items():
                    version = int(name.rsplit(".", 1)[1])
                    info = book.getinfo(name)
                    candidate = (version, path, name, info.CRC, info.file_size)
                    previous = self.sessions.get(day)
                    if previous is not None and version == previous[0] and candidate[3:] != previous[3:]:
                        raise BacktestError(f"Two continuous files disagree for {day:%Y-%m-%d}.",
                                            "Use a ZIP or folder containing one official copy of each session version.")
                    if previous is None or version > previous[0]:
                        self.sessions[day] = candidate
        if not self.sessions:
            raise BacktestError("No OMIE trade sessions were found.",
                                "Select the original OMIE trades ZIP, or a folder of monthly files named trades_YYYYMM.zip.")

    def available(self, day):
        return day in self.sessions and day - ONE_DAY in self.sessions

    @contextmanager
    def open(self, day):
        _, path, name, _, _ = self.sessions[day]
        with ZipFile(path) as book, book.open(name) as source:
            yield source

    def read(self, day, timeline):
        try:
            tape, untimed = read_tape(self, day, timeline, prior_session=day - ONE_DAY)
        except ValueError as error:
            raise BacktestError(f"Continuous trade tape for {day:%Y-%m-%d} is invalid ({error}).",
                                "Replace the damaged or edited ZIP with the original OMIE transaction archive.") from error
        if not tape:
            raise BacktestError(f"No usable Spanish mainland trade prints on {day:%Y-%m-%d}.",
                                "Supply an archive with timestamped mainland trade prints for that date or choose another delivery period.")
        return tape, untimed

    def fingerprints(self, dates):
        sessions = {session for day in dates if self.available(day) for session in (day, day - ONE_DAY)}
        paths = sorted({self.sessions[session][1] for session in sessions})
        return {str(path): fingerprint(path) for path in paths}


@dataclass
class ReserveInputs:
    market: pd.DataFrame
    curves: dict
    profiles: dict
    duty: dict
    available: pd.Series
    fingerprints: dict


def load_reserve(prices_path, curves_path, activation_path, dates):
    market_bytes, digest = read_source(prices_path)
    market = pd.read_csv(BytesIO(market_bytes))
    required = {"delivery_utc", *CAPACITY_PRICES, "afrr_reserve_up_mw", "afrr_reserve_down_mw"}
    if missing := sorted(required.difference(market.columns)):
        raise BacktestError(f"The ESIOS balancing CSV is missing {', '.join(missing)}.", RESERVE_FILE_HELP)
    market["delivery_utc"] = report_times(market.delivery_utc)
    market = market.set_index("delivery_utc", verify_integrity=True).sort_index()
    if market.index.hasnans:
        raise BacktestError("aFRR market observations need offset-aware timestamps.", RESERVE_FILE_HELP)
    activation, activation_hash = (read_source(activation_path) if activation_path else (market_bytes, digest))
    fingerprints = {str(prices_path): digest, str(activation_path or prices_path): activation_hash}
    try:
        profiles, _, _ = system_profiles(BytesIO(activation), dates[0].date(), dates[-1].date())
    except ValueError as error:
        if "Usecols do not match" in str(error):
            raise BacktestError("The activation CSV is missing system activation, assigned reserve or energy price columns.",
                                RESERVE_FILE_HELP) from error
        if "No complete activation days" not in str(error):
            raise
        profiles = {}
    history = read_activation_history(BytesIO(activation))
    if not curves_path.is_dir():
        raise BacktestError(f"The aFRR curve folder is unavailable ({curves_path}).", RESERVE_FILE_HELP)
    curve_files = {}
    for path in sorted(curves_path.rglob("afrr_curves_*.xls")):
        try:
            day = pd.Timestamp(date.fromisoformat(path.stem[-10:]))
        except ValueError:
            continue
        if day in dates:
            curve_files.setdefault(day, []).append(path)
    curves, duty, result = {}, {}, {}
    for day in dates:
        paths = curve_files.get(day)
        if not paths:
            result[day] = "Offer curve missing"
            continue
        if day.date().isoformat() not in profiles:
            result[day] = "Complete activation profile missing"
            continue
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        repeats = repeat_call_fractions(history, timeline)
        if repeats is None:
            result[day] = "Earlier activation history incomplete"
            continue
        checksums = {path: fingerprint(path) for path in paths}
        if len(set(checksums.values())) > 1:
            result[day] = "Conflicting offer curves"
            continue
        path = paths[0]
        try:
            curve = read_curves(path)
        except ModuleNotFoundError as error:
            raise BacktestError("The Excel reader for ESIOS offer curves is missing.",
                                "Install the project’s afrr extra in the dashboard environment (python -m pip install -e .[analysis,afrr]).") from error
        except ValueError:
            result[day] = "Offer curve format invalid"
            continue
        if set(curve.delivery_utc) != set(timeline):
            result[day] = "Offer curve delivery intervals incomplete"
            continue
        verified = verify_curves(curve, market)
        if len(verified) != 2 * len(timeline) or not verified.matched.all():
            result[day] = "Published capacity clearing did not match"
            continue
        curves[day], duty[day] = curve, repeats
        result[day] = "Verified"
        fingerprints[str(path)] = checksums[path]
    return ReserveInputs(market, curves, profiles, duty, pd.Series(result, name="aFRR evidence"), fingerprints)


def market_coverage(calendar, scope, dates, *, trades_path=None, reserve_prices=None, reserve_curves=None, reserve_activation=None):
    trades = TradeSessions(trades_path) if scope in CONTINUOUS_SCOPES else None
    reserve = load_reserve(reserve_prices, reserve_curves, reserve_activation, dates) if scope in RESERVE_SCOPES else None
    evidence = pd.DataFrame(index=calendar.index)
    evidence.index.name = "date"
    if trades is not None:
        calendar = calendar.assign(**{"Continuous intraday": [trades.available(day) for day in calendar.index]})
        evidence["Continuous trade sessions"] = np.where(calendar["Continuous intraday"], "Present", "Delivery or prior session missing")
    if reserve is not None:
        evidence["aFRR evidence"] = reserve.available.reindex(calendar.index)
    return calendar, evidence, trades, reserve


def capacity_history(frame, request, market):
    history = frame.join(market[list(CAPACITY_PRICES)], on="delivery_utc", validate="many_to_one")
    train_end = pd.Timestamp(request.train_end)
    calibration_end = pd.Timestamp(request.calibration_end + ONE_DAY) - pd.Timedelta(days=RESERVE_PRICE_DELAY_DAYS)
    train_dates = history.date.le(train_end)
    calibration_dates = history.date.gt(train_end) & history.date.le(calibration_end)
    for name in CAPACITY_PRICES:
        observed = np.isfinite(history[name])
        counts = [history.loc[observed & period, "date"].nunique() for period in (train_dates, calibration_dates)]
        if min(counts) < 7:
            raise BacktestError("The aFRR capacity forecast needs more earlier price history.",
                                "Add at least seven reserve price days to training and seven to calibration. Leave three days before the first replay date for publication delays.")
    return history, train_dates, calibration_dates


def capacity_forecasts(inputs, frame, request, market, *, bundle=None, delivery_days=None):
    history, training_days, calibration_days = capacity_history(frame, request, market)
    history = capacity_features(history, inputs[0])
    target = history.loc[history.date.isin(delivery_days)] if delivery_days is not None else None
    result = target[["delivery_utc"]].set_index("delivery_utc") if target is not None else None
    for name, fields in zip(CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS, strict=True):
        lag = reserve_price_lags(history, name)
        observed = np.isfinite(history[name])
        measures = history.assign(**lag, price_eur_mwh=history[name])
        train = measures.loc[observed & training_days]
        calibration = measures.loc[observed & calibration_days]
        model = quantile_fit(name, train, calibration, bundle=bundle, min_complete_days=0,
                             extra=("da_known_price", "ida1_known_spread", *lag))
        if target is not None:
            forecast = model.predict(measures.loc[target.index], calibration)
            result[list(fields)] = forecast
            result[name] = forecast[:, 4]
    return result


def energy_replay(rows, day, stages, tape, premiums, asset, request, solver, recovery, tolerance, continuous,
                  *, commitment=None, snapshot=None):
    return replay_day(
        rows, day, stages, tape, premiums, asset, request.costs, request.auction, continuous, solver, .10, tolerance,
        RECENT if tape else None, SLIPPAGE_EUR_MWH if tape else 0., recovery_start=recovery,
        reserve=commitment, ida1_snapshot=snapshot,
    )


def reserve_replay(day, rows, stages, tape, premiums, asset, request, solver, recovery, tolerance, continuous,
                   original, orders, history, reserve, forecast):
    timeline = pd.DatetimeIndex(rows.delivery_utc)
    day_ahead = (rows.exported_mwh - rows.imported_mwh).to_numpy()
    cutoff, _ = afrr_capacity_times(day.date())
    earlier = stages[Market.IDA1][day][0].reindex(timeline)
    da_issue = confirmed_issues(earlier.volume_report_issued_at, Market.DAY_AHEAD.auction_gate(day.date()))
    ida1_issue = original.loc[original.ida1_bid_mw.ne(0), "ida1_position_known_at"]
    issues = pd.concat([da_issue, confirmed_issues(ida1_issue, Market.IDA1.auction_gate(day.date()))])
    position_known = issues.max() if issues.notna().all() else pd.NaT
    da_confirmed = da_issue.notna().all() and da_issue.max() < cutoff
    quantiles = np.stack([forecast.reindex(timeline)[list(side)].to_numpy() for side in CAPACITY_QUANTILE_FIELDS], axis=1)
    if not np.isfinite(quantiles).all():
        raise BacktestError(f"Missing aFRR forecast on {day:%Y-%m-%d}.", RESERVE_FILE_HELP)
    duty = reserve.duty[day]
    bids = forecast.reindex(timeline)[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
    curve = reserve.curves[day]
    joint = None
    if da_confirmed:
        zero = verify_curves(curve, reserve.market, bids, round_awards=True)
        menus = capacity_menus(timeline, dict(tuple(curve.groupby(["delivery_utc", "direction"]))),
                               zero.set_index(["delivery_utc", "direction"]), np.zeros((len(rows), 2)),
                               (asset.export_mw, asset.import_mw), recovery)
        joint = JointReserve(pd.Timestamp(cutoff), menus, *reserve.profiles[day.date().isoformat()], RESERVE_LIMITS,
                             False, False, tolerance, repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True)
    if pd.isna(position_known) or position_known >= cutoff:
        return original, orders, joint, "Position reports unavailable at reserve gate", None
    schedule = day_ahead + original.ida1_filled_mwh.to_numpy()
    options = dict(recovery_periods=len(rows) - recovery, repeat_fractions=duty,
                   combine_full_call=True, mode_specific_efficiency=True)
    up, down, _ = reserve_plan(schedule, expected_capacity_payment(quantiles), asset, 1, tolerance, solver, **options)
    bids = bids.assign(reserve_up_mw=up, reserve_down_mw=down)
    cleared = verify_curves(curve, reserve.market, bids, round_awards=True)
    priced = replayed_awards(cleared, bids.rename_axis("delivery_utc").reset_index())
    if priced is None:
        raise BacktestError(f"Could not verify aFRR clearing on {day:%Y-%m-%d}.", RESERVE_FILE_HELP)
    awards, _ = priced
    if not awards.any():
        return original, orders, joint, "No capacity awarded", None
    commitment = ReserveCommitment(*awards.T, 1, tolerance, repeat_fractions=duty,
                                   combine_full_call=True, mode_specific_efficiency=True)
    snapshot = original.assign(scheduled_mwh=schedule)
    protected, protected_orders = energy_replay(rows, day, stages, tape, premiums, asset, request, solver, recovery, tolerance,
                                               continuous, commitment=commitment, snapshot=snapshot)
    early = ["da_trade_eur", "ida1_bid_mw", "ida1_limit_eur_mwh", "ida1_filled_mwh", "ida1_trade_eur", "ida1_fee_eur"]
    if (not np.allclose(original[early], protected[early], atol=1e-8, rtol=0., equal_nan=True)
            or not commitment.baseline_is_feasible(protected.scheduled_mwh, np.full(len(rows), .25), asset, recovery, tolerance)):
        raise RuntimeError(f"Reserve verification failed for the protected auction schedule on {day:%Y-%m-%d}")
    recovery_prices = forecast_recovery_prices(history, day, timeline, rows.price_eur_mwh.to_numpy(), recovery)[recovery:]
    quotes, _ = backup_offers(
        day.date(), timeline, schedule, awards, asset, request.costs, recovery_prices, RESERVE_LIMITS,
        position_known_at=position_known, award_received_at=reserve_award_time(day),
        decision_at=afrr_backup_deadline(day.date()) - pd.Timedelta(minutes=5),
    )
    updates = offer_updates(day.date(), timeline, schedule, protected, protected_orders, awards, position_known)
    capacity = cleared.groupby("delivery_utc").simulated_capacity_eur.sum().reindex(timeline).to_numpy()
    cash_before_activation = (protected.net_eur - protected.imbalance_eur
                              + protected[["grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum(axis=1)).to_numpy()
    schedules = []
    for export_first in (False, True):
        profile, _ = rolling_offer_profile(updates, timeline, reserve.profiles[day.date().isoformat()], quotes, awards,
                                           asset, request.costs, recovery_prices, RESERVE_LIMITS, export_first=export_first)
        delivery, meters = activation_ledger(protected, awards, profile, asset, request.costs, recovery, export_first=export_first)
        if not delivery["fully_delivered"]:
            raise BacktestError(f"aFRR activation failed the battery delivery checks on {day:%Y-%m-%d}.",
                                "Review the battery power, usable energy, efficiencies and charge targets. This run cannot be used as evidence of successful reserve delivery.")
        net = (cash_before_activation + capacity + meters.activation_eur.to_numpy() + meters.imbalance_eur.to_numpy()
               - meters[["grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum(axis=1).to_numpy())
        fields = meters.drop(columns=["delivery_utc", "scheduled_mwh"])
        schedules.append(protected.assign(**fields, capacity_eur=capacity, net_eur=net,
                                          reserve_up_mw=awards[:, 0], reserve_down_mw=awards[:, 1]))
    return schedules[0], protected_orders, joint, "Capacity awarded", float(schedules[1].net_eur.sum())


def trade_reference(day, timeline, rows, stages, tape, asset, request, continuous, orders):
    anchor = rows.price_eur_mwh.to_numpy()
    batches = tuple(available_batches(day, timeline, stages, tape, anchor, asset, request.auction, continuous,
                                      SLIPPAGE_EUR_MWH if tape else 0.))
    if tape:
        trades = pd.DataFrame(orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
        return batches, trades
    return batches, None
