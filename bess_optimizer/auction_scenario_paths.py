"""Sample aligned price and opposing-volume shocks for a sequence of auctions."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, make_auction_stages, prepare_auction_forecast
from .auction_history import confirmed_issues, gate_times, intraday_fit_history
from .forecast import QUANTILES, feature_frame, fit_forecast
from .fundamental_history import saved_archive
from .ida1 import AuctionScenarios, clear_bids, recovery_inputs
from .market import MADRID, Market
from .omie import atomic_write

GATES = (Market.DAY_AHEAD, *AUCTIONS)


@dataclass(frozen=True)
class GateMarketForecast:
    quarter: np.ndarray
    prices: np.ndarray
    probabilities: np.ndarray
    opposing_volume_mw: np.ndarray


def observed_block(forecast, price, volume):
    """Encode realized price ranks and liquidity shocks by Madrid quarter."""
    quarter = forecast.quarter
    if (len(np.unique(quarter)) != len(quarter) or not np.isfinite(price).all() or not np.isfinite(volume).all()
            or (volume < 0).any() or (forecast.opposing_volume_mw < 0).any()):
        raise ValueError("Training paths require complete, unambiguous auction outcomes")
    rank = np.full(96, np.nan)
    rank[quarter] = [np.interp(actual, quantiles, forecast.probabilities)
                     for actual, quantiles in zip(price, forecast.prices, strict=True)]
    volume_ratio = np.full((96, 2), np.nan)
    volume_ratio[quarter] = np.clip(volume / np.maximum(forecast.opposing_volume_mw, 1.), 0., 4.)
    return rank, volume_ratio


@dataclass(frozen=True)
class JointAuctionHistory:
    """One row per historical delivery day shared by prices and volume in every market."""

    available_at: pd.DatetimeIndex
    signals: np.ndarray
    ranks: dict
    opposing_volume_ratios: dict

    def draw(self, gate, signals, markets, count, *, seed, unconditional_weight=.15):
        if pd.Timestamp(gate).tzinfo is None or count < 1 or not 0. <= unconditional_weight <= 1.:
            raise ValueError("Use an offset-aware gate, a positive path count and a valid mixture weight")
        available = np.flatnonzero(self.available_at < gate)
        if len(available) < 10:
            raise ValueError("Joint paths need ten published historical days before the gate")
        candidates = self.signals[available]
        known = (np.isfinite(signals) & np.isfinite(candidates).all(axis=0))
        if known.any():
            low, high = np.quantile(candidates[:, known], [.25, .75], axis=0)
            scale = np.maximum(high - low, .05)
            distance = np.square((candidates[:, known] - signals[known]) / scale).mean(axis=1)
            affinity = np.exp(-.5 * (distance - distance.min()))
            weights = (1. - unconditional_weight) * affinity / affinity.sum() + unconditional_weight / len(available)
        else:
            weights = None
        indices = np.random.default_rng(seed).choice(available, count, replace=True, p=weights)
        result = {}
        for market, forecast in markets.items():
            q = forecast.quarter
            ranks = self.ranks[market][indices][:, q]
            ratios = self.opposing_volume_ratios[market][indices][:, q]
            if not np.isfinite(ranks).all() or not np.isfinite(ratios).all():
                raise ValueError("Sampled paths must cover the forecast's eligible contracts")
            prices = np.column_stack([np.interp(ranks[:, i], forecast.probabilities, forecast.prices[i])
                                      for i in range(len(q))])
            volumes = ratios * forecast.opposing_volume_mw[None, :, :]
            result[market] = AuctionScenarios(prices, volumes)
        return result


def gate_market_forecast(stage):
    rows, estimates, (volume, _, _) = stage
    times = rows.index.tz_convert(MADRID)
    levels = QUANTILES if estimates.shape[1] == len(QUANTILES) else np.array([.1, .5, .9])
    return GateMarketForecast(np.asarray(times.hour * 4 + times.minute // 15), estimates, levels, volume)


def project_joint_fills(market, eligible, offered_mw, limits, scenarios, costs, assumptions):
    """Settle a single proposed portfolio against every sampled market outcome."""
    prices, depth = scenarios.prices, scenarios.opposing_volume_mw
    fills = np.zeros((len(prices), len(offered_mw)))
    product_fills = clear_bids(offered_mw[eligible], limits[eligible], prices, depth[..., 1], depth[..., 0], .25, assumptions)
    fills[:, eligible] = product_fills
    tax = np.maximum(product_fills, 0.) * costs.sale_tax(prices, market)
    net = product_fills * prices - np.abs(product_fills) * assumptions.fee_eur_mwh - tax
    return fills, net.sum(axis=1)


def gate_signals(stage):
    rows, estimates, (volume, _, _) = stage
    anchor = rows["da_price"].to_numpy()
    mid = estimates.shape[1] // 2
    low, high = (2, 6) if mid == 4 else (0, 2)
    result = [np.median(anchor), np.quantile(anchor, .9) - np.quantile(anchor, .1),
              np.quantile(estimates[:, mid] - anchor, .75), np.mean(estimates[:, high] - estimates[:, low]),
              np.log1p(np.median(volume))]
    for market in AUCTIONS[:-1]:
        column = f"{market.lower()}_known_spread"
        observed = rows[column].dropna() if column in rows else pd.Series(dtype=float)
        result.append(float(observed.median()) if not observed.empty else np.nan)
    return np.array(result)


def intraday_horizons(inputs, imbalance, settings, current):
    horizons = {}
    for i, gate in enumerate(AUCTIONS):
        stages = {gate: current[gate]}
        for later in AUCTIONS[i + 1:]:
            forecast = prepare_auction_forecast(*inputs, later, imbalance, settings, as_of=gate)
            stages[later] = make_auction_stages(forecast, 1)
        horizons[gate] = stages
    return horizons


def day_ahead_horizon(inputs, imbalance, settings, sessions, days):
    """Forecast each later auction using only the features available before day-ahead."""
    auctions, esios, gas = inputs
    gate = Market.DAY_AHEAD
    frame = feature_frame(auctions, esios, gas, as_of=gate, fundamental_archive=saved_archive(settings))
    frame = frame.rename(columns={"price_eur_mwh": "da_price"}).join(imbalance, on="delivery_utc", validate="many_to_one")
    frame["gate"] = gate_times(frame["date"], gate)
    snapshots = frame.set_index("delivery_utc")
    stages = {gate: {}}
    for day in days:
        schedule = sessions[day].set_index("delivery_utc")
        rows = snapshots.reindex(schedule.index)[["da_price", "gate", "status", "volume_report_issued_at"]].copy()
        rows = rows.rename(columns={"status": "ida_status", "volume_report_issued_at": "ida_issued_at"})
        rows["ida_price"] = rows["da_price"]
        rows["ida_published_at"] = confirmed_issues(rows["ida_issued_at"], rows["gate"])
        rows["ida_sell_volume"], rows["ida_buy_volume"] = 0., 0.
        rows["da_price"] = schedule["q50"]
        estimates = schedule[["q10", "q50", "q90"]].to_numpy()
        stages[gate][day] = rows, estimates, (np.zeros((len(rows), 2)), np.zeros(2), None)
    for market in AUCTIONS:
        offers = auctions.loc[auctions["market"].eq(market), ["delivery_utc", "status", "price_eur_mwh", "cleared_sell_mw",
                                                             "cleared_buy_mw", "volume_report_issued_at"]].rename(columns={
            "status": "ida_status", "cleared_sell_mw": "ida_sell_volume",
            "cleared_buy_mw": "ida_buy_volume", "volume_report_issued_at": "ida_issued_at"})
        rows = frame.merge(offers, on="delivery_utc", how="left", validate="one_to_one")
        quarters = range(48 if market == Market.IDA3 else 0, 96)
        rows = rows.loc[rows["quarter"].isin(quarters)].copy()
        rows["da_known"] = True  # Training uses absolute intraday outcomes and no current-day DA outcome features.
        rows["ida_published_at"] = confirmed_issues(rows["ida_issued_at"], gate_times(rows["date"], market))
        train, calibration, _ = intraday_fit_history(rows, market, gate, settings["train_end"], settings["calibration_end"])
        model = fit_forecast(train, calibration, use_gas=False, rolling=False, scenario_quarters=quarters)
        wanted = rows.loc[rows["date"].isin(days)].copy()
        estimates = model.predict(wanted, calibration, update_offsets=False)
        stages[market] = {}
        for day, indices in wanted.groupby("date", sort=True).indices.items():
            products = wanted.iloc[indices].set_index("delivery_utc").rename(columns={"price_eur_mwh": "ida_price"})
            volume, premiums = recovery_inputs(rows, day, products["gate"].iat[0], products["quarter"].to_numpy())
            products["da_price"] = stages[gate][day][0]["da_price"].reindex(products.index)
            stages[market][day] = products, estimates[indices], (volume, premiums, None)
    return stages


def collect_history(gate, stages):
    markets = tuple(stages)
    samples = {market: [] for market in markets}
    signals, published_days, dates = [], [], []
    for day in stages[gate]:
        inputs = {market: stages[market][day] for market in markets}
        if any(stage[2] is None for stage in inputs.values()):
            continue
        blocks, published = {}, []
        for market, stage in inputs.items():
            rows = stage[0]
            if (not rows["ida_status"].eq("cleared").all() or rows["ida_published_at"].isna().any()
                    or len(rows) != (48 if market == AUCTIONS[-1] else 96)):
                break
            forecast = gate_market_forecast(stage)
            if not np.array_equal(forecast.quarter, np.arange(48 if market == AUCTIONS[-1] else 0, 96)):
                break
            price = rows["ida_price"].to_numpy()
            volume = rows[["ida_sell_volume", "ida_buy_volume"]].to_numpy()
            if not np.isfinite(price).all() or not np.isfinite(volume).all() or (volume < 0.).any():
                break
            blocks[market] = observed_block(forecast, price, volume)
            published.append(rows["ida_published_at"].max())
        if len(blocks) != len(markets):
            continue
        if any(stamp >= later.auction_gate(day.date()) for stamp, later in zip(published[:-1], markets[1:], strict=True)):
            continue
        for market, block in blocks.items():
            samples[market].append(block)
        dates.append(day.date().isoformat())
        signals.append(gate_signals(inputs[gate]))
        published_days.append(max(published))
    if len(dates) < 10:
        raise ValueError(f"{gate} needs ten complete historical price and volume paths")
    ranks = {market: np.array([block[0] for block in stored]) for market, stored in samples.items()}
    volume = {market: np.array([block[1] for block in stored]) for market, stored in samples.items()}
    return dates, JointAuctionHistory(pd.DatetimeIndex(published_days).tz_convert("UTC"), np.array(signals), ranks, volume)


def save_history(path, histories):
    arrays = {}
    for gate, history in histories.items():
        arrays[f"{gate}_available_ns"] = history.available_at.as_unit("ns").asi8
        arrays[f"{gate}_signals"] = history.signals
        for market, rank in history.ranks.items():
            arrays[f"{gate}_{market}_ranks"] = rank
            arrays[f"{gate}_{market}_volume_ratios"] = history.opposing_volume_ratios[market]
    output = BytesIO()
    np.savez_compressed(output, **arrays)
    atomic_write(path, output.getvalue())


def load_history(path):
    with np.load(path, allow_pickle=False) as archive:
        histories = {}
        for i, gate in enumerate(GATES):
            if f"{gate}_available_ns" not in archive:
                continue
            dates = pd.to_datetime(archive[f"{gate}_available_ns"], utc=True, unit="ns")
            ranks = {market: archive[f"{gate}_{market}_ranks"] for market in GATES[i:]}
            volume = {market: archive[f"{gate}_{market}_volume_ratios"] for market in GATES[i:]}
            histories[gate] = JointAuctionHistory(dates, archive[f"{gate}_signals"], ranks, volume)
    return histories
