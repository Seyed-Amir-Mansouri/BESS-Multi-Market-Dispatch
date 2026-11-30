"""Independently audit auction submissions, fills and physical state in replays."""

import numpy as np
import pandas as pd

from .auction_lsmc import recovery_index, robust_portfolio
from .auction_stack import AUCTIONS, clear_auction_at_gate
from .ida1 import auction_quote_limits, scheduled_dispatch
from .intraday_quarter_study import verify_dispatch
from .reserve_commitment import charge_change


def auction_profit_breakdown(schedule, result, battery):
    """Separate auction cash from the costs of delivering the resulting position."""
    ledger = pd.DataFrame({"day_ahead_eur": result["da_trade_eur"] - result["da_revenue_tax_eur"]})
    for market in AUCTIONS:
        tag = market.lower()
        ledger[f"{tag}_eur"] = result[f"{tag}_trade_eur"] - result[f"{tag}_fee_eur"] - result[f"{tag}_revenue_tax_eur"]
    ledger["imbalance_eur"] = result["imbalance_eur"]
    ledger["delivery_cost_eur"] = -result[["final_import_fee_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum(axis=1)
    ledger["net_eur"] = ledger.sum(axis=1)
    np.testing.assert_allclose(ledger["net_eur"], result["net_eur"], atol=1e-7, rtol=0.)
    da = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
    after_ida1 = da + result["ida1_filled_mwh"].to_numpy()
    return ledger.assign(delivery_utc=result["delivery_utc"], da_position_mwh=da,
                         ida1_charge_change_mwh=charge_change(after_ida1, battery) - charge_change(da, battery),
                         **result[["ida1_bid_mw", "ida1_limit_eur_mwh", "ida1_price_eur_mwh", "ida1_filled_mwh",
                                   "ida2_filled_mwh", "ida3_filled_mwh", "deviation_mwh"]])


def verify_auction_execution(study, day, schedule, result, battery, opportunities):
    """Rebuild each committed position from the original day-ahead schedule."""
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    if not timeline.equals(pd.DatetimeIndex(result["delivery_utc"])) or not timeline.is_unique:
        raise ValueError("Auction replay must preserve the unique day-ahead delivery periods")
    position = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
    hours = np.full(len(timeline), .25)
    da = scheduled_dispatch(position, hours, battery, study.solver)
    if not np.isclose(da.soc_mwh[-1], battery.target_soc_mwh, atol=1e-6, rtol=0.):
        raise ValueError(f"{day:%Y-%m-%d}: day-ahead trades alter the common overnight target")
    da_prices = schedule["price_eur_mwh"].to_numpy()
    if not np.allclose(result["da_trade_eur"], position * da_prices, atol=1e-6, rtol=0.):
        raise ValueError(f"{day:%Y-%m-%d}: day-ahead cash differs from the accepted schedule")
    prior_issue = None
    recovery = recovery_index(timeline)
    verified = {}
    for market in AUCTIONS:
        rows, estimates, inputs = study.stages[market][day]
        tag = market.lower()
        offered = result[f"{tag}_bid_mw"].to_numpy()
        limits = result[f"{tag}_limit_eur_mwh"].to_numpy()
        locations = timeline.get_indexer(rows.index)
        eligible = np.zeros(len(timeline), dtype=bool)
        products = pd.DatetimeIndex(list(market.eligible_periods(day.date()).values()))
        if not rows.index.equals(products) or (locations < 0.).any():
            raise ValueError(f"{day:%Y-%m-%d}: invalid {market} delivery calendar")
        eligible[locations] = True
        active = np.abs(offered) > 1e-8
        if (not np.isfinite(offered).all() or (active & ~eligible).any()
                or not np.array_equal(active, np.isfinite(limits))
                or not np.allclose(offered * 10., np.round(offered * 10.), atol=1e-6, rtol=0.)):
            raise ValueError(f"{day:%Y-%m-%d}: invalid {market} bid eligibility, price or lot size")
        if active.any():
            gate = rows["gate"].iat[0]
            if inputs is None or (prior_issue is not None and (pd.isna(prior_issue) or prior_issue >= gate)):
                raise ValueError(f"{day:%Y-%m-%d}: {market} orders use an unverified market position")
            volume = inputs[0]
            depth = np.where(offered[locations] < 0., volume[:, 0], volume[:, 1])
            caps = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
            if (np.abs(offered[locations]) > caps + 1e-6).any():
                raise ValueError(f"{day:%Y-%m-%d}: {market} orders exceed the shared volume cap")
            buy, sell = auction_quote_limits(estimates, study.auction)
            wanted = np.where(offered[locations] < 0., buy, sell)
            if not np.allclose(limits[locations][active[locations]], wanted[active[locations]], atol=1e-6, rtol=0.):
                raise ValueError(f"{day:%Y-%m-%d}: {market} orders change the benchmark quote opportunities")
            if not robust_portfolio(position, offered, battery, recovery):
                raise ValueError(f"{day:%Y-%m-%d}: {market} offers fail charge or power checks under partial settlement")
        filled, _, trade, fees, tax, prior_issue = clear_auction_at_gate(rows, locations, offered, limits, market,
                                                                       study.costs, study.auction, prior_issue)
        for name, values in (("filled_mwh", filled), ("trade_eur", trade), ("fee_eur", fees), ("revenue_tax_eur", tax)):
            if not np.allclose(result[f"{tag}_{name}"], values, atol=1e-6, rtol=0.):
                raise ValueError(f"{day:%Y-%m-%d}: {market} {name} differs from the independently settled orders")
        position += filled
        verified[f"{tag}_submitted_quarters"] = int(active.sum())
    if not np.allclose(result["scheduled_mwh"], position, atol=1e-6, rtol=0.):
        raise ValueError(f"{day:%Y-%m-%d}: committed position does not reconcile across the four auctions")
    if result["deviation_mwh"].iloc[:recovery].abs().gt(1e-6).any():
        raise ValueError(f"{day:%Y-%m-%d}: charge recovery changes a delivery before the approved window")
    verify_dispatch(result, day, opportunities, battery, eligible_auctions=AUCTIONS)
    return verified
