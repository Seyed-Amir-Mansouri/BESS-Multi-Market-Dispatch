"""Causal historical scenarios for valuing later markets in the DA decision.

Auction reports require their own issue time. The public balancing CSV has
delivery timestamps only. Model a seven-day delay, record that assumption and
do not treat the archive as a historical versioned live feed.
"""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import report_times
from bess_optimizer.market import Market
from experiments import mfrr_scheduled_replay as manual
from experiments import recovery_coord_plan as policy

HISTORY = 42
LAG = 7
SIGN = np.array([1., -1.])
N = policy.N


@dataclass(frozen=True)
class Observations:
    da: np.ndarray
    capacity: np.ndarray
    activation: np.ndarray
    energy: np.ndarray
    scheduled: np.ndarray
    auctions: np.ndarray
    dates: tuple


@dataclass(frozen=True)
class Values:
    capacity: np.ndarray
    acceptance: np.ndarray
    service: np.ndarray
    ida: np.ndarray
    manual: np.ndarray
    recovery: np.ndarray
    revenue_paths: np.ndarray


def history_files(root, last):
    """Read only the historical segment needed for this replay. No fitting here."""
    end = last-timedelta(days=LAG)
    auctions = pd.read_csv(root / "runs/two_day_results/inputs/omie.csv", low_memory=False)
    mask = (auctions.delivery_date.between("2025-10-01", end.isoformat())
            & auctions.market.isin(["DA", "IDA2", "IDA3"]) & auctions.status.eq("cleared"))
    auctions = auctions.loc[mask].copy()
    auctions["issue"] = report_times(auctions.volume_report_issued_at)
    auctions["delivery_utc"] = pd.to_datetime(auctions.delivery_utc, utc=True)
    source = root / "runs/afrr_annual_backfill/verified-year/market-filled.csv"
    market = pd.read_csv(source)
    market["delivery_utc"] = pd.to_datetime(market.delivery_utc, utc=True)
    # Use complete normal-length days and exactly matched delivery quarters.
    market = market.set_index("delivery_utc").sort_index()
    result = {}
    groups = {(label, name): block.set_index("delivery_utc") for (label, name), block in
              auctions.groupby(["delivery_date", "market"])}
    for label, name in groups:
        if name != "DA":
            continue
        d = date.fromisoformat(label)
        periods = pd.DatetimeIndex(Market.DAY_AHEAD.periods(d))
        if len(periods) != N:
            continue
        frame = groups[label, name]
        if (not frame.index.equals(periods) or not frame.issue.gt(Market.DAY_AHEAD.auction_gate(d)).all()
                or not np.isfinite(frame.price_eur_mwh).all()):
            continue
        block = market.reindex(periods)
        def pair(field):
            return block[[field.format(side) for side in ("up", "down")]].to_numpy(dtype=float)
        prices = pair("afrr_reserve_{}_price")
        if not np.isfinite(prices).all():
            continue
        volume = pair("afrr_reserve_{}_mw")
        calls = pair("afrr_activation_{}_mwh")
        duty = np.divide(4.*calls, volume, out=np.zeros_like(calls), where=volume > 0)
        energy = pair("afrr_energy_{}_price")
        duty = np.where(np.isfinite(energy) & np.isfinite(duty), np.clip(duty, 0., 1.), 0.)
        manual_price = np.where(pair("mfrr_scheduled_{}_mwh") > 0., pair("mfrr_scheduled_{}_price"), np.nan)
        sessions = []
        for m in (Market.IDA2, Market.IDA3):
            session = groups.get((label, m.value))
            if session is None:
                sessions.append((pd.NaT, np.full(N, np.nan)))
                continue
            issued = session.issue
            good = issued.gt(m.auction_gate(d)).all()
            by_quarter = session.price_eur_mwh.reindex(periods).to_numpy()
            sessions.append((issued.max() if good else pd.NaT, by_quarter))
        result[d] = (frame.issue.max(), frame.price_eur_mwh.to_numpy(), prices, duty, energy, manual_price, sessions)
    return result


def trailing(history, day):
    cutoff = Market.DAY_AHEAD.auction_gate(day)
    rows, labels = [], []
    for lag in reversed(range(LAG, LAG+HISTORY)):
        d = day-timedelta(days=lag)
        entry = history.get(d)
        if entry is None or pd.isna(entry[0]) or entry[0] >= cutoff:
            continue
        markets = np.stack([px if pd.notna(issue) and issue < cutoff else np.full(N, np.nan)
                            for issue, px in entry[-1]])
        rows.append((*entry[1:-1], markets))
        labels.append(d)
    if len(rows) < 7:
        raise ValueError("Insufficient pre-gate market history")
    return Observations(*(np.stack(values) for values in zip(*rows, strict=True)), tuple(labels))


def estimates(day, observed, da, reserve, *, quantiles=None, close=None):
    """Price a marginal MW using only forecasts and past scenarios.

    Historical spreads move with the DA node. Averages include zeros when
    service was unavailable. The capacity forecast is conditioned on weekends.
    Qualification and execution are still checked separately in the replay.
    """
    if not observed.dates or max(observed.dates) > day-timedelta(days=LAG):
        raise ValueError("Historical observations too recent for the DA gate")
    if (da.shape != (N,) or reserve.shape != (N, 2)
            or not np.isfinite(da).all() or not np.isfinite(reserve).all()):
        raise ValueError("Invalid pre-auction inputs")
    same = np.array([(d.weekday() >= 5) == (day.weekday() >= 5) for d in observed.dates])
    if same.sum() < 5:
        same[:] = True
    historical = observed.capacity[same]
    # Equal weight on delayed empirical prices and the forecast. At the gate
    # switch to the submitted quote and updated median.
    if quantiles is None:
        center = reserve
        quote = np.quantile(historical, .25, axis=0)
    else:
        if (quantiles.shape != (N, 2, 9) or not np.isfinite(quantiles).all()
                or (np.diff(quantiles, axis=2) < 0.).any()):
            raise ValueError("Invalid reserve quantiles")
        center = quantiles[:, :, 4]
        quote = np.maximum(.01, np.round(quantiles[:, :, 3], 2))
    historical_center = np.median(historical, axis=0)
    scale = np.divide(center, historical_center, out=np.ones_like(center), where=historical_center > 0.)
    simulated = historical*(.5+.5*np.clip(scale, .5, 2.))
    selected = simulated >= quote
    acceptance = selected.mean(axis=0)
    payment = (selected*simulated).mean(axis=0)

    # Marginal value of restoring charge after an extra export or import.
    if close is None:
        close = da[-4:].mean() + np.array([-20., 20.])
    if np.shape(close) != (2,) or not np.isfinite(close).all():
        raise ValueError("Missing replenishment marks")
    replace = policy.WEAR+max(0., close[1])/policy.ETA**2
    sell = (close[0]-policy.WEAR)*policy.ETA**2
    recovery = np.array([replace, sell])
    shift = da-observed.da
    edge = (observed.energy + shift[:, :, None] - recovery)*SIGN
    called = np.where(np.isfinite(edge), np.maximum(0., edge)*observed.activation, 0.)
    # Do not assign positive energy value unless the capacity offer wins.
    paths = selected*(simulated+policy.Q*called[same])
    service = paths.mean(axis=0)

    # Alternative use of a MW. Historical prices are indicative, and a
    # scheduled award still needs residual depth and both ramp shoulders.
    prices = observed.scheduled + shift[:, :, None]
    hurdle = manual.limits(np.zeros(N), da, "protected")
    manual_edge = (prices-recovery)*SIGN
    possible = (prices-hurdle)*SIGN >= 1.
    # The protected control assumes a 10% scheduled opportunity. The
    # portfolio can only access residual depth after other participants.
    scheduled = policy.Q*.10*np.where(possible, np.maximum(manual_edge, 0.), 0.).mean(axis=0)
    scheduled[0] = scheduled[policy.STOP-1:] = 0.
    # A limit order is profitable only at its quoted side and after restoration.
    auction_px = observed.auctions+shift[:, None, :]
    net = (auction_px[:, :, :, None]-recovery)*SIGN-policy.ASSUMPTIONS.fee_eur_mwh
    hit = (auction_px[:, :, :, None]-da[:, None])*SIGN >= policy.ASSUMPTIONS.quote_buffer_eur_mwh
    ida = .25*np.where(hit, np.maximum(0., net), 0.).mean(axis=0)
    if not all(np.isfinite(v).all() for v in (service, scheduled, ida)):
        raise ValueError("Nonfinite linked market value")
    return Values(payment, acceptance, service, ida, scheduled, recovery, paths)
