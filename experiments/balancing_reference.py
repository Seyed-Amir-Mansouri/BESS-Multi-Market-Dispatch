"""Portfolio hindsight with a protected Phase 2 auction ahead of the existing reserve gate."""

from dataclasses import replace
from math import ceil, floor

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.five_market_benchmark import LOT_MWH, solve_benchmark_model
from bess_optimizer.overnight_hindsight import linked_model, verify_linked_delivery
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_acceptance import capacity_offers
from experiments.afrr_bid_evaluation import lower_capacity_quote
from experiments.afrr_capacity_book_replay import book_reference_day
from experiments.afrr_volume_bid_receipts import review_capacity_gate
from experiments.balancing_archive_audit import SIGN
from experiments.mfrr_positions import commitment
from experiments.mfrr_scheduled_hindsight import solve
from experiments.mfrr_scheduled_replay import Battery, account, boards, clocks, envelope, settle
from experiments.phase2_comparison import MF, P2
from experiments.phase2_policy import ETA, EPS, Ladder, MWH_TICK, execute, inventory, limits


def reference_days(context):
    """Match the earlier capacity cutoff, lower quote and book-based quote menus."""
    day, price, asset = (context[k] for k in ("day", "prices", "asset"))
    timeline = pd.DatetimeIndex(context["signed"].delivery_utc)
    quantiles = np.stack([price[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
    offers = capacity_offers(context["books"], timeline, quantiles, (asset.export_mw, asset.import_mw))
    curve = read_curves(context["curve"])
    zero = price[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
    clearing = verify_curves(curve, context["market"], zero, round_awards=True)
    if not clearing.matched.all():
        raise ValueError(f"{day.date()} failed capacity reconstruction")
    plain, reserved = book_reference_day(
        day, context["signed"], {}, asset, context["study"], {day.date().isoformat(): context["profile"]},
        curve, offers[0] if offers else {}, price, clearing, context["duty"], extra_prices=(lower_capacity_quote(price),))
    if (len(timeline) - plain.recovery_start != 8 or len(timeline) - reserved.recovery_start != 5
            or any(b.market not in ("IDA2", "IDA3") for b in plain.batches)):
        raise ValueError("Recovery or auction scope changed")
    return plain, replace(reserved, joint_reserve=replace(reserved.joint_reserve, gate=review_capacity_gate(day.date())))


def frontier(record, band):
    """Nondominated cent quotes and reachable quantities for a single strict reduction block.

    A smaller on-tick offer needs no extra volume at the same price. A partial
    final tick needs the next whole submission tick, including in the risk test.
    """
    sign = SIGN[record.side]
    defensive = band[int(sign > 0)]
    if any(sign * (p - defensive) > EPS for p, q in record.verified if q > 0):
        raise ValueError("A mandatory defensive block could clear")
    quotes = {band[int(sign < 0)]}
    for rate, qty in record.verified:
        if abs(rate - round(rate, 2)) > EPS or not np.isfinite([rate, qty]).all() or qty < 0.:
            raise ValueError("Unexpected competitor tick or quantity")
        quotes.add(round(rate - .01 * sign, 2))
    prior = 0.
    for px in sorted(quotes, reverse=sign > 0):
        if not band[0] <= px <= band[1]:
            continue
        volume = min(1.25, sum(q for p, q in record.verified if sign * (p - px) > EPS))
        if volume <= prior + EPS:
            continue
        ticks = floor((volume + EPS) / MWH_TICK)
        if ticks * MWH_TICK > prior + EPS:
            yield px, ticks, 0.
        if volume > ticks * MWH_TICK + EPS:
            yield px, ticks + 1, volume
        prior = volume
        if prior >= 1.25 - EPS:
            break


def add_phase2(model, day, records):
    """Treat the old DA block as PDVP and reconstruct the genuine pre-award DA program."""
    x = model.day[0]
    n = len(records)
    band = limits(day.prices.min() < 1.)
    menu = {t: list(frontier(r, band)) for t, r in enumerate(records)}
    # Mandatory residuals cover the entire DA position, even in recovery.
    opt = {(t, i): tier for t in range(n - 8) for i, tier in enumerate(menu[t])}
    p = x.reduction = pyo.Block(concrete=True)
    p.ticks = pyo.Var(tuple(opt), domain=pyo.NonNegativeIntegers, bounds=lambda b, t, i: (0, opt[t, i][1]))
    p.chosen = pyo.Var([k for k, item in opt.items() if item[2] or len(menu[k[0]]) > 1], domain=pyo.Binary)
    p.rules = pyo.ConstraintList()
    for k, (_, ticks, partial) in opt.items():
        if partial:
            p.rules.add(p.ticks[k] == ticks * p.chosen[k])
        elif k in p.chosen:
            p.rules.add(p.ticks[k] <= ticks * p.chosen[k])
    p.pre = pyo.Var(x.period, bounds=(0, 40))
    p.risk = pyo.Var(x.period, ("up", "down"), bounds=(0, 2))
    p.fill = pyo.Expression(x.period)
    p.offer = pyo.Expression(x.period)
    p.payment = pyo.Expression(x.period)
    p.da = pyo.Expression(x.period)
    x.da.soc[n - 1].unfix()
    p.pre[n - 1].fix(day.closing_mwh)
    for t, r in enumerate(records):
        side = r.side
        sign = SIGN[side]
        keys = [(t, j) for j in range(len(menu[t]))] if t < n - 8 else []
        if len(keys) > 1:
            p.rules.add(sum(p.chosen[k] for k in keys) <= 1)
        amounts = {k: (opt[k][2] * p.chosen[k] if opt[k][2] else p.ticks[k] * MWH_TICK) for k in keys}
        p.fill[t] = sign * sum(amounts.values())
        p.payment[t] = sign * sum(opt[k][0] * amounts[k] for k in keys)
        p.offer[t] = MWH_TICK * sum(p.ticks[k] for k in keys)
        signed = x.da.discharge[t] - x.da.charge[t]
        p.da[t] = signed - p.fill[t]
        if keys:
            # An up award only reduces consumption. Down only reduces generation.
            mode = x.da.charging[t] if sign > 0 else 1 - x.da.charging[t]
            p.rules.add(-sign * p.da[t] <= 5. * mode)
            p.rules.add(p.offer[t] <= 1.25 * mode)
            p.rules.add(p.offer[t] <= -sign * p.da[t] + 5. * (1 - mode))
        old = day.opening_mwh if not t else p.pre[t - 1]
        correction = p.fill[t] * (ETA if sign > 0 else 1 / ETA)
        p.rules.add(p.pre[t] == old + ETA * x.da.charge[t] - x.da.discharge[t] / ETA + correction)
        for direction in ("up", "down"):
            before = p.risk[t - 1, direction] if t else 0.
            cost = ETA if direction == "up" else 1. / ETA
            p.rules.add(p.risk[t, direction] == before + (p.offer[t] * cost if side == direction else 0.))
        # Worst independent assignments must respect both recovery windows.
        late = n - t - 1
        low = max(0., day.closing_mwh - late * 5 * ETA) if late in (5, 8) else 0.
        high = min(40., day.closing_mwh + late * 5 / ETA) if late in (5, 8) else 40.
        p.rules.add(p.pre[t] - p.risk[t, "up"] >= low)
        p.rules.add(p.pre[t] + p.risk[t, "down"] <= high)
    # The original energy objective values PDVP at DA. Reverse only that mark.
    p.adjust = pyo.Expression(expr=sum(p.payment[t] - day.prices[t] * p.fill[t] for t in x.period))
    model.objective.set_value(model.objective.expr + p.adjust)


def vector(field):
    return np.array([float(pyo.value(value)) for value in field.values()])


def verify_phase2(x, day, records, result):
    """Replay the two-block ladder and physical extremes outside Pyomo."""
    p = x.reduction
    da, offers, fills, paid = map(vector, (p.da, p.offer, p.fill, p.payment))
    band = limits(day.prices.min() < 1.)
    if np.max(np.abs(da)) > 5.000001 or np.max(np.abs(offers / MWH_TICK - np.rint(offers / MWH_TICK))) > 1e-5:
        raise ValueError("Invalid DA power or Phase 2 tick")
    prices = np.zeros(len(da))
    for t, pos in enumerate(da):
        side = "up" if pos < 0 else "down"
        defensive = band[int(pos < 0)]
        price = round(paid[t] / fills[t], 2) if abs(fills[t]) > EPS else defensive
        prices[t] = price
        bid = Ladder(side, abs(pos), offers[t], price, defensive)
        checked = execute(bid, records[t], "verified")
        if not np.allclose(checked, [fills[t], paid[t], 0.], atol=1e-6, rtol=0.):
            raise ValueError("Phase 2 incumbent failed independent fill replay")
    for path in (da, da + np.where(da < 0, offers, 0.), da - np.where(da > 0, offers, 0.), da + fills):
        soc = inventory(path, day.opening_mwh)
        if (soc.min() < -1e-6 or soc.max() > 40.000001 or abs(soc[-1] - day.closing_mwh) > 2.000001
                or any(not day.closing_mwh - q * 5 * ETA - 1e-6 <= soc[-q-1] <= day.closing_mwh + q * 5 / ETA + 1e-6
                       for q in (5, 8))):
            raise ValueError("Phase 2 independent inventory protection failed")
    if abs(inventory(da, day.opening_mwh)[-1] - day.closing_mwh) > 1e-6:
        raise ValueError("Pre-award DA plan missed closing charge")
    result["original_da_mwh"] = da
    result["phase2_offer_mwh"] = offers
    result["phase2_price"] = prices
    result["phase2_fill_mwh"] = fills
    return paid.sum()


def reconstruct(x, day, records, base):
    """Extract the portfolio, including the actual issue times of any IDA orders."""
    trace = base[["date", "delivery_utc", "da_known_at", "opening_mwh", "closing_mwh", "price_eur_mwh",
                  "duty_up", "duty_down", "imbalance_up", "imbalance_down"]].copy()
    cash = {f"cash_{key}": float(pyo.value(value)) for key, value in x.market_cash.items()}
    plan = vector(x.da.discharge) - vector(x.da.charge)
    trace["da_mwh"] = plan
    trace["original_da_mwh"] = plan
    trace["phase2_fill_mwh"] = 0.
    cash[P2], cash[MF] = 0., 0.
    if records is not None:
        cash[P2] = verify_phase2(x, day, records, trace)
        cash["cash_DA"] = day.prices @ trace.original_da_mwh
    for name in ("ida2", "ida3"):
        trace[f"{name}_submitted"] = False
        trace[f"{name}_issue"] = pd.NaT
        trace[f"{name}_filled_mwh"] = 0.
    for j, batch in enumerate(day.batches):
        field = batch.market.lower()
        order = x.batch[j]
        filled = np.zeros(len(plan))
        for t in order.contract:
            filled[t] = LOT_MWH * round(pyo.value(order.sell[t] - order.buy[t]))
        if np.any(filled):
            trace[f"{field}_submitted"] = True
            trace[f"{field}_issue"] = batch.result_at
            trace[f"{field}_filled_mwh"] = filled
            plan = plan + filled
    # Do not let a +1e-15 residual at zero change the efficiency of a down call.
    trace["scheduled_mwh"] = np.where(np.abs(plan) < 1e-8, 0., plan)
    trace["recovery_period"] = np.arange(len(trace)) >= day.recovery_start
    awards, calls = np.zeros((2, len(trace), 2))
    if day.joint_reserve is not None:
        for (t, side), bid in x.capacity.items():
            awards[t, side] = round(pyo.value(bid.award))
            calls[t, side] = round(pyo.value(bid.call)) * day.joint_reserve.fractions[t, side] * .25
        if not np.allclose(vector(x.nominal), plan, atol=1e-6, rtol=0.):
            raise ValueError("Auction fills do not reproduce the protected schedule")
    for j, direction in enumerate(("up", "down")):
        trace[f"award_{direction}_mw"] = awards[:, j]
        trace[f"delivered_{direction}_mwh"] = calls[:, j]
    trace["imported_mwh"] = vector(x.charge)
    trace["exported_mwh"] = vector(x.discharge)
    trace["soc_mwh"] = vector(x.soc)
    trace["final_import_fee_eur"] = np.maximum(0., -plan) * .0407
    trace["cash_Battery costs"] = -trace.final_import_fee_eur - 5. * trace.exported_mwh
    diff = trace.exported_mwh - trace.imported_mwh - plan - calls[:, 0] + calls[:, 1]
    trace["cash_Imbalance"] = diff * np.where(diff > 0., day.imbalance_up, day.imbalance_down)
    if (diff.iloc[:day.recovery_start].abs().max() > 1e-6 or
            any(abs(trace[k].sum() - cash[k]) > 1e-4 for k in ("cash_Imbalance", "cash_Battery costs"))
            or abs(trace.soc_mwh.iat[-1] - day.closing_mwh) > 1e-6):
        raise ValueError("Unexplained settlement or delivery discrepancy")
    return trace, cash


def extend(trace, cash, market):
    """Price-optimal scheduled mFRR for this earlier portfolio, including T-27 order sizes."""
    rates, volume, depth, missing = market
    if missing:
        raise ValueError("Unresolved mFRR period")
    gate = clocks(trace)
    awards = np.zeros_like(volume)
    status = "late initial position"
    combined = cash.copy()
    if gate.ready:
        status = "priced"
        try:
            early, final = boards(trace, gate, "protected")
        except ValueError as exc:
            # The inherited auction ceiling permits known-fill IDA3 orders that
            # would exceed the earlier uncertainty envelope. No early trades.
            if "IDA3 fill exceeded" not in str(exc) and "original protected dispatch is infeasible" not in str(exc):
                raise
            asset = Battery(initial_soc_mwh=trace.opening_mwh.iat[0], terminal_soc_mwh=trace.closing_mwh.iat[0])
            try:
                final = envelope(gate, trace.scheduled_mwh.to_numpy(), trace.price_eur_mwh.to_numpy(), asset,
                                 commitment(trace), False, "protected")
            except ValueError as failure:
                if "original protected dispatch is infeasible" not in str(failure):
                    raise
                trace["mfrr_up_mw"], trace["mfrr_down_mw"] = awards.T
                return combined, "no protected offer"
            early = replace(final, power=np.zeros_like(final.power), slack=np.zeros_like(final.slack))
            status = "after IDA3 only"
        meter = replace(account(trace.assign(net_eur=0.), gate), net=sum(cash.values()))
        try:
            awards, gain, _ = solve(meter, early, final, gate, rates, volume, depth, "depth", spread=True)
        except ValueError as failure:
            # A reserve price oracle can select a more stressful realized call
            # than the historical repeated-call guard. Reject the entire overlay.
            if str(failure) not in ("Activation exhausts battery energy", "Overlapping mFRR and aFRR exceed battery power",
                                    "Incremental dispatch crossed a committed aFRR power mode",
                                    "Insufficient time to recover charge", "Meter or handoff failed"):
                raise
            trace["mfrr_up_mw"], trace["mfrr_down_mw"] = awards.T
            return combined, "rejected overlay - " + str(failure)
        result = settle(meter, awards, rates, spread=True)
        combined[MF] = result["mfrr_cash_eur"]
        combined["cash_Battery costs"] += result["wear_delta_eur"]
        combined["cash_Imbalance"] += result["recovery_delta_eur"]
        if abs(sum(combined.values()) - sum(cash.values()) - gain) > 1e-5:
            raise ValueError("mFRR settlement does not reconcile")
    trace["mfrr_up_mw"], trace["mfrr_down_mw"] = awards.T
    return combined, status


def portfolio(day, context, records, base, market, solver):
    battery, study = context["asset"], context["study"]
    costs, fee = study.costs, study.auction.final_import_fee_eur_mwh
    if (not np.allclose([battery.initial_soc_mwh, battery.target_soc_mwh, battery.import_mw, battery.export_mw,
                         battery.charge_efficiency, battery.discharge_efficiency, battery.usable_mwh, fee,
                         costs.marginal_export_eur_mwh, costs.marginal_import_eur_mwh, costs.revenue_tax_fraction],
                        [base.opening_mwh.iat[0], base.closing_mwh.iat[0], 20., 20., ETA, ETA, 40., .0407, 5., 0., 0.],
                        rtol=0., atol=1e-7)
            or not np.allclose([day.prices, day.imbalance_up, day.imbalance_down, *context["duty"].T],
                               [base.price_eur_mwh, base.imbalance_up, base.imbalance_down, base.duty_up, base.duty_down],
                               rtol=0., atol=1e-7)):
        raise ValueError("The reference must use the control's inputs and battery")
    model = linked_model([day], (0., 40.), battery, costs, fee, 2., solver)
    if records is not None:
        add_phase2(model, day, records)
    result = solve_benchmark_model(model, solver)
    entry = dict(upper=result.upper_eur, reserve=day.joint_reserve is not None, redispatch=records is not None)
    if result.feasible_eur is None:
        return dict(entry, status="bound only"), None
    verify_linked_delivery(model, [day], battery, costs, fee)
    x = model.day[0]
    trace, cash = reconstruct(x, day, records, base)
    if abs(sum(cash.values()) - result.feasible_eur) > 1e-4:
        raise ValueError("Portfolio objective differs from cash")
    if day.joint_reserve is not None and not (trace.award_up_mw.sum() + trace.award_down_mw.sum()):
        return dict(entry, status="no award, use ordinary branch"), None
    combined, status = extend(trace, cash, market)
    return dict(entry, status=status, cash=cash, combined=combined,
                phase2_mwh=trace.phase2_fill_mwh.abs().sum(),
                mfrr_mwh=(trace.mfrr_up_mw + trace.mfrr_down_mw).sum() / 4), trace
