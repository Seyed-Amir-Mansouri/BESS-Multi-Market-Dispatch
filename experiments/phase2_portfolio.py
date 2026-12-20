"""Reprice downstream commitments after a Phase 2 program change, without repricing DA."""

import numpy as np
import pandas as pd

from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, offer_updates, rolling_offer_profile
from bess_optimizer.auction_stack import bid_at_gate, settle
from bess_optimizer.market import Market, afrr_backup_deadline
from bess_optimizer.reserve_activation import activation_ledger
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.rolling_continuous import forecast_recovery_prices, reserve_award_time
from experiments.balancing_control_trace import CASH, ORDERS, clear, recovery_start
from experiments.phase2_policy import inventory


def validate(rows):
    """Independent meter, cash and program checks for both orders of activation."""
    def equal(left, right, field):
        if not np.allclose(left, right, atol=1e-6, rtol=0.):
            raise ValueError(f"{rows.date.iat[0]} mismatch in {field}")

    schedule = rows.pdvp_mwh + rows.ida2_filled_mwh + rows.ida3_filled_mwh
    equal(schedule, rows.scheduled_mwh, "confirmed positions")
    equal(rows.soc_mwh, rows.opening_mwh + (.95 * rows.imported_mwh - rows.exported_mwh / .95).cumsum(), "SOC")
    equal(rows.soc_mwh.iat[-1], rows.closing_mwh.iat[-1], "handoff")
    deviation = rows.exported_mwh - rows.imported_mwh - schedule - rows.delivered_up_mwh + rows.delivered_down_mwh
    equal(rows.deviation_mwh, deviation, "adjusted deviations")
    equal(rows["cash_Imbalance"], np.where(rows.deviation_mwh > 0, rows.imbalance_up, rows.imbalance_down)
          * rows.deviation_mwh, "imbalance cash")
    equal(rows["cash_DA"], rows.price_eur_mwh * rows.da_mwh, "original DA cash")
    equal(rows["cash_aFRR capacity"], rows.capacity_up_eur + rows.capacity_down_eur, "aFRR capacity")
    equal(rows["cash_aFRR energy"], rows.delivered_up_mwh * rows.rate_up - rows.delivered_down_mwh * rows.rate_down,
          "aFRR energy")
    equal(rows.wear_eur, rows.exported_mwh * 5., "wear")
    equal(rows.final_import_fee_eur, np.maximum(-schedule, 0.) * .0407, "import fee")
    equal(rows["cash_Battery costs"], -rows.wear_eur - rows.final_import_fee_eur, "costs")
    equal(rows.net_eur, rows[CASH].sum(axis=1), "portfolio before Phase 2 cash")
    for side in ("up", "down"):
        if (rows[f"award_{side}_mw"] > rows[f"bid_{side}_mw"] + 1e-6).any():
            raise ValueError("Reserve award exceeds bid")
    if (not rows.soc_mwh.between(-1e-6, 40. + 1e-6).all()
            or not (rows.imported_mwh + rows.exported_mwh).between(-1e-6, 5. + 1e-6).all()
            or not (schedule * 4 + rows.award_up_mw).le(20. + 1e-6).all()
            or not (schedule * 4 - rows.award_down_mw).ge(-20. - 1e-6).all()):
        raise ValueError("Power or charge limit exceeded")


def auction_fields(data, rows, day):
    for market in (Market.IDA2, Market.IDA3):
        prefix = market.value.lower()
        for suffix in ("bid_mw", "filled_mwh", "position_known_at"):
            field = f"{prefix}_{suffix}"
            data[field] = rows[field].to_numpy() if rows is not None else (pd.NaT if suffix == "position_known_at" else 0.)
        bid = data[prefix + "_bid_mw"].ne(0)
        data[prefix + "_submitted"] = bool(bid.any())
        data[prefix + "_solve"] = rows[prefix + "_solve"].iat[0] if rows is not None else "suspended"
        issue = pd.to_datetime(data.loc[bid, prefix + "_position_known_at"], utc=True)
        if bid.any() and issue.notna().all():
            if issue.min() <= market.intraday_gate(day.date()):
                raise ValueError("Auction reported before gate")
            data[prefix + "_issue"] = issue.max()
        else:
            data[prefix + "_issue"] = pd.NaT
        data["cash_" + market.value] = (rows[prefix + "_trade_eur"] - rows[prefix + "_fee_eur"]
                                        - rows[prefix + "_revenue_tax_eur"]) if rows is not None else 0.


def bounded_order(solver, submit):
    """Keep earlier fills. Bound only this auction's solve, restoring options afterwards."""
    name, backend = solver
    if name != "gurobi":
        raise ValueError("The study uses its original single-thread Gurobi settings")
    previous = {k: backend.options.get(k) for k in ("TimeLimit", "MIPGapAbs")}
    try:
        for label, budget, gap in (("normal", 15., None), ("five-cent retry", 10., .05)):
            backend.options["TimeLimit"] = budget
            if gap is not None:
                backend.options["MIPGapAbs"] = gap
            try:
                return submit(True), label
            except RuntimeError as err:
                if str(err) != "gurobi returned maxTimeLimit":
                    raise
        return submit(False), "timeout, no new order"
    finally:
        for key, value in previous.items():
            if value is None:
                backend.options.pop(key, None)
            else:
                backend.options[key] = value


def auctions(study, day, timeline, plan, position, asset, reserve, start):
    """Replay the two eligible auctions with a separate timeout at each gate."""
    schedule = position.copy()
    cash = np.zeros_like(schedule)
    entries = {}
    issue = None
    for market in (Market.IDA2, Market.IDA3):
        stage = study.stages[market][day]

        def submit(enabled):
            payload = stage if enabled else (stage[0], stage[1], None)
            return bid_at_gate(market, payload, timeline, schedule, asset, study.costs, study.auction,
                               study.solver, study.settings["risk_weight"], issue, 2.,
                               recovery_start=start, reserve=reserve)

        (fills, value, ledger, issue), label = bounded_order(study.solver, submit)
        entries.update(ledger)
        entries[market.value.lower() + "_solve"] = label
        schedule += fills
        cash += value
    meter = settle(plan, position, schedule, cash, asset, study.costs, study.auction, study.solver, start)
    return plan.assign(**entries, **meter)


def reschedule(base, changes, receipt, reserve_ready, context):
    """Only call after a binding award or a delayed response to a submitted bid.

    Keep the control's capacity market access even in the counterfactual
    with earlier private Phase 2 confirmation. A late PDVP freezes new
    reserve activity. All measured revised programs arrive before IDA2.
    """
    day, study, asset = (context[k] for k in ("day", "study", "asset"))
    duty = context["duty"]
    timeline = pd.DatetimeIndex(base.delivery_utc)
    if (not timeline.equals(pd.DatetimeIndex(context["signed"].delivery_utc))
            or pd.isna(receipt) or receipt + pd.Timedelta(minutes=2) >= Market.IDA2.intraday_gate(day.date())):
        raise ValueError("Unconfirmed program before IDA2 or inconsistent timeline")
    original = base.da_mwh.to_numpy()
    position = original + changes
    soc = inventory(position, asset.initial_soc_mwh)
    plan = context["signed"].assign(exported_mwh=np.maximum(position, 0.), imported_mwh=np.maximum(-position, 0.),
                                    soc_mwh=soc)
    starts = [recovery_start(timeline, eligible) for eligible in (False, True)]
    ordinary, protected = starts
    zeros = np.zeros(len(base))
    hours = np.full(len(base), .25)
    empty = ReserveCommitment(zeros, zeros, 1, 2.)
    valid = all(empty.baseline_is_feasible(position, hours, asset, start, 2.) for start in starts)
    known = pd.Timestamp(base.da_known_at.iat[0])
    ready = max(known, receipt) if reserve_ready and pd.notna(known) else pd.NaT
    if valid:
        status, awards, capacity, bids = clear(
            day, timeline, plan, asset, study, duty, context["prices"], context["books"],
            context["market"], context["curve"], ready)
    else:
        # A mandatory residual block can clear on a price tie. Keep the
        # assignment and record the cost of any forced metered deviation.
        status = "emergency recovery"
        awards, capacity, bids = np.zeros((3, len(base), 2))
    reserve = None
    if awards.any():
        start = protected
        reserve = ReserveCommitment(awards[:, 0], awards[:, 1], 1, 2., repeat_fractions=duty,
                                    combine_full_call=True, mode_specific_efficiency=True)
        reference = forecast_recovery_prices(context["history"], day, timeline,
                                             base.price_eur_mwh.to_numpy(), start)[start:]
        limits = EnergyPriceLimits(-1000., 1000.)
        quotes, _ = backup_offers(day.date(), timeline, position, awards, asset, study.costs, reference, limits,
                                  award_received_at=reserve_award_time(day), position_known_at=ready,
                                  decision_at=afrr_backup_deadline(day.date()) - pd.Timedelta(minutes=5))
    else:
        start = ordinary
    rows = auctions(study, day, timeline, plan, position, asset, reserve, start) if valid else None
    if valid:
        if not (reserve or empty).baseline_is_feasible(rows.scheduled_mwh.to_numpy(), hours, asset, start, 2.):
            raise ValueError(f"{day.date()} downstream auctions exceeded delivery margin")
    if awards.any():
        updates = offer_updates(day.date(), timeline, position, rows, [], awards, ready)

    shared = ["date", "delivery_utc", "da_known_at", "da_mwh", "price_eur_mwh", "opening_mwh", "closing_mwh",
              "imbalance_up", "imbalance_down", "cash_DA", "cash_IDA1", "cash_Continuous"]
    data = base[shared].copy().reset_index(drop=True)
    data = data.assign(pdvp_mwh=position, status=status, recovery_period=np.arange(len(base)) >= start,
                       scheduled_mwh=rows.scheduled_mwh.to_numpy() if valid else position)
    data["final_import_fee_eur"] = np.maximum(-data.scheduled_mwh, 0.) * study.auction.final_import_fee_eur_mwh
    auction_fields(data, rows, day)
    for i, side in enumerate(("up", "down")):
        data[f"bid_{side}_mw"] = bids[:, i]
        data[f"award_{side}_mw"] = awards[:, i]
        data[f"capacity_{side}_eur"] = capacity[:, i]
        data[f"duty_{side}"] = duty[:, i]
        data[f"rate_{side}"] = context["profile"][1][:, i]
    data["cash_aFRR capacity"] = capacity.sum(axis=1)

    traces = []
    for order in ORDERS:
        calls = (np.zeros_like(awards), np.zeros_like(awards))
        if awards.any():
            calls, _ = rolling_offer_profile(updates, timeline, context["profile"], quotes, awards, asset,
                                             study.costs, reference, limits, export_first=order)
        if awards.any() or not valid:
            report, meter = activation_ledger(data, awards, calls, asset, study.costs, start if valid else 0,
                                               export_first=order)
            if not report["fully_delivered"]:
                raise ValueError(f"{day.date()} undelivered activation or charge")
        else:
            meter = rows.assign(delivered_up_mwh=0., delivered_down_mwh=0., activation_eur=0.)
        result = data.assign(export_first=order)
        for field in ("imported_mwh", "exported_mwh", "soc_mwh", "delivered_up_mwh", "delivered_down_mwh",
                      "deviation_mwh", "wear_eur"):
            result[field] = meter[field].to_numpy()
        result["cash_aFRR energy"] = meter.activation_eur.to_numpy()
        result["cash_Imbalance"] = meter.imbalance_eur.to_numpy()
        result["cash_Battery costs"] = -(data.final_import_fee_eur + meter.wear_eur + meter.grid_charge_eur
                                         + meter.energy_tax_eur)
        result["net_eur"] = result[CASH].sum(axis=1)
        validate(result)
        traces.append(result)
    return traces
