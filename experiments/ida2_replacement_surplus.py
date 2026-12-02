"""Revalue IDA2 replacements when IDA3 can sell excess charge as well as buy back a shortage."""

import numpy as np

from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.five_market_benchmark import LOT_MWH
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.reserve_commitment import charge_change
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, PATHS, ROOT, SHORTAGE_MWH
from experiments.ida2_paired_cycles import net_for_charge, physical_cost, safe_leg_caps
from experiments.ida2_recovery_risk import cash_under_prices, risk_adjusted_gain
from experiments.ida2_recovery_search import ordinary_delivery
from experiments.ida2_replacement_attribution import bid_from_changes, reconstruct_gate
from experiments.ida2_replacement_repricing import half_response_states
from experiments.ida2_replacement_scenario_check import ORIGINAL, replay_repriced_replacements, study_args, updated_rates
from experiments.ida2_settlement_forecast import UPDATED


TWO_SIDED, WORSE_RESPONSE = "buy_or_sell_repair", "allow_only_downside_from_sale_response"
POLICIES = (ORIGINAL, TWO_SIDED, WORSE_RESPONSE)
MIN_REPAIR_GAIN_EUR = .05


def sale_cash(study, fill, price):
    return fill * (price - study.auction.fee_eur_mwh - study.costs.sale_tax(price, LATER))


def delivery_state(study, battery, recovery, nominal, cash):
    physical = ordinary_delivery(nominal, battery, recovery)
    costs = physical_cost(physical, study.costs, 0.) + study.auction.final_import_fee_eur_mwh * np.maximum(0., -nominal)
    return cash - costs.sum(axis=-1), (physical - nominal)[..., recovery:]


def sale_order(study, nominal, battery, recovery, products, quotes, depth, pool, rates):
    effect = charge_change(nominal, battery)
    excess = battery.initial_soc_mwh + effect.sum() - battery.target_soc_mwh
    if excess < SHORTAGE_MWH:
        return None
    submitted = np.zeros((2, len(nominal)))
    submitted[1, products] = depth * study.auction.opposing_volume_share / 4.
    _, allowed = safe_leg_caps(nominal, submitted, battery, recovery)
    need = net_for_charge(effect - excess, battery) - nominal
    take = (np.floor(np.minimum(allowed, need) / LOT_MWH + 1e-8) * LOT_MWH)[products]
    active = np.flatnonzero(take >= LOT_MWH - 1e-8)
    if not len(active):
        return None
    prices = pool.prices[:, active]
    opposing = pool.opposing_volume_mw[:, active]
    fill = clear_bids(4. * take[active], quotes[active], prices, opposing[..., 1], opposing[..., 0], .25, study.auction)
    trial = np.broadcast_to(nominal, (len(active), len(nominal))).copy()
    trial[np.arange(len(active)), products[active]] += fill.mean(axis=0)
    projected = cash_under_prices(*delivery_state(study, battery, recovery, trial, sale_cash(study, fill, prices).mean(axis=0)), *rates)
    original = cash_under_prices(*delivery_state(study, battery, recovery, nominal[None, :], np.zeros(1)), *rates).item()
    best = int(np.argmax(projected[:, 0]))
    if projected[best, 0] <= original + MIN_REPAIR_GAIN_EUR:
        return None
    return int(active[best]), float(take[active[best]])


def score_day(study, day, schedule, battery, archived, stage, later, history, expected, fitted, receipt):
    _, gate, draws, pool, recovery, rates, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    rates = updated_rates(stage, day, recovery, rates, fitted, receipt)
    quotes = auction_quote_limits(stage[1], study.auction)
    products = gate.timeline.get_indexer(later[0].index)
    if (products < 0).any():
        raise ValueError("IDA3 must use the existing delivery periods")
    sale_quotes = auction_quote_limits(later[1], study.auction)[1]
    depth = later[2][0][:, 1]
    eligible = np.arange(len(gate.timeline))
    buys, sales = {}, {}

    def project(offers, limits):
        baseline_cash, baseline_dev, buy_cash, buy_dev = half_response_states(
            study, gate, battery, stage, later, draws, pool, recovery, offers, limits, buys)
        both_cash, both_dev = buy_cash.copy(), buy_dev.copy()
        fills, immediate = project_joint_fills(ROOT, eligible, offers, limits, draws[ROOT], study.costs, study.auction)
        nominal = gate.position + fills
        surplus = battery.initial_soc_mwh + charge_change(nominal, battery).sum(axis=1) - battery.target_soc_mwh
        transferred = 0.
        future = draws[LATER]
        for i in np.flatnonzero(surplus >= SHORTAGE_MWH):
            position = nominal[i]
            key = position.tobytes()
            if key not in sales:
                sales[key] = sale_order(study, position, battery, recovery, products, sale_quotes, depth, pool, rates)
            repair = sales[key]
            if repair is None:
                continue
            j, amount = repair
            price, (supply, demand) = future.prices[i, j], future.opposing_volume_mw[i, j]
            fill = float(clear_bids(4. * amount, sale_quotes[j], price, demand, supply, .25, study.auction))
            if fill <= 0.:
                continue
            repaired = position.copy()
            repaired[products[j]] += fill
            both_cash[i], both_dev[i] = delivery_state(study, battery, recovery, repaired, immediate[i] + sale_cash(study, fill, price))
            transferred += fill
        no_response = cash_under_prices(baseline_cash, baseline_dev, *rates)
        buy_only = .5 * (no_response + cash_under_prices(buy_cash, buy_dev, *rates))
        two_sided = .5 * (no_response + cash_under_prices(both_cash, both_dev, *rates))
        volume = np.abs(both_dev).sum(axis=1).mean()
        return buy_only, two_sided, float(volume), transferred / len(nominal)

    def utility(paths):
        return risk_adjusted_gain(paths, np.ones(1), study.settings["risk_weight"])

    base_buy, base_both, base_recovery, base_sale = project(gate.offered, gate.limits)
    records = []
    for candidate in archived.itertuples(index=False):
        buy, both, recovery_volume, sale = project(*bid_from_changes(gate, candidate.changed_orders, quotes))
        buy_gain, both_gain = buy - base_buy, both - base_both
        original = utility(buy_gain)
        np.testing.assert_allclose(original, getattr(candidate, UPDATED), atol=.002, rtol=0.)
        within_limit = recovery_volume <= base_recovery + MAX_EXTRA_RECOVERY_MWH + 1e-8
        records.append({"date": candidate.date, "window": candidate.window, "changed_orders": candidate.changed_orders,
                        "settled_gain_eur": candidate.settled_gain_eur, ORIGINAL: original,
                        TWO_SIDED: utility(both_gain) if within_limit else 0.,
                        WORSE_RESPONSE: utility(np.minimum(buy_gain, both_gain)) if within_limit else 0.,
                        "original_expected_repair_sale_mwh": base_sale, "expected_repair_sale_mwh": sale,
                        "two_sided_extra_recovery_mwh": recovery_volume - base_recovery})
    return records


if __name__ == "__main__":
    replay_repriced_replacements(study_args(__doc__), POLICIES, score_day,
                                 {"paths_per_batch": PATHS, "minimum_surplus_mwh": SHORTAGE_MWH,
                                  "minimum_repair_gain_eur": MIN_REPAIR_GAIN_EUR},
                                 "Checked surplus sales")
