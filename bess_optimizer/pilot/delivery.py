"""Reconcile a shadow plan with actual site evidence for one delivery day."""

import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from math import isfinite

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.market import Market
from bess_optimizer.settlement import energy_settlement, wear_charges

from .operator_settlement import AUCTION_PRICE_COLUMNS
from .schedule import settled_plan, utc_timestamp


MARKETS = ("DA", "IDA1", "IDA2", "IDA3", "Continuous")
FILL_FIELDS = ("scheduled_mwh", "trade_eur", "fee_eur", "qualifying_sale_eur")
PRICE_FIELDS = ("price_eur_mwh", "imbalance_up", "imbalance_down")
METER_FIELDS = ("imported_mwh", "exported_mwh", "opening_soc_mwh", "closing_soc_mwh")
RESERVE_FIELDS = ("imbalance_adjustment_mwh", "reserve_eur", "activation_eur", "afrr_penalties_eur")
SOC_TOLERANCE_MWH = .05
QUARTER_HOURS = .25
EPSILON = 1e-6


def match_intervals(data, timeline, fields, label, *, allow_missing_prices=False):
    rows = data.copy()
    rows["delivery_utc"] = rows.delivery_utc.map(utc_timestamp)
    if rows.delivery_utc.duplicated().any():
        raise ValueError(f"{label} has duplicate delivery intervals")
    rows = rows.set_index("delivery_utc")
    missing, extra = timeline.difference(rows.index), rows.index.difference(timeline)
    if len(missing) or len(extra):
        raise ValueError(f"{label} has {len(missing)} missing and {len(extra)} extra delivery intervals")
    rows = rows.loc[timeline, list(fields)].apply(pd.to_numeric, errors="raise").astype(float)
    values = rows.to_numpy()
    if np.isinf(values).any() or (not allow_missing_prices and np.isnan(values).any()):
        raise ValueError(f"{label} needs finite values for every delivery interval")
    return rows


def read_intervals(payload, timeline, fields, label, *, allow_missing_prices=False):
    rows = pd.read_csv(BytesIO(payload), usecols=["delivery_utc", *fields])
    return match_intervals(rows, timeline, fields, label, allow_missing_prices=allow_missing_prices)


def market_fills(payload, timeline, markets, prices, costs, delivery_date):
    raw = pd.read_csv(BytesIO(payload), usecols=["delivery_utc", "market", *FILL_FIELDS])
    if not raw.market.isin(markets).all() or set(raw.market) != set(markets):
        raise ValueError("Fill records must match the declared markets exactly")
    positions = pd.DataFrame(index=timeline)
    cash, levies, fees = {}, {}, {}
    for market in markets:
        rows = match_intervals(raw.loc[raw.market.eq(market)], timeline, FILL_FIELDS, f"{market} fills")
        if rows.qualifying_sale_eur.lt(0.).any():
            raise ValueError(f"{market} qualifying sales must be nonnegative")
        if market == "IDA3":
            eligible = Market.IDA3.eligible_periods(delivery_date).values()
            if (rows.loc[~timeline.isin(eligible)].abs() > EPSILON).any().any():
                raise ValueError("IDA3 fills or cash appear outside its eligible delivery intervals")
        price_field = AUCTION_PRICE_COLUMNS.get(market)
        if price_field in prices:
            clearing = prices[price_field]
            cancelled = clearing.isna()
            if (rows.loc[cancelled].abs() > EPSILON).any().any():
                raise ValueError(f"{market} fills or cash appear on products without a clearing price")
            if not np.allclose(rows.trade_eur, rows.scheduled_mwh * clearing.fillna(0.), rtol=0., atol=.02):
                raise ValueError(f"{market} trade cash differs from filled quantities at the clearing price")
        positions[market] = rows.scheduled_mwh
        levies[market] = costs.sale_tax(rows.qualifying_sale_eur.to_numpy(), market)
        fees[market] = rows.fee_eur.to_numpy()
        cash[market] = rows.trade_eur.to_numpy() - fees[market] - levies[market]
    return positions, pd.DataFrame(cash, index=timeline), pd.DataFrame(levies, index=timeline), pd.DataFrame(fees, index=timeline)


def battery_checks(meter, asset, soc_tolerance_mwh):
    charge_delta = meter.imported_mwh * asset.charge_efficiency - meter.exported_mwh / asset.discharge_efficiency
    charge_residual = meter.closing_soc_mwh - meter.opening_soc_mwh - charge_delta
    handoff_residual = meter.opening_soc_mwh - meter.closing_soc_mwh.shift()
    activity_fraction = (meter.imported_mwh / asset.import_mw + meter.exported_mwh / asset.export_mw) / QUARTER_HOURS
    flags = pd.DataFrame({
        "power_limit_exceeded": activity_fraction > 1. + EPSILON,
        "charge_limit_exceeded": (meter[["opening_soc_mwh", "closing_soc_mwh"]].min(axis=1) < -EPSILON)
        | (meter[["opening_soc_mwh", "closing_soc_mwh"]].max(axis=1) > asset.usable_mwh + EPSILON),
        "charge_balance_mismatch": charge_residual.abs() > soc_tolerance_mwh + EPSILON,
        "meter_handoff_mismatch": handoff_residual.abs() > soc_tolerance_mwh + EPSILON,
    }, index=meter.index)
    return flags, charge_residual, handoff_residual


def delivery_audit(plan_payload, prices_payload, fills_payload, meter_payload, *,
                   markets=("DA",), reserve_payload=None, soc_tolerance_mwh=SOC_TOLERANCE_MWH,
                   check_intraday_clearing=False):
    """Rebuild cash with exchange fills, metered energy and supplied reserve statements."""
    markets = tuple(markets)
    if "DA" not in markets or not set(markets).issubset(MARKETS) or len(set(markets)) != len(markets):
        raise ValueError("Declare DA once and select only supported energy markets")
    plan = json.loads(plan_payload)
    shadow = settled_plan(plan, prices_payload)
    delivery_date = pd.Timestamp(plan["delivery_date"]).date()
    if Market.DAY_AHEAD.duration(delivery_date) != pd.Timedelta(hours=QUARTER_HOURS):
        raise ValueError("The delivery audit requires quarter-hour settlement products")
    timeline = pd.DatetimeIndex(shadow.delivery_utc)
    if pd.Timestamp.now(tz="UTC") < timeline[-1] + pd.Timedelta(hours=QUARTER_HOURS):
        raise ValueError("A delivery audit needs a completed delivery day")
    asset = Battery(**plan["battery"])
    if not isfinite(soc_tolerance_mwh) or not 0 <= soc_tolerance_mwh < asset.usable_mwh:
        raise ValueError("The charge measurement tolerance must be nonnegative and below usable capacity")
    fee = float(plan["scheduled_import_fee_eur_mwh"])
    objective_costs = TradingCosts(**plan["costs"])
    if not isfinite(fee) or not 0 <= fee <= objective_costs.import_eur_mwh:
        raise ValueError("The scheduled import fee is missing or inconsistent with the plan costs")
    costs = replace(objective_costs, import_eur_mwh=objective_costs.import_eur_mwh - fee)
    intraday_fields = tuple(AUCTION_PRICE_COLUMNS[market] for market in markets
                            if check_intraday_clearing and market != "DA" and market in AUCTION_PRICE_COLUMNS)
    prices = read_intervals(prices_payload, timeline, (*PRICE_FIELDS, *intraday_fields), "Price records", allow_missing_prices=True)
    meter = read_intervals(meter_payload, timeline, METER_FIELDS, "Meter readings")
    if meter[["imported_mwh", "exported_mwh"]].lt(0.).any().any():
        raise ValueError("Meter import and export quantities must be nonnegative")
    positions, cash, levies, fees = market_fills(fills_payload, timeline, markets, prices, costs, delivery_date)
    reserve = (pd.DataFrame(0., index=timeline, columns=RESERVE_FIELDS) if reserve_payload is None else
               read_intervals(reserve_payload, timeline, RESERVE_FIELDS, "aFRR statements"))
    if reserve.afrr_penalties_eur.lt(0.).any():
        raise ValueError("Record reserve penalties as nonnegative charges")
    scheduled = positions.sum(axis=1).to_numpy()
    imported, exported = meter[["imported_mwh", "exported_mwh"]].to_numpy().T
    charges = pd.DataFrame(energy_settlement(imported, exported, scheduled,
                                            prices.imbalance_up.to_numpy(), prices.imbalance_down.to_numpy(), costs, fee,
                                            imbalance_adjustment_mwh=reserve.imbalance_adjustment_mwh.to_numpy()), index=timeline)
    wear = wear_charges(exported, np.full(len(timeline), QUARTER_HOURS), costs)
    operating_cost = charges[["grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"]].sum(axis=1) + wear
    net = cash.sum(axis=1) + charges.imbalance_eur + reserve.reserve_eur + reserve.activation_eur - reserve.afrr_penalties_eur - operating_cost
    flags, residual, handoff = battery_checks(meter, asset, soc_tolerance_mwh)
    planned = shadow.set_index("delivery_utc")
    da_plan = planned.exported_mwh - planned.imported_mwh
    intervals = pd.concat([meter.add_prefix("meter_"), positions.add_prefix("filled_mwh_"), cash.add_prefix("cash_"),
                           fees.add_prefix("fee_eur_"), levies.add_prefix("sale_tax_eur_"), reserve, charges, flags], axis=1)
    intervals = intervals.assign(planned_da_mwh=da_plan, planned_closing_soc_mwh=planned.soc_mwh,
                                 cleared_price_eur_mwh=prices.price_eur_mwh, shadow_net_eur=planned.shadow_net_eur,
                                 scheduled_mwh=scheduled, wear_eur=wear, operating_cost_eur=operating_cost,
                                 metered_net_eur=net, soc_balance_residual_mwh=residual, soc_handoff_residual_mwh=handoff)
    if not np.isfinite(intervals.select_dtypes(include="number").drop(columns="soc_handoff_residual_mwh")).all().all():
        raise ValueError("Metered cash or battery checks overflowed")
    count = flags.sum().astype(int).to_dict()
    opening_delta = float(meter.opening_soc_mwh.iat[0] - asset.initial_soc_mwh)
    closing_delta = float(meter.closing_soc_mwh.iat[-1] - plan["closing_soc_mwh"])
    inputs = {"plan": plan_payload, "prices": prices_payload, "fills": fills_payload, "meter": meter_payload}
    if reserve_payload is not None:
        inputs["reserve"] = reserve_payload
    return {
        "schema_version": 1, "kind": "owner_delivery_audit", "delivery_date": plan["delivery_date"],
        "status": "delivery_exceptions" if any(count.values()) else "interval_checks_passed",
        "interval_count": len(timeline), "energy_markets": list(markets), "afrr_statement_included": reserve_payload is not None,
        "soc_tolerance_mwh": soc_tolerance_mwh, "flag_counts": count, "flagged_intervals": int(flags.any(axis=1).sum()),
        "input_sha256": {name: sha256(payload).hexdigest() for name, payload in inputs.items()},
        "forecast_net_eur": plan["expected_net_eur"], "shadow_net_eur": float(planned.shadow_net_eur.sum()),
        "metered_net_eur": float(net.sum()), "difference_vs_shadow_eur": float((net - planned.shadow_net_eur).sum()),
        "energy_market_net_eur": cash.sum().to_dict(), "market_fees_eur": fees.sum().to_dict(), "sale_tax_eur": levies.sum().to_dict(),
        "afrr_capacity_eur": float(reserve.reserve_eur.sum()), "afrr_activation_eur": float(reserve.activation_eur.sum()),
        "afrr_penalties_eur": float(reserve.afrr_penalties_eur.sum()), "imbalance_eur": float(charges.imbalance_eur.sum()),
        "operating_cost_eur": float(operating_cost.sum()), "wear_eur": float(wear.sum()),
        "da_fill_difference_mwh": float((positions.DA - da_plan).abs().sum()),
        "absolute_imbalance_mwh": float(charges.deviation_mwh.abs().sum()),
        "opening_charge_difference_mwh": opening_delta, "closing_charge_difference_mwh": closing_delta,
        "intervals": json.loads(intervals.rename_axis("delivery_utc").reset_index().to_json(
            orient="records", date_format="iso", date_unit="ms", double_precision=15)),
    }
