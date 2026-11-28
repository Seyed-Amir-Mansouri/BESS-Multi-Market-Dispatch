"""Meter-based charges and scheduled import fees used in trading replay."""

from math import isfinite

import numpy as np


def export_levy(prices, fraction):
    """Tax only positive unit prices on qualifying sales in the revenue sensitivity."""
    if not isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError("The revenue tax fraction must be between zero and one")
    return fraction * np.maximum(prices, 0.)


def high_power_export(exported_mwh, hours, costs):
    if costs.high_power_wear_eur_mwh == 0:
        return np.zeros_like(exported_mwh, dtype=float)
    if hours is None or not np.isfinite(hours).all() or np.any(np.asarray(hours) <= 0):
        raise ValueError("Power-dependent wear requires positive metered interval durations")
    return np.maximum(0., exported_mwh - costs.high_power_wear_mw * np.asarray(hours))


def wear_charges(exported_mwh, hours, costs):
    return (exported_mwh * costs.wear_eur_mwh_discharged
            + costs.high_power_wear_eur_mwh * high_power_export(exported_mwh, hours, costs))


def metered_charges(imported_mwh, exported_mwh, costs):
    return {
        "grid_charge_eur": imported_mwh * costs.import_eur_mwh + exported_mwh * costs.export_eur_mwh,
        "energy_tax_eur": imported_mwh * costs.import_tax_eur_mwh + exported_mwh * costs.export_tax_eur_mwh,
    }


def energy_settlement(imported_mwh, exported_mwh, scheduled_mwh, imbalance_up, imbalance_down,
                      costs, final_import_fee_eur_mwh, *, imbalance_adjustment_mwh=0):
    deviation = exported_mwh - imported_mwh - scheduled_mwh - imbalance_adjustment_mwh
    deviation[np.abs(deviation) < 1e-8] = 0
    price = np.where(deviation > 0, imbalance_up, imbalance_down)
    if not np.isfinite(price[deviation != 0]).all():
        raise ValueError("Missing imbalance price for a nonzero metered deviation")
    return {
        "deviation_mwh": deviation,
        "imbalance_eur": deviation * np.where(deviation != 0, price, 0),
        "final_import_fee_eur": np.maximum(-scheduled_mwh, 0) * final_import_fee_eur_mwh,
        **metered_charges(imported_mwh, exported_mwh, costs),
    }
