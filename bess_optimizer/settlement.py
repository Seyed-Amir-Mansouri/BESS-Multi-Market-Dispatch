"""Meter-based charges and scheduled import fees used in trading replay."""

import numpy as np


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
