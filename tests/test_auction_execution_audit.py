import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import auction_profit_breakdown, verify_auction_execution
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market


class AuctionExecutionAuditTest(unittest.TestCase):
    def test_profit_breakdown_uses_physical_charge_change_and_net_cash(self):
        schedule = pd.DataFrame({"exported_mwh": [1., 0.], "imported_mwh": [0., 1.]})
        result = pd.DataFrame({"delivery_utc": pd.date_range("2026-08-01", periods=2, freq="15min", tz="UTC"),
                               "da_trade_eur": [20., -10.], "da_revenue_tax_eur": [2., 0.],
                               "imbalance_eur": [3., -4.], "final_import_fee_eur": [.2, .4],
                               "grid_charge_eur": [1., 1.], "energy_tax_eur": [.1, .3], "wear_eur": [2., 0.],
                               "ida1_bid_mw": [-1., 1.], "ida1_limit_eur_mwh": [18., 12.],
                               "ida1_price_eur_mwh": [16., 12.], "deviation_mwh": [.1, -.2]})
        for market in AUCTIONS:
            for field in ("filled_mwh", "trade_eur", "fee_eur", "revenue_tax_eur"):
                result[f"{market.lower()}_{field}"] = 0.
        result["ida1_filled_mwh"] = [-.25, .25]
        result["ida1_trade_eur"] = [-4., 3.]
        result["ida1_fee_eur"] = [.1, .1]
        result["ida1_revenue_tax_eur"] = [0., .2]
        result["net_eur"] = [13.6, -13.]
        battery = Battery()
        ledger = auction_profit_breakdown(schedule, result, battery)
        np.testing.assert_allclose(ledger["net_eur"], result["net_eur"])
        np.testing.assert_allclose(ledger["ida1_charge_change_mwh"], [.25 / battery.discharge_efficiency,
                                                                      -.25 * battery.charge_efficiency])

    def test_rejected_bids_still_require_volume_and_publication_checks(self):
        day = pd.Timestamp("2026-08-01")
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        schedule = pd.DataFrame({"delivery_utc": timeline, "exported_mwh": 0., "imported_mwh": 0., "price_eur_mwh": 30.})
        result = schedule.assign(scheduled_mwh=0., da_trade_eur=0., deviation_mwh=0.)
        stages = {}
        for market in AUCTIONS:
            tag = market.lower()
            gate = pd.Timestamp(market.auction_gate(day.date()))
            idx = pd.DatetimeIndex(list(market.eligible_periods(day.date()).values()))
            rows = pd.DataFrame({"gate": gate, "ida_status": "cleared", "ida_price": 30., "ida_buy_volume": 100.,
                                 "ida_sell_volume": 100., "ida_published_at": gate + pd.Timedelta(minutes=20)}, index=idx)
            stages[market] = {day: (rows, np.full((len(idx), 9), 50.), (np.full((len(idx), 2), 100.), None, None))}
            for field in ("bid_mw", "filled_mwh", "trade_eur", "fee_eur", "revenue_tax_eur"):
                result[f"{tag}_{field}"] = 0.
            result[f"{tag}_limit_eur_mwh"] = np.nan
        study = SimpleNamespace(stages=stages, costs=TradingCosts(), auction=AuctionAssumptions(), solver=make_solver("highs"))
        battery = Battery()
        result.loc[0, ["ida1_bid_mw", "ida1_limit_eur_mwh"]] = [2., 45.]
        with self.assertRaisesRegex(ValueError, "shared volume cap"):
            verify_auction_execution(study, day, schedule, result, battery, {})
        result.loc[0, "ida1_bid_mw"] = 1.
        result.loc[1, ["ida2_bid_mw", "ida2_limit_eur_mwh"]] = [1., 45.]
        with patch("bess_optimizer.auction_execution_audit.verify_dispatch"):
            verified = verify_auction_execution(study, day, schedule, result, battery, {})
        self.assertEqual(verified, {"ida1_submitted_quarters": 1, "ida2_submitted_quarters": 1, "ida3_submitted_quarters": 0})
        stages[Market.IDA1][day][0]["ida_published_at"] = pd.NaT
        with self.assertRaisesRegex(ValueError, "unverified market position"):
            verify_auction_execution(study, day, schedule, result, battery, {})
