import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market


class AuctionExecutionAuditTest(unittest.TestCase):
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
