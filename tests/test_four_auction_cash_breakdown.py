import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.four_auction_cash_breakdown import compare_cases, trade_totals


class FourAuctionCashBreakdownTests(unittest.TestCase):
    def test_negative_prices_keep_purchases_and_sales_on_the_correct_side(self):
        # The first purchase earns cash and the first sale costs cash.
        trades = np.array([-.5, 1., -.25, .5])
        cash = np.array([5., -15., -8., 20.])
        totals = trade_totals(trades, cash, fee=.25, tax=.75)
        self.assertEqual(totals["bought_kwh"], 750.)
        self.assertEqual(totals["sold_kwh"], 1500.)
        self.assertEqual(totals["purchase_cost_eur"], 3.)
        self.assertEqual(totals["sales_eur"], 5.)
        self.assertEqual(totals["net_trading_cash_eur"], 1.)

    def test_comparison_reconciles_matching_days_and_rejects_an_earlier_market_change(self):
        date = "2026-05-01"
        original = pd.DataFrame({"date": date, "market": ["DA", "IDA1", "IDA2", "IDA3"],
                                 "net_trading_cash_eur": [80., 10., -4., 25.]})
        without = original.copy()
        without["net_trading_cash_eur"] = [80., 10., 0., 10.]
        before = pd.DataFrame({"date": [date], "net_profit_eur": [100.]})
        after = pd.DataFrame({"date": [date], "net_profit_eur": [90.]})
        control = pd.DataFrame({"net_eur": [100.]}, index=[date])
        result = compare_cases(original, before, without, after, control)
        self.assertEqual(result.at[date, "value_of_ida2_eur"], 10.)
        without.loc[0, "net_trading_cash_eur"] = 81.
        with self.assertRaises(AssertionError):
            compare_cases(original, before, without, after, control)

    def test_removing_first_auction_can_change_the_two_later_auctions(self):
        date = "2026-05-01"
        original = pd.DataFrame({"date": date, "market": ["DA", "IDA1", "IDA2", "IDA3"],
                                 "net_trading_cash_eur": [80., 10., -4., 25.]})
        without = original.assign(net_trading_cash_eur=[80., 0., 5., 20.])
        before = pd.DataFrame({"date": [date], "net_profit_eur": [105.]})
        after = pd.DataFrame({"date": [date], "net_profit_eur": [97.]})
        control = pd.DataFrame({"net_eur": [105.]}, index=[date])
        self.assertEqual(compare_cases(original, before, without, after, control, Market.IDA1).iat[0, 2], 8.)
        with self.assertRaises(AssertionError):
            compare_cases(original, before, without.assign(net_trading_cash_eur=[80., 10., 5., 0.]),
                          after, control, Market.IDA3)


if __name__ == "__main__":
    unittest.main()
