import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_scenario_paths import JointAuctionHistory, gate_signals
from experiments.ida2_joint_settlement_paths import LATER, ROOT, SETTLEMENT, sample_settlement


class IDA2JointSettlementPathTests(unittest.TestCase):
    def test_draw_pairs_settlement_with_auction_day_and_ignores_unpublished_labels(self):
        decision = pd.Timestamp("2026-03-01")
        gate = pd.Timestamp("2026-02-28T20:45:00Z")
        dates = pd.date_range("2026-02-01", "2026-03-05")
        size = len(dates)
        ranks = np.linspace(.1, .9, size)
        published = pd.Series(dates.tz_localize("UTC") + pd.Timedelta(days=1))
        published.iloc[15] = gate
        rows = pd.DataFrame({"gate": [gate], "da_price": [35.]}, index=pd.DatetimeIndex(["2026-03-01T22:45:00Z"]))
        stage = rows, np.array([[0., 50., 100.]]), (np.ones((1, 2)), None, None)
        history = JointAuctionHistory(pd.DatetimeIndex(published), np.broadcast_to(gate_signals(stage), (size, 7)),
                                      {market: np.broadcast_to(ranks[:, None], (size, 96)) for market in (ROOT, LATER)},
                                      {market: np.ones((size, 96, 2)) for market in (ROOT, LATER)})
        columns = pd.MultiIndex.from_product([SETTLEMENT, [95]])
        spread = pd.DataFrame(np.column_stack((np.arange(size), 2. * np.arange(size))), index=dates, columns=columns)
        point = np.array([[30.]]), np.array([[40.]])
        draws, (up, down), used = sample_settlement(decision, stage, stage, dates, history, spread, [95], point)
        picked = dates.get_indexer(used)
        np.testing.assert_allclose(draws[ROOT].prices[:, 0], np.interp(ranks[picked], [.1, .5, .9], [0., 50., 100.]))
        np.testing.assert_allclose(up[:, 0], 30. + picked - np.median(picked))
        np.testing.assert_allclose(down[:, 0], 40. + 2. * (picked - np.median(picked)))
        self.assertNotIn(dates[15], used)
        self.assertLess(used.max(), pd.Timestamp("2026-02-22"))
        spread.loc["2026-02-22":] = 100_000.
        _, updated, after = sample_settlement(decision, stage, stage, dates, history, spread, [95], point)
        pd.testing.assert_index_equal(used, after)
        np.testing.assert_array_equal(updated, (up, down))


if __name__ == "__main__":
    unittest.main()
