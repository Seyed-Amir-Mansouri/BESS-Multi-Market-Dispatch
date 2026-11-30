import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.auction_timing_confidence import GATED, Match, blend_weights, match_quality, published_skill, target_checks
from experiments.auction_timing_fallback import CONTROL, PERIOD, choose_settlements
from experiments.auction_timing_dual_guard import choose as choose_guard
from experiments.auction_timing_error_boost import amplify_nearest as boost_error
from experiments.auction_timing_feedback import amplify_nearest, eligible_rows, shift_shape
from experiments.auction_timing_market_lag import lag_market_profiles
from experiments.auction_timing_neighborhood import neighbor_paths
from experiments.auction_timing_rank import reorder_curve
from experiments.auction_timing_risk_guard import cautious_weight
from experiments.auction_timing_scenarios import scenario_curves


class AuctionTimingConfidenceTest(unittest.TestCase):
    def test_distance_and_disagreement_reduce_analog_influence(self):
        profiles = np.array([[0., 25., 35., 20.], [6., 6., 50., 24.]])
        close = blend_weights(Match(.1, 15, np.full(4, 8.)), profiles, .25)
        far = blend_weights(Match(.8, 15, np.full(4, 8.)), profiles, .25)
        disagree = blend_weights(Match(.1, 15, np.full(4, 23.)), profiles, .25)
        self.assertGreater(close["match_weight"], far["match_weight"])
        self.assertGreater(close["consensus_weight"], disagree["consensus_weight"])
        np.testing.assert_array_less(disagree["period_weight"], close["period_weight"])

    def test_distance_gate_selects_high_weight_and_uses_fixed_fallback_if_no_match(self):
        paths = np.array([[0., 25., 35., 20.], [6., 6., 50., 24.]])
        close = Match(.2, 15, np.full(4, 8.))
        far = Match(.4, 15, np.full(4, 8.))
        self.assertEqual(blend_weights(close, paths, .25, cutoff=.39)[GATED], .45)
        self.assertEqual(blend_weights(far, paths, .25, cutoff=.39)[GATED], .10)
        self.assertEqual(blend_weights(None, paths, .25, cutoff=.39)[GATED], .25)

    def test_matching_excludes_unpublished_prices(self):
        day = pd.Timestamp("2026-04-15")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())).tz_convert("UTC")
        dates = pd.date_range("2026-03-16", day)
        shapes = pd.DataFrame(np.tile(np.arange(96.), (len(dates), 1)), index=dates)
        profiles = pd.DataFrame(5000., index=dates, columns=range(3))
        issued = pd.Series(pd.Timestamp("2026-03-10", tz="UTC"), index=dates)
        issued.loc[day - pd.Timedelta(days=1):] = gate
        initial = match_quality(day, np.arange(4), (shapes, issued, profiles))
        shapes.loc[day - pd.Timedelta(days=1):] = 100_000.
        actual = match_quality(day, np.arange(4), (shapes, issued, profiles))
        self.assertEqual(initial.distance, actual.distance)
        np.testing.assert_array_equal(initial.spread, actual.spread)

    def test_skill_fit_uses_only_earlier_deliveries_with_strict_issue_cutoff(self):
        day = pd.Timestamp("2026-04-15")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())).tz_convert("UTC")
        records = [{"date": day - pd.Timedelta(days=i), "issued": gate - pd.Timedelta(days=1),
                    "benefit": 50., "squared": 100.} for i in range(3, 18)]
        expected, _ = published_skill(day, records)
        excluded = [{"date": day - pd.Timedelta(days=2), "issued": gate, "benefit": -10_000., "squared": 100.},
                    {"date": day, "issued": gate - pd.Timedelta(days=1), "benefit": -10_000., "squared": 100.}]
        fit, allowed = published_skill(day, records + excluded)
        self.assertGreater(expected, .25)
        self.assertEqual(fit, expected)
        self.assertEqual(allowed, records)

    def test_acceptance_checks_profit_consistency_and_downside(self):
        metrics = {"gain_vs_fixed_fraction": .005, "positive_months_vs_fixed": 4, "worst_days_change_vs_fixed_eur": 0.}
        self.assertTrue(all(target_checks(metrics).values()))
        metrics["worst_days_change_vs_fixed_eur"] = -.01
        self.assertFalse(all(target_checks(metrics).values()))

    def test_fallback_matches_daily_settlements_without_changing_overnight_charge(self):
        dates = ["2026-03-05", "2026-03-06"]
        daily = pd.DataFrame({"date": dates * 3, "policy": [CONTROL] * 2 + [PERIOD] * 2 + [GATED] * 2,
                              "opening_soc_mwh": 20., "closing_soc_mwh": 20.,
                              "net_eur": [100, 100, 80, 120, 110, 105]})
        strength = pd.Series([.20, .30], index=dates)
        chosen = choose_settlements(daily, strength, .25)
        self.assertEqual(chosen["net_eur"].tolist(), [80, 105])
        daily.loc[5, "opening_soc_mwh"] = 25.
        with self.assertRaises(AssertionError):
            choose_settlements(daily, strength, .25)

    def test_local_matching_ignores_outcomes_that_missed_the_bid_cutoff(self):
        day = pd.Timestamp("2026-04-15")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())).tz_convert("UTC")
        dates = pd.date_range("2026-03-16", day)
        shapes = pd.DataFrame(np.tile(np.arange(96.), (len(dates), 1)), index=dates)
        columns = pd.MultiIndex.from_product([["net_demand", "solar_d1", "wind_d1"], range(6)])
        profiles = pd.DataFrame(5000., index=dates, columns=columns)
        issued = pd.Series(pd.Timestamp("2026-03-10", tz="UTC"), index=dates)
        issued.loc[day - pd.Timedelta(days=1):] = gate
        paths = np.array([[10., 20., 25., 10.], [12., 22., 14., 18.]])
        quarters = np.array([4, 25, 50, 80])
        seen, audit = neighbor_paths(day, quarters, paths, paths, (shapes, issued, profiles), ("local_neighbors",))
        shapes.loc[day - pd.Timedelta(days=1):] = 100_000.
        new, _ = neighbor_paths(day, quarters, paths, paths, (shapes, issued, profiles), ("local_neighbors",))
        self.assertLess(pd.Timestamp(audit["latest_issue_utc"]), gate)
        self.assertFalse(np.allclose(seen["local_neighbors"], paths))
        np.testing.assert_allclose(seen["local_neighbors"], new["local_neighbors"])

    def test_feedback_requires_verified_prior_results_and_preserves_level(self):
        day = pd.Timestamp("2026-04-15")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())).tz_convert("UTC")
        old = {"day": day - pd.Timedelta(days=2), "issued": gate - pd.Timedelta(minutes=1)}
        on_gate = {"day": old["day"], "issued": gate}
        self.assertEqual(eligible_rows(day, [old, on_gate]), [old])
        paths = np.array([[10., 20., 25., 10.], [12., 22., 14., 18.]])
        revised = shift_shape(paths, [0., 4., -3., 1.])
        self.assertEqual(np.median(revised.mean(axis=0)), np.median(paths.mean(axis=0)))
        np.testing.assert_allclose(revised[0] - revised[1], paths[0] - paths[1])

    def test_stronger_matching_gets_more_weight_with_adequate_sample_support(self):
        paths = np.array([[10., 20., 25., 10.], [12., 22., 14., 18.]])
        closest = paths + np.array([-.10, .20, -.10, 0.])
        for_match = Match(.2, 20., np.full(4, 8.))
        _, low_weight = amplify_nearest(paths, closest, paths, paths, 4., for_match)
        _, high_weight = amplify_nearest(paths, closest, paths, paths, 12., for_match)
        self.assertGreater(high_weight, low_weight)
        output, fallback = amplify_nearest(paths, paths, paths, paths, 8., for_match)
        self.assertIs(output["nearest_reliable"], paths)
        self.assertEqual(fallback, .25)

    def test_matched_scenarios_keep_count_and_closest_match_mean(self):
        rng = np.random.default_rng(42)
        day = pd.Timestamp("2026-04-15")
        dates = pd.date_range("2026-03-16", day)
        columns = pd.MultiIndex.from_product([["net_demand", "solar_d1", "wind_d1"], range(6)])
        profiles = pd.DataFrame(rng.normal(5000, 100, size=(len(dates), len(columns))), index=dates, columns=columns)
        prices = pd.DataFrame(rng.normal(50, 20, size=(len(dates), 96)), index=dates)
        issued = pd.Series(pd.Timestamp("2026-03-01", tz="UTC"), index=dates)
        issued.loc[day] = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
        quarters = np.arange(96)
        base = rng.normal(100, 25, size=(32, len(quarters)))
        history = prices, issued, profiles
        result, _ = scenario_curves(day, quarters, base, base, history)
        closest, _ = neighbor_paths(day, quarters, base, base, history, ("nearest_neighbors",))
        self.assertEqual(result["correlated_neighbors"].shape, base.shape)
        np.testing.assert_allclose(result["correlated_neighbors"].mean(axis=0), closest["nearest_neighbors"].mean(axis=0))

    def test_quality_weighted_error_correction_preserves_the_price_level(self):
        base = np.array([[10., 20., 25., 10.], [12., 22., 14., 18.]])
        closest = base + np.array([-.10, .20, -.10, 0.])
        feedback = base + np.array([0., 4., -3., 1.])
        revised, weight = boost_error(base, closest, base, feedback, 12., Match(.2, 20., np.full(4, 8.)))
        weighted = base + weight * (closest[0] - base[0]) / .40
        self.assertAlmostEqual(np.median(revised["reliable_error"].mean(axis=0)), np.median(weighted.mean(axis=0)))
        self.assertFalse(np.allclose(revised["reliable_error"], revised["reliable_stronger_error"]))

    def test_rank_reordering_retains_expected_prices_and_scenario_deviations(self):
        base = np.array([[10., 20., 25., 10.], [12., 22., 14., 18.]])
        revised = reorder_curve(base, np.array([3., 1., 4., 2.]))
        np.testing.assert_allclose(np.sort(revised.mean(axis=0)), np.sort(base.mean(axis=0)))
        np.testing.assert_allclose(revised[0] - revised[1], base[0] - base[1])
        self.assertFalse(np.allclose(revised, base))

    def test_downside_weight_increases_as_match_confidence_falls(self):
        self.assertAlmostEqual(cautious_weight(.25), .32)
        self.assertAlmostEqual(cautious_weight(.70), .08)
        self.assertGreater(cautious_weight(.35), cautious_weight(.45))

    def test_dual_guard_prioritizes_downside_when_both_decisions_trigger(self):
        dates = ["2026-03-05", "2026-03-06", "2026-03-07"]
        rank = pd.DataFrame({"net_eur": [80, 90, 100], "used_rank": [True, True, False],
                             "opening_soc_mwh": 20., "closing_soc_mwh": 20.}, index=pd.Index(dates, name="date"))
        risk = rank.assign(net_eur=[120, 110, 70])
        chosen = choose_guard(rank, risk, pd.Series([False, True, False], index=rank.index))
        self.assertEqual(chosen["net_eur"].tolist(), [80, 110, 70])

    def test_lagged_ida_feature_requires_publication_before_the_next_day_ahead_gate(self):
        delivery = pd.Timestamp("2026-03-16")
        next_day = delivery + pd.Timedelta(days=1)
        records = []
        for market in (Market.DAY_AHEAD, Market.IDA3):
            issue = (Market.DAY_AHEAD.auction_gate(delivery.date()) if market == Market.DAY_AHEAD
                     else Market.IDA3.auction_gate(delivery.date())) + pd.Timedelta(minutes=40)
            for number, period in market.eligible_periods(delivery.date()).items():
                records.append({"market": market.value, "duration_minutes": 15, "delivery_date": delivery,
                                "delivery_utc": period, "volume_report_issued_at": issue.isoformat(),
                                "status": "cleared", "price_eur_mwh": 20. + number})
        rows = pd.DataFrame(records)
        _, spread, _, _ = lag_market_profiles(rows)
        self.assertIn(next_day, spread.index)
        rows.loc[rows["market"].eq("IDA3"), "volume_report_issued_at"] = Market.DAY_AHEAD.auction_gate(next_day.date()).isoformat()
        _, late_spread, _, _ = lag_market_profiles(rows)
        self.assertNotIn(next_day, late_spread.index)
