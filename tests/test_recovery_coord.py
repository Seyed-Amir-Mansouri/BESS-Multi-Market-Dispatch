from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import recovery_coord_plan as policy
from experiments import recovery_coord_replay as engine
from experiments import recovery_coord_verify as audit
from experiments.recovery_coord_inputs import labels


def example():
    return dict(date="2025-11-01", endpoints=np.array([20., 20.]), da_price=np.full(96, 42.),
                da_paths=np.full((32, 96), 42.), signed=np.zeros(96), da_known="2025-10-31 13:15:00+00:00",
                status="awarded", duty=np.full((96, 2), .1), close_mark=np.tile([22., 62.], (5, 1)),
                cap_forecast=np.broadcast_to(np.linspace(1., 9., 9), (96, 2, 9)).copy(),
                boundaries=np.arange(193), quotes=np.full(192, 7.), offered=np.full(192, 200.),
                procurement=np.full((96, 2), 80.), energy=np.tile([100., -50.], (96, 1)),
                activation=np.tile([.3, .25], (96, 1)), imbalance=np.tile([70., 45.], (96, 1)),
                mf_rate=np.full((96, 2), 130.), mf_depth=np.full((96, 2), 6), mf_volume=np.full((96, 2), 20),
                **{f"ida{number}_{key}": value for number, start, stamp in
                   [(2, 0, "2025-10-31 21:15:00+00:00"), (3, 48, "2025-11-01 09:30:00+00:00")]
                   for key, value in dict(enabled=True, known=stamp, liquidity=np.full((96-start, 2), 400.),
                                          paths=np.full((32, 96-start), 120.), quantiles=np.full((96-start, 9), 100.),
                                          price=np.full(96-start, 120.), depth=np.full((96-start, 2), 250.),
                                          premium=np.array([10., 10.])).items()})


def simulate(tape, scenario="base"):
    prepared = tape["signed"], np.zeros((96, 2)), {"da_seconds": .01}
    row, led = engine.replay(tape, prepared, scenario)
    row = pd.Series(row)
    audit.check_day(tape, led, row)
    return row, led


class CoordinationChecks(TestCase):
    def test_signed_fallback_and_invalid_telemetry(self):
        tape = example()
        selected, offers, data = engine.day_ahead(tape, None, revised=True)
        self.assertIn("signed fallback", data["da_status"])
        np.testing.assert_array_equal(selected, tape["signed"])
        self.assertFalse(offers.any())
        tape["signed"][2] = 7.
        with self.assertRaises(ValueError):
            engine.day_ahead(tape, None)

    def test_auction_input_failure_freezes_new_commitments(self):
        tape = example()
        tape["close_mark"][1, 0] = np.nan
        tape["ida2_paths"][0, 0] = np.nan
        row, x = simulate(tape)
        self.assertEqual(row.capacity_status, "invalid, held")
        self.assertFalse(x["cap_bid"].any())
        self.assertEqual(row.ida2_status, "invalid, held")
        self.assertFalse(x["ida2_bid"].any())

    def test_revised_priority_uses_preauction_signal_and_distributes_mw(self):
        tape = example()
        parameters = (tape["signed"], tape["endpoints"], tape["cap_forecast"], tape["duty"], tape["da_price"])
        base, prices = policy.capacity(*parameters)
        earlier = np.full((96, 2), 5.)
        earlier[40, 0] = 12.
        revised, quotes = policy.capacity(*parameters, earlier=earlier)
        np.testing.assert_array_equal(prices, quotes)
        self.assertFalse(base[40].any())
        self.assertEqual(revised[40, 0], 5)
        self.assertGreater((revised > 0).sum(), (base > 0).sum())

    def test_all_calls_safe_while_independent_cap_bids_are_pending(self):
        tape = example()
        _, led = simulate(tape)
        offers = led["cap_bid"]
        self.assertTrue(offers.any())
        self.assertLessEqual(offers.sum(axis=1).max(), 20)
        held = offers.copy()
        held[50, 0] += 2
        with self.assertRaises(ValueError):
            policy.free(tape["signed"], tape["endpoints"], held)

    def test_delivery_tape_cannot_change_earlier_bids(self):
        tape = example()
        _, first = simulate(tape)
        tape["imbalance"] *= -5.
        tape["energy"] *= -2.
        tape["quotes"] *= .05
        tape["mf_rate"] *= -1.
        tape["ida3_price"][:] = -15.
        _, revised = simulate(tape)
        np.testing.assert_array_equal(first["cap_bid"], revised["cap_bid"])
        np.testing.assert_array_equal(first["cap_quote"], revised["cap_quote"])
        self.assertFalse(np.array_equal(first["cap_win"], revised["cap_win"]))
        prior = revised
        tape["ida3_price"][:] = 500.
        _, new = simulate(tape)
        for key in ("ida2_bid", "ida3_bid", "manual_initial"):
            np.testing.assert_array_equal(prior[key], new[key])
        np.testing.assert_array_equal(prior["manual_bid"][:43], new["manual_bid"][:43])

    def test_stale_confirmations_and_partial_depth(self):
        tape = example()
        tape["quotes"] *= .05
        r, led = simulate(tape)
        self.assertTrue(r.manual_ready)
        self.assertTrue(led["ida2"].any())
        self.assertLess(4*abs(led["ida2"]).sum(), abs(led["ida2_bid"]).sum())
        tape["ida2_known"] = "NaT"
        r, stale = simulate(tape)
        self.assertFalse(stale["ida3_bid"].any())
        self.assertFalse(stale["manual_bid"].any())
        self.assertFalse(r.manual_ready)
        tape["da_known"] = "NaT"
        tape["status"] = "position unconfirmed"
        _, none = simulate(tape)
        for key in ("cap_bid", "manual_bid", "ida2_bid", "ida3_bid"):
            self.assertFalse(none[key].any())

    def test_missing_and_late_manual_receipts_cannot_free_energy(self):
        issued = np.zeros((96, 2), dtype=int)
        issued[2:4] = 4
        wins = np.zeros_like(issued)
        wins[2] = 1
        board = np.full_like(issued, 10), np.full_like(issued, 8)
        np.testing.assert_array_equal(policy.nomination(board, 4, issued, wins, 2), [3, 3])
        np.testing.assert_array_equal(policy.nomination(board, 4, issued, wins, 3), [0, 0])
        with self.assertRaises(ValueError):
            policy.nomination(board, 4, issued, wins, 1)

    def test_accounting_tampering_is_detected(self):
        tape = example()
        row, led = simulate(tape)
        for key in ("capacity", "imported", "ptr", "energy_cash", "da_cash", "costs", "imbalance_cash"):
            bad = led[key].copy()
            bad[0] += 1.
            with self.assertRaises(ValueError):
                audit.check_day(tape, {**led, key: bad}, row)

    def test_independent_activation_cannot_rely_on_cancellation(self):
        offers = np.zeros((96, 2))
        offers[:5] = [10., 10.]
        with self.assertRaises(ValueError):
            policy.free(np.zeros(96), (10., 10.), offers)
        with self.assertRaises(ValueError):
            audit.upper_path(np.zeros(96), 10., 10., offers, np.zeros_like(offers))
        offers[:] = 0.
        offers[91] = [1., 0.]
        with self.assertRaises(ValueError):
            policy.free(np.zeros(96), (10., 10.), offers)

    def test_scheduled_ramp_shoulder_must_be_clear(self):
        offers = np.zeros((96, 2))
        assigned = offers.copy()
        offers[44] = [2., 2.]
        assigned[45] = [3., 0.]
        with self.assertRaises(ValueError):
            engine.verify_combined(np.zeros(96), (20., 20.), offers, assigned)
        with self.assertRaises(ValueError):
            audit.upper_path(np.zeros(96), 20., 20., offers, assigned)

    def test_risk_reference_stays_within_the_signed_budget(self):
        paths = np.full((32, 96), 50.)
        paths[:3, 2] = 200.
        change = np.zeros(96)
        change[2] = -1.
        expected = -(3*200.+.2*50.)/3.2-.0407
        self.assertAlmostEqual(policy.downside(paths, change, np.zeros(96)), expected)
        with self.assertRaises(ValueError):
            policy.trajectory(np.full(96, 5.1), (20., 20.))

    def test_unavailable_future_dates_are_rejected(self):
        days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-11-01", periods=145)]
        days += [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-05-01", periods=109)]
        with patch("experiments.recovery_coord_inputs.cohort.receipts",
                   return_value={"portfolio-report-v1": {"dates": days}}), patch(
                "experiments.recovery_coord_inputs.cohort.verify_development", return_value=days):
            self.assertEqual(len(labels("design")), 145)
            self.assertEqual(len(labels("rolling")), 109)
            with self.assertRaises(ValueError):
                labels("prospective")
        # A digest mismatch must be caught before a dated input can be opened.
        from experiments.recovery_cohort import protocol, verify_development
        with self.assertRaises(ValueError):
            verify_development(days, protocol()["development"])
