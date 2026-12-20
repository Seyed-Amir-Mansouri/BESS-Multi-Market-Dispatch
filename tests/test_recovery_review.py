from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest import TestCase

import numpy as np

from experiments import recovery_review as gate
from experiments import recovery_safeguards as study


class OperatorReview(TestCase):
    def setUp(self):
        slot = datetime(2026, 2, 1, 21, 45, tzinfo=timezone.utc)
        now = slot-timedelta(seconds=2)
        window = gate.repair.Window(17., 20., np.zeros(5))
        self.snapshot = gate.Snapshot("a", slot, now, now, now, True, True, True, window)
        self.args = dict(as_of=now, asset="a", delivery=slot, max_age=timedelta(seconds=5), budget=.10)

    def test_bad_evidence_does_not_generate_dispatch(self):
        now = self.args["as_of"]
        for params in ({"asset": "b"}, {"delivery": now}, {"position_receipt": now+timedelta(seconds=1)},
                       {"position_receipt": None}, {"meter_at": now-timedelta(seconds=10)},
                       {"meter_receipt": now-timedelta(seconds=1)}, {"meter_receipt": now+timedelta(seconds=1)},
                       {"meter_at": now.replace(tzinfo=None)}, {"final_position": False},
                       {"obligations_clear": False}, {"correction_permitted": False},
                       {"window": gate.repair.Window(17., 20., np.zeros(4))},
                       {"window": gate.repair.Window(np.nan, 20., np.zeros(5))},
                       {"window": gate.repair.Window(0., 40., np.zeros(5))}):
            choice = gate.review(replace(self.snapshot, **params), **self.args)
            self.assertEqual(choice.status, "hold", params)
            self.assertIsNone(choice.mwh)
            self.assertTrue(choice.reason)

    def test_late_fallback_vs_missed_slot(self):
        for elapsed, status in [(.2, "fallback"), (2., "hold"), (-1., "hold"), (.05, "review")]:
            choice = gate.review(self.snapshot, **self.args, clock=iter([10., 10.+elapsed]).__next__)
            self.assertEqual(choice.status, status)
        change = replace(self.snapshot, meter_at=self.args["as_of"]-timedelta(seconds=4.99))
        self.assertEqual(gate.review(change, **self.args, clock=iter([0., .05]).__next__).status, "hold")

    def test_failed_or_unsafe_planner_cannot_change_backup(self):
        def mutate(w):
            w.schedule[0] = 4.
            return 5.
        for policy in (study.unavailable, mutate, lambda _: float("nan"), lambda _: -6., lambda _: 2.):
            choice = gate.review(self.snapshot, **self.args, policy=policy)
            self.assertEqual(choice.status, "fallback")
            self.assertAlmostEqual(choice.mwh, 0.)
            self.assertEqual(self.snapshot.window.schedule[0], 0.)

    def test_known_safe_recovery_can_survive_an_interruption(self):
        for state, count in zip(study.FAULTS, (0, 5, 4), strict=True):
            steps, audit = study.closing(self.snapshot.window, self.snapshot.delivery, state)
            self.assertAlmostEqual(steps.sum(), -3./.95)
            self.assertEqual(audit["fallbacks"], count)
            self.assertLess(audit["error_mwh"], 1e-6)

    def test_reserved_dates_have_no_outcomes_or_candidates(self):
        df = study.blank_register()
        self.assertEqual(len(df), 91)
        self.assertEqual((df.date.min(), df.date.max()), ("2027-12-01", "2028-02-29"))
        self.assertEqual(set(df.state), {"unobserved"})
        self.assertTrue((df.candidate == "").all())


class StandingOffers(TestCase):
    def test_future_standing_offer_counts_even_when_later_edit_is_zero(self):
        from experiments.recovery_pending import check_tail
        from tests.test_recovery_reference import sample
        tape = sample()
        tape["endpoints"][:] = 4.
        blank = np.zeros(96)
        z = np.zeros((96, 2), dtype=int)
        ledger = dict(manual_initial=z.copy(), manual_bid=z.copy(), manual_calls=z,
                      cap_win=z, da=blank, ida2=blank, ida3=blank, ida3_bid=blank)
        ledger["manual_bid"][5, 0] = 10
        self.assertEqual(check_tail(tape, ledger), 96)
        ledger["manual_initial"][8, 0] = 10
        with self.assertRaisesRegex(ValueError, "exhaust"):
            check_tail(tape, ledger)

    def test_unanswered_offer_cannot_release_power_during_ramp(self):
        from experiments.recovery_pending import check_tail
        from tests.test_recovery_reference import sample
        tape = sample()
        blank = np.zeros(96)
        z = np.zeros((96, 2), dtype=int)
        ledger = dict(manual_initial=z.copy(), manual_bid=z, manual_calls=z,
                      cap_win=z.copy(), da=blank, ida2=blank, ida3=blank, ida3_bid=blank)
        ledger["manual_initial"][6, 0] = 1
        ledger["cap_win"][7, 1] = 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_tail(tape, ledger)

    def test_unchanged_initial_offers_obey_same_meter(self):
        from experiments.recovery_pending import frozen_offers, check_tail
        from tests.test_recovery_coord import simulate
        from tests.test_recovery_reference import sample
        tape = sample()
        row, ledger = simulate(tape)
        check_tail(tape, ledger)
        retained = frozen_offers(tape, ledger, row)
        self.assertEqual(retained.capacity, row.capacity)
        self.assertEqual(retained.da_cash, row.da_cash)
        self.assertEqual(retained.ida3_cash, row.ida3_cash)
        self.assertTrue(np.isfinite(retained.net_eur))
