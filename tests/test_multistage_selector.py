from datetime import date, timedelta
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from bess_optimizer.market import Market, afrr_capacity_times
from experiments import multistage_selector as selector


class SelectorTests(TestCase):
    def setUp(self):
        self.tape = dict(endpoints=np.array([20., 20.]), signed=np.zeros(96), da_median=np.full(96, 50.),
                         da_paths=np.full((32, 96), 50.), pre_capacity=np.ones((96, 2)), duty=np.zeros((96, 2)))
        self.x = selector.pre_auction(self.tape)
        self.zero = np.zeros((96, 2))

    def test_outcome_tape_cannot_reach_selector(self):
        class Guarded(dict):
            def __getitem__(self, key):
                if key not in self.keys():
                    raise AssertionError(f"Outcome access: {key}")
                return super().__getitem__(key)
        fields = selector.pre_auction(Guarded(self.tape))
        self.assertFalse(hasattr(fields, "activation"))
        self.assertFalse(hasattr(fields, "da_price"))
        self.assertFalse(hasattr(fields, "cap_forecast"))

    def test_rate_has_calendar_denominator_and_excludes_future(self):
        day = date(2026, 2, 1)
        history = {}
        for lag in (30, 29, 2, 1, 0, -1):
            d = day - timedelta(days=lag)
            history[d.isoformat()] = Market.DAY_AHEAD.auction_gate(d)+timedelta(minutes=30)
        early = day - timedelta(days=3)
        late = day - timedelta(days=4)
        history[early.isoformat()] = Market.DAY_AHEAD.auction_gate(early)
        history[late.isoformat()] = afrr_capacity_times(late)[0]
        self.assertAlmostEqual(selector.timely_rate(day, history), 2./28)

    def test_no_double_counting_the_same_flexibility(self):
        # 20 MWh room in either direction at 0.25/0.95 MWh per MW.
        # 76 MW-quarters apiece with a 50 percent award haircut.
        self.assertAlmostEqual(selector.service_value(self.x, self.x.baseline), 76.)
        decision = selector.choose(self.x, (self.x.baseline, self.zero, {}), 1.)
        self.assertFalse(decision["use_adjustment"])
        self.assertEqual(decision["incremental_credit_eur"], 0.)

    def test_no_positive_activation_credit(self):
        self.tape["duty"][:] = .4
        self.assertLess(selector.service_value(self.x, self.x.baseline), 76.)

    def test_expired_decision_returns_signed_baseline(self):
        with patch.object(selector.policy, "plan", return_value=(self.x.baseline, self.zero, {"da_status": "optimal"})), \
                patch.object(selector, "choose", return_value={"use_adjustment": True}), \
                patch.object(selector, "perf_counter", side_effect=[0., 3.01, 3.02]):
            prepared, choice = selector.decide(self.x, 1., None)
        self.assertFalse(choice["use_adjustment"])
        self.assertEqual(prepared[2]["da_status"], "deadline")
        np.testing.assert_array_equal(prepared[0], self.x.baseline)
        np.testing.assert_array_equal(prepared[1], self.zero)

    def test_no_evidence_no_adjustment(self):
        with patch.object(selector.policy, "plan", side_effect=AssertionError):
            prepared, choice = selector.decide(self.x, 0., None)
        self.assertFalse(choice["use_adjustment"])
        self.assertEqual(prepared[2]["da_status"], "no prior confirmations")
