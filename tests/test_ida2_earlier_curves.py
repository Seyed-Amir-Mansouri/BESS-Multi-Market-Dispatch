from datetime import date
import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.ida2_curve_replay import FEATURES, curve_hooks, fit
from experiments.ida2_earlier_curves import curve_features, curve_issue
from experiments.ida2_value_attribution import gain_range


DAY = date(2026, 3, 10)


def earlier_curve(issue):
    header = f"OMIE - Mercado de electricidad;Fecha Emisión :09/03/2026 - {issue};;Mercado IDA 1 - 10/03/2026;;"
    rows = [header, "", "column names"]
    for i in range(96):
        period = f"H{i // 4 + 1}Q{i % 4 + 1}"
        rows.extend(f"{period};10/03/2026;{area};;{side};{power};{price};O;S;" for area, side, power, price in (
            ("ES", "C", 60, 61), ("ES", "V", 20, 59), ("PT", "V", 600, 59), ("MI", "V", 500, 60),
        ))
    return "\n".join(rows).encode("latin-1")


class Ida2EarlierCurveTests(unittest.TestCase):
    def test_curve_uses_only_spanish_offers_when_separated(self):
        timeline = pd.DatetimeIndex(Market.IDA1.eligible_periods(DAY).values())
        cleared = pd.DataFrame({"delivery_utc": timeline, "volume_report_issued_at": "2026-03-09T15:40:00+01:00",
                                "price_eur_mwh": 60., "status": "cleared"})
        measured = curve_features(earlier_curve("15:40"), DAY, cleared)
        self.assertAlmostEqual(measured["asymmetry_2"].iat[0], (60. - 20.) / 100.)
        self.assertAlmostEqual(measured["depth_2"].iat[0], np.log1p(80. / 20.))
        self.assertAlmostEqual(measured["pressure"].iat[0], 8. * 40. / 120.)
        self.assertEqual(curve_issue(earlier_curve("15:40"), DAY), pd.Timestamp("2026-03-09T14:40Z"))
        for issue in ("14:59", "21:55", "22:00"):
            self.assertIsNone(curve_features(earlier_curve(issue), DAY, cleared))
        cleared["volume_report_issued_at"] = "2026-03-09T22:02:00+01:00"
        self.assertIsNone(curve_features(earlier_curve("15:40"), DAY, cleared))


    def test_curve_move_respects_ida2_evening_and_does_not_change_ida3(self):
        timeline = pd.DatetimeIndex(Market.IDA2.eligible_periods(DAY).values())
        rows = pd.DataFrame({"ida1_known_spread": 2.}, index=timeline)
        curves = pd.DataFrame(1., index=timeline, columns=FEATURES)
        model = {"coefficients": {"price_only": [3.] + [0.] * 8, "curve": [3.] + [0.] * 17}}
        stage = rows, None, True
        paths = curve_hooks("curve_evening", stage, curves, model)["auction_scenario_policy"]
        quantiles = np.full((96, 9), 60.)
        issued = np.vstack([np.full(96, 58.), np.full(96, 62.)])
        params = timeline, np.zeros(96), np.full(96, 56.), quantiles, None, issued
        prediction = paths(Market.IDA2, *params)
        np.testing.assert_array_equal(prediction[0, :80], 60.)
        np.testing.assert_array_equal(prediction[0, 80:], 63.)
        np.testing.assert_array_equal(paths(Market.IDA3, *params), issued)


    def test_ridge_waits_for_earlier_delivery_and_clearing_timestamp(self):
        dates = pd.date_range("2026-03-01", "2026-03-14")
        timeline = [Market.IDA2.eligible_periods(day.date())[1] for day in dates]
        examples = pd.DataFrame({"date": dates, "delivery_utc": timeline, "outcome_issue": pd.to_datetime(timeline, utc=True),
                                "current_bid_mw": 0., "day_ahead_eur_mwh": 67., "ida1_known_spread": 3.,
                                "q10_eur_mwh": 65., "q50_eur_mwh": 71., "q90_eur_mwh": 80., "price_eur_mwh": 72.,
                                **dict.fromkeys(FEATURES, 1.)})
        as_of = dates[-1]
        examples.loc[11:12, "outcome_issue"] = pd.Timestamp(Market.IDA2.auction_gate(as_of.date())).tz_convert("UTC")
        self.assertIsNone(fit(examples, as_of))
        examples.loc[11, "outcome_issue"] -= pd.Timedelta(minutes=1)
        self.assertEqual(fit(examples, as_of)["days"], 12)


    def test_hindsight_increments_subtract_opposing_endpoints(self):
        self.assertEqual(gain_range([325., 330.], [170., 200.]), [125., 160.])
        self.assertEqual(gain_range([190., 201.], [170., 200.], nested=True), [0., 31.])
