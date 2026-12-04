import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.market import Market
from bess_optimizer.pilot.__main__ import main
from bess_optimizer.pilot.delivery import MARKETS, delivery_audit


def csv_bytes(frame):
    return frame.to_csv(index=False).encode()


class OwnerDeliveryAuditTest(unittest.TestCase):
    def setUp(self):
        date = pd.Timestamp("2026-10-25").date()
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(date))
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(date))
        snapshot = gate - pd.Timedelta(hours=1)
        planned = pd.DataFrame({"delivery_utc": timeline, "forecast_received_utc": snapshot.isoformat(),
                                "price_eur_mwh": 30., "imported_mwh": 0., "exported_mwh": 0., "soc_mwh": 2.,
                                "expected_net_eur": 0.})
        planned["delivery_utc"] = planned.delivery_utc.map(pd.Timestamp.isoformat)
        asset = Battery(import_mw=2., export_mw=4., usable_mwh=8., initial_soc_mwh=2., charge_efficiency=1.,
                        discharge_efficiency=1., terminal_soc_mwh=2.)
        costs = TradingCosts(import_eur_mwh=5., export_eur_mwh=4., import_tax_eur_mwh=1., export_tax_eur_mwh=2.,
                             wear_eur_mwh_discharged=3., high_power_wear_mw=1., high_power_wear_eur_mwh=4.,
                             revenue_tax_fraction=.1)
        self.plan = json.dumps({"schema_version": 1, "kind": "day_ahead_shadow_plan", "delivery_date": date.isoformat(),
                                "schedule_intervals": len(timeline), "as_of_utc": snapshot.isoformat(),
                                "expires_utc": gate.isoformat(), "battery": asdict(asset), "costs": asdict(costs),
                                "closing_soc_mwh": 2., "expected_net_eur": 0., "scheduled_import_fee_eur_mwh": 3.,
                                "solver": "fixture", "schedule": planned.to_dict("records")}).encode()
        self.prices = pd.DataFrame({"delivery_utc": timeline, "price_eur_mwh": 30., "imbalance_up": float("nan"),
                                    "imbalance_down": float("nan")})
        self.prices.loc[0, ["price_eur_mwh", "imbalance_down"]] = [20., 80.]
        self.prices.loc[1, ["price_eur_mwh", "imbalance_up"]] = [50., 70.]
        self.meter = pd.DataFrame({"delivery_utc": timeline, "imported_mwh": 0., "exported_mwh": 0.,
                                  "opening_soc_mwh": 2., "closing_soc_mwh": 2.})
        self.meter.loc[0, ["imported_mwh", "closing_soc_mwh"]] = [.5, 2.5]
        self.meter.loc[1, ["opening_soc_mwh", "exported_mwh"]] = [2.5, .5]
        self.fills = pd.concat([pd.DataFrame({"delivery_utc": timeline, "market": market, "scheduled_mwh": 0.,
                                            "trade_eur": 0., "fee_eur": 0., "qualifying_sale_eur": 0.})
                                for market in MARKETS], ignore_index=True)
        fields = ["scheduled_mwh", "trade_eur", "fee_eur", "qualifying_sale_eur"]
        self.fills.loc[0, fields] = [-.25, -5., .2, 0.]
        self.fills.loc[1, fields] = [.25, 12.5, .2, 12.5]
        self.fills.loc[len(timeline), fields] = [.1, 3., .1, 3.]
        self.fills.loc[4 * len(timeline) + 1, fields] = [-.1, -2., .1, 0.]
        self.reserve = pd.DataFrame({"delivery_utc": timeline, "imbalance_adjustment_mwh": 0., "reserve_eur": 0.,
                                     "activation_eur": 0., "afrr_penalties_eur": 0.})
        self.reserve.loc[0, ["imbalance_adjustment_mwh", "reserve_eur"]] = [-.05, 4.]
        self.reserve.loc[1, ["imbalance_adjustment_mwh", "activation_eur", "afrr_penalties_eur"]] = [.1, 3., 1.]

    def audit(self):
        return delivery_audit(self.plan, csv_bytes(self.prices), csv_bytes(self.fills),
                              csv_bytes(self.meter.iloc[::-1]), markets=MARKETS, reserve_payload=csv_bytes(self.reserve))

    def test_matched_meter_and_all_markets_reconcile_on_long_delivery_day(self):
        audit = self.audit()
        self.assertEqual(audit["status"], "interval_checks_passed")
        self.assertEqual(audit["interval_count"], 100)
        self.assertEqual(audit["flagged_intervals"], 0)
        self.assertEqual(audit["input_sha256"]["plan"], sha256(self.plan).hexdigest())
        self.assertEqual(audit["input_sha256"]["meter"], sha256(csv_bytes(self.meter.iloc[::-1])).hexdigest())
        self.assertAlmostEqual(audit["imbalance_eur"], -6.5)
        self.assertAlmostEqual(audit["operating_cost_eur"], 7.45)
        self.assertAlmostEqual(audit["energy_market_net_eur"]["DA"], 5.85)
        self.assertAlmostEqual(audit["energy_market_net_eur"]["IDA1"], 2.6)
        self.assertAlmostEqual(audit["energy_market_net_eur"]["Continuous"], -2.1)
        self.assertAlmostEqual(audit["metered_net_eur"], -1.60)
        self.assertAlmostEqual(audit["absolute_imbalance_mwh"], .55)
        self.assertAlmostEqual(audit["difference_vs_shadow_eur"], -1.60)
        self.assertAlmostEqual(audit["intervals"][0]["final_import_fee_eur"], .45)
        self.assertIsNone(audit["intervals"][0]["soc_handoff_residual_mwh"])

    def test_declared_markets_and_required_source_intervals_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "declared markets exactly"):
            delivery_audit(self.plan, csv_bytes(self.prices), csv_bytes(self.fills), csv_bytes(self.meter))
        self.fills.loc[0, "trade_eur"] = 0.
        with self.assertRaisesRegex(ValueError, "DA trade cash differs"):
            self.audit()
        self.fills.loc[0, "trade_eur"] = -5.
        self.fills.loc[self.fills.market.eq("IDA3").idxmax(), "scheduled_mwh"] = .1
        with self.assertRaisesRegex(ValueError, "outside its eligible delivery"):
            self.audit()
        self.fills.loc[self.fills.market.eq("IDA3").idxmax(), "scheduled_mwh"] = 0.
        first = self.meter.iloc[:1]
        self.meter = self.meter.iloc[1:]
        with self.assertRaisesRegex(ValueError, "1 missing and 0 extra"):
            self.audit()
        self.meter = pd.concat([self.meter, first, first.assign(delivery_utc=first.delivery_utc.dt.tz_convert("Europe/Madrid"))])
        with self.assertRaisesRegex(ValueError, "duplicate delivery intervals"):
            self.audit()

    def test_missing_imbalance_price_is_rejected_only_where_required(self):
        self.prices.loc[1, "imbalance_up"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Missing imbalance price"):
            self.audit()

    def test_cli_writes_evidence_for_physical_exceptions_and_preserves_it_on_input_error(self):
        self.meter.loc[0, ["imported_mwh", "closing_soc_mwh"]] = [.6, 8.5]
        self.prices.loc[0, "imbalance_down"] = 80.
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            paths = [Path(folder) / name for name in ("plan.json", "prices.csv", "fills.csv", "meter.csv", "reserve.csv", "audit.json")]
            for path, data in zip(paths, [self.plan, *map(csv_bytes, (self.prices, self.fills, self.meter, self.reserve))]):
                path.write_bytes(data)
            command = ["audit-delivery", "--markets", *MARKETS]
            for option, path in zip(("plan", "prices", "fills", "meter", "reserve", "output"), paths, strict=True):
                command.extend((f"--{option}", str(path)))
            self.assertEqual(main(command), 2)
            payload = paths[-1].read_bytes()
            audit = json.loads(payload)
            self.assertEqual(audit["flagged_intervals"], 2)
            self.assertEqual(set(audit["flag_counts"].values()), {1})
            paths[3].write_bytes(csv_bytes(self.meter.iloc[1:]))
            with self.assertRaises(SystemExit) as failure:
                main(command)
            self.assertEqual(failure.exception.code, 1)
            self.assertEqual(paths[-1].read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
