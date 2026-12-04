import json
import subprocess
import sys
import unittest
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from bess_optimizer.dispatch import Battery
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.market import Market
from bess_optimizer.pilot.schedule import carried_opening, plan_status, read_schedule


class OwnerPilotTest(unittest.TestCase):
    def test_two_day_forecast_to_dashboard_and_clearing_review(self):
        delivery = date(2026, 10, 25)
        snapshot = pd.Timestamp("2026-10-24T08:30:00Z")
        first = list(Market.DAY_AHEAD.periods(delivery))
        following = list(Market.DAY_AHEAD.periods(delivery + timedelta(days=1)))
        self.assertEqual(len(first), 100)
        prices = [10. if timestamp.hour < 12 else 140. for timestamp in first + following]
        vintage = pd.DataFrame({"delivery_utc": first + following, "received_utc": snapshot - pd.Timedelta(hours=1),
                                "price_eur_mwh": prices})
        later = vintage.iloc[:1].assign(received_utc=snapshot + pd.Timedelta(minutes=1), price_eur_mwh=1000.)
        with TemporaryDirectory() as folder:
            target = Path(folder)
            asset, forecast, plan_path = (target / name for name in ("asset.json", "forecast.csv", "plan.json"))
            asset.write_text(json.dumps({"battery": {"import_mw": 4., "export_mw": 3., "usable_mwh": 8.,
                                                     "terminal_soc_mwh": 2.},
                                         "costs": {"wear_eur_mwh_discharged": 3.}}), encoding="utf-8")
            pd.concat([vintage, later]).to_csv(forecast, index=False)
            cli = [sys.executable, "-m", "bess_optimizer.pilot"]
            command = [*cli, "plan", "--asset-config", str(asset), "--forecast", str(forecast),
                       "--delivery-date", delivery.isoformat(), "--opening-soc-mwh", "3", "--solver", "highs",
                       "--as-of", snapshot.isoformat(), "--adverse-price-eur-mwh", "20", "--output", str(plan_path)]
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertTrue(plan["historical_snapshot"])
            self.assertEqual(plan["planning_intervals"], 196)
            self.assertEqual(plan["battery"]["initial_soc_mwh"], 3.)
            schedule = read_schedule(plan)
            self.assertEqual(len(schedule), 100)
            self.assertEqual(schedule.price_eur_mwh.iat[0], prices[0])
            self.assertTrue(schedule.forecast_received_utc.lt(snapshot).all())
            self.assertLessEqual(schedule.exported_mwh.max(), .75 + 1e-6)
            self.assertGreater(plan["expected_net_eur"], 0.)
            self.assertLess(plan["adverse_net_eur"], plan["expected_net_eur"])
            self.assertEqual(plan_status(plan, snapshot)["status"], "ready_for_shadow_review")
            self.assertEqual(plan_status(plan, pd.Timestamp(plan["expires_utc"]))["status"], "auction_closed")

            clearing, settled = target / "clearing.csv", target / "settled.csv"
            pd.DataFrame({"delivery_utc": first, "price_eur_mwh": prices[:len(first)]}).to_csv(clearing, index=False)
            review = subprocess.run([*cli, "settle", "--plan", str(plan_path), "--clearing", str(clearing),
                                     "--output", str(settled)], capture_output=True, text=True)
            self.assertEqual(review.returncode, 0, review.stderr)
            self.assertAlmostEqual(pd.read_csv(settled).shadow_net_eur.sum(), plan["expected_net_eur"])

            portfolio = target / "portfolio.csv"
            records = [{**{f"cash_{market}": 0. for market in MARKET_CASH_FIELDS}, "date": day,
                        "mode": "all_markets", "variant": "current", "export_first": False, "verified": True,
                        "net_eur": net, "cash_DA": net}
                       for day, net in (("2026-10-24", -20.), ("2026-10-25", 100.))]
            pd.DataFrame(records).to_csv(portfolio, index=False)
            dashboard = Path(__file__).resolve().parents[1] / "bess_optimizer/pilot/dashboard.py"
            app = AppTest.from_file(str(dashboard), default_timeout=20)
            with patch.object(sys, "argv", [str(dashboard), str(plan_path), str(portfolio)]):
                app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.metric[0].label, "Forecast net profit")
            self.assertEqual(len(app.dataframe[0].value), 100)
            self.assertIn("auction gate has closed", app.warning[0].value)
            self.assertEqual(app.tabs[1].label, "Portfolio replay")
            self.assertEqual(app.metric[4].value, "€80.00")
            self.assertEqual(app.metric[6].value, "€-20.00")

            next_delivery = delivery + timedelta(days=1)
            next_snapshot = snapshot + pd.Timedelta(days=1)
            third = list(Market.DAY_AHEAD.periods(delivery + timedelta(days=2)))
            next_forecast, next_plan = target / "next-forecast.csv", target / "next-plan.json"
            pd.DataFrame({"delivery_utc": following + third, "received_utc": next_snapshot - pd.Timedelta(hours=1),
                          "price_eur_mwh": [15. if timestamp.hour < 12 else 145. for timestamp in following + third]}
                         ).to_csv(next_forecast, index=False)
            linked = [*cli, "plan", "--asset-config", str(asset), "--forecast", str(next_forecast),
                      "--delivery-date", next_delivery.isoformat(), "--prior-plan", str(plan_path), "--solver", "highs",
                      "--as-of", next_snapshot.isoformat(), "--output", str(next_plan)]
            built = subprocess.run(linked, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            successor = json.loads(next_plan.read_text(encoding="utf-8"))
            self.assertAlmostEqual(successor["battery"]["initial_soc_mwh"], plan["closing_soc_mwh"])
            self.assertEqual(successor["opening_soc_source"], {"kind": "prior_shadow_plan", "delivery_date": delivery.isoformat(),
                                                                "plan_sha256": sha256(plan_path.read_bytes()).hexdigest()})
            self.assertEqual(plan_status(successor, next_snapshot)["opening_soc_source"], successor["opening_soc_source"])
            read_schedule(successor)
            battery = Battery(**plan["battery"])
            with self.assertRaisesRegex(ValueError, "gate must have closed"):
                carried_opening(plan_path.read_bytes(), next_delivery, snapshot, battery, plan["asset_sha256"])
            with self.assertRaisesRegex(ValueError, "identical asset configuration"):
                carried_opening(plan_path.read_bytes(), next_delivery, next_snapshot, battery, "unmatched")
            with self.assertRaisesRegex(ValueError, "immediately preceding"):
                carried_opening(plan_path.read_bytes(), next_delivery + timedelta(days=1), next_snapshot, battery, plan["asset_sha256"])

            before_failure = plan_path.read_bytes()
            stale = subprocess.run([*command, "--max-forecast-age-hours", "0.5"], capture_output=True, text=True)
            self.assertNotEqual(stale.returncode, 0)
            self.assertIn("older than the permitted age", stale.stderr)
            self.assertEqual(plan_path.read_bytes(), before_failure)
            plan["schedule"][0]["soc_mwh"] += 1.
            with self.assertRaisesRegex(ValueError, "independent battery"):
                read_schedule(plan)


if __name__ == "__main__":
    unittest.main()
