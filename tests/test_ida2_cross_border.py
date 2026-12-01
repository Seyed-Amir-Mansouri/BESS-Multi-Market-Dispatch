import unittest
from datetime import date
from io import StringIO

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.ida2_cross_border import FEATURES, capacity_report, zonal_prices
from experiments.ida2_cross_border_replay import POLICIES, adjustment, read_signals


DAY = date(2026, 4, 27)


class Ida2CrossBorderTests(unittest.TestCase):
    def test_price_difference_uses_portugal_minus_spain(self):
        body = b"MARGINALPIBC;\n2026;04;27;1;54.17;61.37;\n*\n"
        row = zonal_prices(body, DAY).iloc[0]
        self.assertAlmostEqual(row["observed_es"], 61.37)
        self.assertAlmostEqual(row["pt_price_difference"], -7.20)

    def test_capacity_report_retains_signed_import_room_and_excludes_late_reports(self):
        body = ("OMIE - Mercado de electricidad;Fecha Emisión :26/04/2026 - 15:29;;27/04/2026;"
                "QH-Capacidad y ocupación de importación y exportación IDA (MW B.C.) - Nº 1;;;;\n\n"
                "Periodo;Fecha;Frontera;Capacidad importación;Ocupación Importación;Capacidad libre de importación;"
                "Capacidad exportación;Ocupación exportación;Capacidad libre de exportación;\n"
                "H01Q1;27/04/2026;3;-4.926,6;0;-5.117,2;2.498,4;190,6;2.307,8;\n")
        issued, rows = capacity_report(body.encode("latin-1"), DAY)
        self.assertEqual(issued, pd.Timestamp("2026-04-26T13:29Z"))
        self.assertAlmostEqual(rows.at[0, "fr_import_free"], -5117.2)
        self.assertAlmostEqual(rows.at[0, "fr_export_free"], 2307.8)
        close = (pd.Timestamp(Market.IDA2.auction_gate(DAY)) - pd.Timedelta(minutes=5)).strftime("%H:%M")
        _, empty = capacity_report(body.replace("15:29", close).encode("latin-1"), DAY)
        self.assertTrue(empty.empty)

    def test_replay_rejects_an_input_at_the_cutoff(self):
        row = {field: 1. for field in FEATURES}
        row.update(date=DAY.isoformat(), delivery_utc="2026-04-27T00:00Z",
                   price_issue_utc="2026-04-26T13:30Z",
                   capacity_issue_utc=(pd.Timestamp(Market.IDA2.auction_gate(DAY)) - pd.Timedelta(minutes=5)).isoformat())
        with self.assertRaisesRegex(ValueError, "available before IDA2"):
            read_signals(StringIO(pd.DataFrame([row]).to_csv(index=False)))

    def test_shape_rule_requires_a_complete_block_and_preserves_its_mean(self):
        quarter = np.arange(96)
        full = quarter[:, None].astype(float)
        model = {"coefficients": {"border": [.10]}}
        valid = np.ones(96, dtype=bool)
        valid[88] = False
        shift = adjustment(POLICIES[2], model, quarter, full, full, valid)
        np.testing.assert_array_equal(shift[:80], np.zeros(80))
        np.testing.assert_array_equal(shift[88:], np.zeros(8))
        self.assertAlmostEqual(shift[80:88].sum(), 0.)
        self.assertGreater(shift[87], shift[80])
