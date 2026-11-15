import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bess_optimizer.afrr_public import delivery_periods, merit_order, read_closing


class PublicAfrrDataTest(unittest.TestCase):
    def test_divisible_order_shares_the_marginal_tier(self):
        prices, sizes = np.array([5., 10., 12.]), np.array([5., 5., 20.])
        self.assertEqual(merit_order(prices, sizes, 8.), (0., 10.))
        filled, marginal = merit_order(prices, sizes, 8., quote=10., offer_mw=4.)
        self.assertAlmostEqual(filled, 4. / 3.)
        self.assertEqual(marginal, 10.)
        self.assertEqual(merit_order(prices, sizes, 8., quote=4., offer_mw=9.), (8., 4.))
        self.assertEqual(merit_order(prices, sizes, 8., quote=12., offer_mw=4.), (0., 10.))

    def test_closing_uses_utc_positions_and_signed_activation_cash(self):
        xml = '<LiquicierreSRS xmlns="urn:esios:test"><FechaHoraMensaje v="2026-10-25T02:30Z"/>'
        xml += '<SeriesTemporales><BSP v="fixture"/><UnidadMedida v="MWH"/><UnidadPrecio v="EUR:MWH"/>'
        xml += '<Periodo><IntervaloTiempo v="2026-10-25T00:45Z/2026-10-25T01:15Z"/><Resolucion v="PT15M"/>'
        xml += '<Intervalo><Pos v="1"/><EnAcSuTo v="2.0"/><EnAcBaTo v="0.0"/><PreSubPo v="50.0"/><PreBajPo v="0.0"/></Intervalo>'
        xml += '<Intervalo><Pos v="2"/><EnAcSuTo v="0.0"/><EnAcBaTo v="3.0"/><PreSubPo v="0.0"/><PreBajPo v="-5.0"/></Intervalo>'
        xml += '</Periodo></SeriesTemporales></LiquicierreSRS>'
        with TemporaryDirectory() as folder:
            path = Path(folder) / "closing.xml"
            path.write_text(xml, encoding="utf-8")
            records = read_closing(path)
        self.assertEqual(records["activation_eur"].tolist(), [100., 15.])
        self.assertEqual(records["delivery_utc"].dt.strftime("%H:%M").tolist(), ["00:45", "01:00"])
        self.assertEqual(len(delivery_periods(date(2026, 10, 25))), 100)
