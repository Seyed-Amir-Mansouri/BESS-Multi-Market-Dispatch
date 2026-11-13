import unittest
from datetime import date
from decimal import Decimal

from bess_optimizer.market import MADRID, Market
from bess_optimizer.omie import parse_cancellations, parse_prices, parse_volumes


class AuctionFormatsTest(unittest.TestCase):
    def test_clock_changes_preserve_unique_utc_delivery_times(self):
        short_day, long_day = date(2026, 3, 29), date(2025, 10, 26)
        self.assertEqual(len(Market.DAY_AHEAD.periods(short_day)), 92)
        periods = Market.DAY_AHEAD.periods(long_day)
        self.assertEqual(len(set(periods)), 100)
        repeated_hour = [stamp.astimezone(MADRID) for stamp in periods if stamp.astimezone(MADRID).hour == 2]
        self.assertEqual([stamp.fold for stamp in repeated_hour], [0] * 4 + [1] * 4)
        self.assertEqual(next(iter(Market.IDA3.eligible_periods(short_day))), 45)
        self.assertEqual(next(iter(Market.IDA3.eligible_periods(long_day))), 53)

    def test_historical_market_resolution_differs_by_product(self):
        self.assertEqual(len(Market.IDA1.periods(date(2025, 3, 18))), 24)
        self.assertEqual(len(Market.IDA1.periods(date(2025, 3, 19))), 96)
        self.assertEqual(len(Market.DAY_AHEAD.periods(date(2025, 9, 30))), 24)
        self.assertEqual(len(Market.DAY_AHEAD.periods(date(2025, 10, 1))), 96)

    def test_spanish_clearing_price_preserves_negatives_and_rejects_duplicates(self):
        day = date(2025, 10, 26)
        row = b"2025;10;26;53;39.00;-3.44;\n"
        self.assertEqual(parse_prices(b"MARGINALPIBC;\n" + row + b"*", day, Market.IDA3), {53: Decimal("-3.44")})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_prices(b"MARGINALPIBC;\n" + row + row + b"*", day, Market.IDA3)

    def test_cancellation_notice_and_empty_auction_cover_eligible_hours(self):
        day = date(2026, 9, 24)
        notice = b"OMANULAINTRA;\n2026;09;23;16;18;1;\n2026;09;24;01;\n*\n"
        self.assertEqual(parse_cancellations(notice, day, Market.IDA1, has_prices=True), {1})
        self.assertEqual(parse_cancellations(notice, day, Market.IDA1, has_prices=False), set(range(1, 97)))

    def test_report_keeps_empty_volume_distinct_from_zero(self):
        raw = (
            "OMIE - Mercado de electricidad;Fecha Emisión :25/10/2025 - 17:04;;26/10/2025;Potencias;\n\n"
            "Total;Pais;H1Q1;H1Q2;H1Q3;\n"
            "Total Compras;ES;1.759,7;;0;\n"
            "Total Ventas;ES;908,1;;0;\n"
        ).encode("latin-1")
        buy, sell, issued = parse_volumes(raw, date(2025, 10, 26), Market.IDA1)
        self.assertEqual(buy, {1: Decimal("1759.7"), 3: Decimal(0)})
        self.assertEqual(sell[1], Decimal("908.1"))
        self.assertEqual(issued, "2025-10-25T17:04:00+02:00")
