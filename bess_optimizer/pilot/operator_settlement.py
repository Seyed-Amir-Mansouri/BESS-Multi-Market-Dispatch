"""Rebuild one delivery day's settlement prices from observed operator receipts."""

from datetime import timedelta

import pandas as pd

from bess_optimizer.market import Market

from .imbalance_capture import DELIVERY, PRICES, RECEIVED, archive_rows, delivery_periods, midnight, paired_vintages
from .omie_capture import verify_capture
from .schedule import utc_timestamp


AUCTION_PRICE_COLUMNS = {Market.DAY_AHEAD.value: "price_eur_mwh",
                         **{market.value: f"{market.value.lower()}_price_eur_mwh"
                            for market in (Market.IDA1, Market.IDA2, Market.IDA3)}}


def operator_settlement_prices(day, markets, auctions, imbalance_archive, cutoff, now):
    """Choose the specified OMIE vintages and last observed ESIOS pair per quarter."""
    if not midnight(day + timedelta(days=1)) <= cutoff <= now:
        raise ValueError("Operator settlement prices need a completed day and a current or historical receipt cutoff")
    if Market.DAY_AHEAD.duration(day) != timedelta(minutes=15):
        raise ValueError("Operator settlement prices require quarter-hour delivery products")
    required = set(markets) & AUCTION_PRICE_COLUMNS.keys()
    if "DA" not in required or set(auctions) != required:
        raise ValueError("Select exactly one OMIE receipt for every declared auction market")
    timeline = delivery_periods(day)
    prices = pd.DataFrame(index=timeline)
    auction_evidence = {}
    for label, field in AUCTION_PRICE_COLUMNS.items():
        if label not in required:
            continue
        path = auctions[label]
        rows, summary = verify_capture(path, day, Market(label), cutoff)
        if utc_timestamp(summary["available_utc"]) >= cutoff:
            raise ValueError(f"{label} clearing receipt must precede the selected cutoff")
        series = pd.DataFrame(rows).set_index(DELIVERY)["price_eur_mwh"].astype(float)
        prices[field] = series.reindex(timeline)
        auction_evidence[label] = {"receipt_sha256": path.stem, **summary}
    if prices[AUCTION_PRICE_COLUMNS["DA"]].isna().any():
        raise ValueError("The day-ahead receipt must clear the full delivery day for the shadow comparison")

    receipts, hashes = archive_rows(imbalance_archive, day, day, now, before=cutoff)
    pairs = paired_vintages(receipts)
    selected = pairs.sort_values(RECEIVED).drop_duplicates(DELIVERY, keep="last").set_index(DELIVERY).reindex(timeline)
    missing = selected[list(PRICES)].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"Both ESIOS imbalance prices must be observed before the cutoff for all quarters; {missing.sum()} incomplete")
    prices = prices.join(selected[list(PRICES)])
    data = prices.rename_axis(DELIVERY).to_csv(lineterminator="\n").encode()
    evidence = {"receipt_cutoff_utc": cutoff.isoformat(), "imbalance_intervals": len(timeline),
                "omie_clearing": auction_evidence, "esios_receipt_sha256": hashes,
                "latest_selected_imbalance_utc": selected[RECEIVED].max().isoformat()}
    return data, evidence
