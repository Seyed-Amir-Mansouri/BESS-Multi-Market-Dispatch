"""Read ESIOS aFRR offer curves and provider closings and replay divisible awards."""

import argparse
import json
import os
from datetime import date, datetime, time, timedelta
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .auction_history import report_times
from .market import MADRID
from .omie import atomic_write

ARCHIVES = {"Curvas_Ofertas_aFRR": "afrr_curves_{day}.xls", "liquicierresrs": "afrr_closing_{day}.xml"}
DIRECTIONS = {"Subir": "up", "Bajar": "down"}
QUOTE_FIELDS = ("reserve_up_quote_eur_mw", "reserve_down_quote_eur_mw")


def delivery_periods(day):
    start, end = (datetime.combine(d, time.min, MADRID) for d in (day, day + timedelta(days=1)))
    return pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")


def fetch_archive(path, token):
    url = urljoin("https://api.esios.ree.es/", path)
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != "api.esios.ree.es":
        raise ValueError("Invalid ESIOS archive link")
    request = Request(url, headers={"Accept": "application/json; application/vnd.esios-api-v1+json"})
    request.add_unredirected_header("x-api-key", token)
    with urlopen(request, timeout=30) as response:
        return response.read()


def download(first, last, output):
    token = os.environ.get("ESIOS_API_KEY")
    if not token:
        raise ValueError("Set ESIOS_API_KEY in the process environment")
    for day in pd.date_range(first, last):
        files = {name: output / pattern.format(day=day.date()) for name, pattern in ARCHIVES.items()}
        if all(path.exists() for path in files.values()):
            continue
        query = urlencode({"date": datetime.combine(day.date(), time(23, 59, 59), MADRID).isoformat(), "locale": "es"})
        listed = json.loads(fetch_archive(f"/archives?{query}", token))["archives"]
        sources = {entry["name"]: entry["download"]["url"] for entry in listed if entry["name"] in files}
        for name, path in files.items():
            if not path.exists() and name in sources:
                payload = fetch_archive(sources[name], token)
                valid = (payload.startswith(b"\xd0\xcf\x11\xe0") if path.suffix == ".xls"
                         else b"<LiquicierreSRS" in payload[:1024])
                if valid:
                    atomic_write(path, payload)
        missing = [name for name, path in files.items() if not path.exists()]
        print(f"{day:%Y-%m-%d}  {'Missing ' + ', '.join(missing) if missing else 'Both public files available'}", flush=True)


def read_curves(path):
    import xlrd

    with path.open("rb") as handle:
        book = xlrd.open_workbook(file_contents=handle.read(), logfile=StringIO(), on_demand=True)
    try:
        sheet = book.sheet_by_index(0)
        if (sheet.ncols != 5 or sheet.cell_value(0, 3).strip() not in ("Dia", "Día")
                or sheet.row_values(1)[0:2] != ["Cuarto de Hora del dia", "Sentido"]
                or sheet.row_values(1)[3:] != ["Indicadores", "Potencia ofertada (MW)"]):
            raise ValueError(f"{path.name}: unrecognized ESIOS reserve offer format")
        day = xlrd.xldate_as_datetime(sheet.cell_value(0, 4), book.datemode).date()
        timeline = delivery_periods(day)
        offers = pd.DataFrame([sheet.row_values(i) for i in range(2, sheet.nrows)],
                              columns=["period", "direction", "offer_eur_mw", "indicator", "offered_mw"])
    finally:
        book.release_resources()
    numeric = offers[["period", "offer_eur_mw", "offered_mw"]].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(numeric.to_numpy()).all() or not numeric["period"].isin(range(1, len(timeline) + 1)).all()
            or not offers["direction"].isin(DIRECTIONS).all() or numeric["offered_mw"].lt(0).any()):
        raise ValueError(f"{path.name}: invalid periods, directions, prices or offer volumes")
    offers = offers.assign(**numeric, direction=offers["direction"].map(DIRECTIONS),
                           delivery_utc=timeline[numeric["period"].to_numpy(dtype=int) - 1], date=day.isoformat())
    return offers[["date", "delivery_utc", "direction", "offer_eur_mw", "offered_mw", "indicator"]]


def value(node, name):
    field = node.find(f"{{*}}{name}")
    if field is None or not field.get("v"):
        raise ValueError(f"Missing ESIOS XML field {name}")
    return field.attrib["v"]


def read_closing(path):
    root = ElementTree.parse(path).getroot()
    if root.tag.rsplit("}", 1)[-1] != "LiquicierreSRS":
        raise ValueError(f"{path.name}: expected an SRS closing report")
    issued = pd.Timestamp(value(root, "FechaHoraMensaje"))
    if issued.tzinfo is None:
        raise ValueError("Expected an offset-aware SRS message issue time")
    issued = issued.tz_convert("UTC")
    rows = []
    for series in root.findall("{*}SeriesTemporales"):
        provider = value(series, "BSP")
        if (value(series, "UnidadMedida"), value(series, "UnidadPrecio")) != ("MWH", "EUR:MWH"):
            raise ValueError("Unexpected aFRR closing units")
        for period in series.findall("{*}Periodo"):
            first, last = (pd.Timestamp(stamp) for stamp in value(period, "IntervaloTiempo").split("/"))
            if (first.tzinfo is None or last.tzinfo is None or issued < last or first >= last
                    or first != first.floor("15min") or last != last.floor("15min") or value(period, "Resolucion") != "PT15M"):
                raise ValueError("Expected complete offset-aware quarter-hours in an issued SRS report")
            stamps = pd.date_range(first, last, freq="15min", inclusive="left").tz_convert("UTC")
            seen = set()
            for entry in period.findall("{*}Intervalo"):
                index = int(value(entry, "Pos"))
                if index not in range(1, len(stamps) + 1) or index in seen:
                    raise ValueError("Incorrect or repeated aFRR closing position")
                seen.add(index)
                up, down, up_price, down_price = (float(value(entry, tag)) for tag in ("EnAcSuTo", "EnAcBaTo", "PreSubPo", "PreBajPo"))
                if not np.isfinite([up, down, up_price, down_price]).all() or min(up, down) < 0:
                    raise ValueError("Invalid aFRR activation quantity or price")
                rows.append((stamps[index - 1], provider, issued, up, down, up_price, down_price))
            if len(seen) != len(stamps):
                raise ValueError("Missing aFRR closing intervals")
    if not rows:
        raise ValueError(f"{path.name}: empty aFRR closing report")
    data = pd.DataFrame(rows, columns=["delivery_utc", "provider", "issued_at", "up_mwh", "down_mwh", "up_eur_mwh", "down_eur_mwh"])
    return data.assign(activation_eur=data["up_mwh"] * data["up_eur_mwh"] - data["down_mwh"] * data["down_eur_mwh"])


def merit_order(prices, volumes, target_mw, *, quote=0., offer_mw=0.):
    """Hold the published assigned total fixed and prorate a divisible entrant at its price."""
    if target_mw == 0:
        return 0., 0.
    below = volumes[prices < quote].sum()
    tied = volumes[prices == quote].sum()
    accepted = offer_mw * np.clip((target_mw - below) / (tied + offer_mw), 0., 1.) if offer_mw else 0.
    if offer_mw:
        prices = np.r_[prices, quote]
        volumes = np.r_[volumes, offer_mw]
    order = np.argsort(prices)
    position = np.searchsorted(np.cumsum(volumes[order]), target_mw - 1e-7)
    if position == len(order):
        raise ValueError("Public offer volume cannot reproduce the assigned total")
    return float(accepted), float(prices[order[position]])


def whole_capacity_award(awarded_mw):
    """Round to the nearest MW, with exact half-MW ties rounded up."""
    return np.floor(awarded_mw + .5).astype(int)


def verify_curves(curves, market, bids=None, *, round_awards=False):
    rows = []
    for (stamp, side), book in curves.groupby(["delivery_utc", "direction"], sort=True):
        prices = np.round(book["offer_eur_mw"].to_numpy(), 2)
        volumes = book["offered_mw"].to_numpy()
        award, published = market.reindex([stamp])[[f"afrr_reserve_{side}_mw", f"afrr_reserve_{side}_price"]].iloc[0]
        matched = False
        calculated = None
        reason = "Published award or price missing"
        if np.isfinite([award, published]).all() and award >= 0:
            reason = "Curve cannot reproduce published award"
            if award <= volumes.sum() + 1e-7:
                _, calculated = merit_order(prices, volumes, award)
                matched = not book["indicator"].astype(str).str.strip().ne("").any() and np.isclose(calculated, published, rtol=0, atol=0.005)
                reason = "Matched public clearing" if matched else "Price mismatch or flagged offers"
        row = {"delivery_utc": stamp, "direction": side, "public_award_mw": award, "public_price_eur_mw": published,
               "reconstructed_price_eur_mw": calculated, "matched": bool(matched), "check": reason}
        if bids is not None and stamp in bids.index:
            size, quote = (float(bids.at[stamp, name]) for name in (f"reserve_{side}_mw", f"afrr_reserve_{side}_price_q50"))
            if not np.isfinite([size, quote]).all() or size < 0 or size != np.floor(size):
                raise ValueError("One whole-MW reserve offer and a finite forecast quote are required per interval and side")
            quote = round(quote, 2)
            simulated, cleared = merit_order(prices, volumes, award, quote=quote, offer_mw=size) if matched else (None, None)
            if round_awards:
                row["unrounded_award_mw"] = simulated
                simulated = whole_capacity_award(simulated) if matched else None
            row.update(offer_mw=size, quote_eur_mw=quote, simulated_award_mw=simulated,
                       simulated_price_eur_mw=cleared, simulated_capacity_eur=simulated * cleared if matched else None)
        rows.append(row)
    return pd.DataFrame(rows)


def run(args):
    curves = pd.concat([read_curves(path) for path in args.curves], ignore_index=True)
    if len(args.curves) != curves["date"].nunique():
        raise ValueError("Select one offer-curve revision per delivery date")
    market = pd.read_csv(args.market)
    market["delivery_utc"] = report_times(market["delivery_utc"])
    market = market.set_index("delivery_utc")
    if not market.index.is_unique or market.index.hasnans:
        raise ValueError("The system indicator archive needs unique offset-aware delivery timestamps")
    bids = None
    if args.offers:
        offers = pd.read_csv(args.offers)
        offers = offers.loc[offers["duration_minutes"].eq(args.minutes)].copy()
        offers["delivery_utc"] = report_times(offers["delivery_utc"])
        quotes = ["afrr_reserve_up_price_q50", "afrr_reserve_down_price_q50"]
        if all(field in offers for field in QUOTE_FIELDS):
            offers = offers.rename(columns=dict(zip(QUOTE_FIELDS, quotes, strict=True)))
        elif args.forecast:
            forecasts = pd.read_csv(args.forecast, usecols=["delivery_utc", *quotes])
            forecasts["delivery_utc"] = report_times(forecasts["delivery_utc"])
            offers = offers.merge(forecasts, on="delivery_utc", how="left", validate="one_to_one")
        else:
            raise ValueError("Supply explicit reserve quotes with the offers or a historical price forecast")
        bids = offers.set_index("delivery_utc")
        if not bids.index.is_unique or bids.index.hasnans:
            raise ValueError("Reserve offers need unique, offset-aware delivery timestamps")
    prices = verify_curves(curves, market, bids, round_awards=args.round_awards)
    report = {"curve_days": int(curves["date"].nunique()), "directional_intervals": len(prices),
              "matching_clears": int(prices["matched"].sum())}
    if bids is not None and "offer_mw" in prices:
        eligible = prices.loc[prices["offer_mw"].notna() & prices["matched"]]
        dates = eligible["delivery_utc"].dt.tz_convert(MADRID).dt.strftime("%Y-%m-%d")
        report["rounded_offer_replay" if args.round_awards else "divisible_offer_replay"] = {
            "directional_intervals": len(eligible), "dates": sorted(dates.unique()),
            "offered_mw_intervals": float(eligible["offer_mw"].sum()),
            "awarded_mw_intervals": float(eligible["simulated_award_mw"].sum()),
            "capacity_eur": float(eligible["simulated_capacity_eur"].sum()),
        }
    if args.closing:
        activations = pd.concat([read_closing(path) for path in args.closing], ignore_index=True)
        if activations.duplicated(["provider", "delivery_utc"]).any():
            raise ValueError("Select one closing revision per provider and delivery period")
        totals = activations.groupby("delivery_utc")[["up_mwh", "down_mwh"]].sum()
        for side in DIRECTIONS.values():
            totals[f"public_{side}_mwh"] = market[f"afrr_activation_{side}_mwh"].reindex(totals.index)
        complete = totals.dropna()
        differences = {side: float((complete[f"{side}_mwh"] - complete[f"public_{side}_mwh"]).abs().sum())
                       for side in DIRECTIONS.values()}
        report["provider_closings"] = {
            "providers": int(activations["provider"].nunique()), "intervals": len(totals),
            "matched_system_intervals": len(complete), "directional_absolute_mwh_difference": differences,
        }
        atomic_write(args.output / "activation_by_provider.csv", activations.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "capacity_awards.csv", prices.to_csv(index=False).encode("utf-8"))
    encoded = json.dumps(report, indent=2, allow_nan=False)
    atomic_write(args.output / "afrr_public.json", encoded.encode("utf-8"))
    print(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download")
    fetch.add_argument("--start", type=date.fromisoformat, required=True)
    fetch.add_argument("--end", type=date.fromisoformat, required=True)
    fetch.add_argument("--output", type=Path, default=Path("data/afrr_public"))
    replay = commands.add_parser("replay")
    replay.add_argument("--curves", type=Path, nargs="+", required=True)
    replay.add_argument("--closing", type=Path, nargs="*")
    replay.add_argument("--market", type=Path, default=Path("data/balancing.csv"))
    replay.add_argument("--offers", type=Path)
    replay.add_argument("--forecast", type=Path)
    replay.add_argument("--minutes", type=int, choices=(15, 30, 60), default=60)
    replay.add_argument("--round-awards", action="store_true", help="Round the modeled provider's award to the nearest whole MW")
    replay.add_argument("--output", type=Path, default=Path("runs/afrr_public_august"))
    args = parser.parse_args()
    if args.command == "download":
        if args.end < args.start:
            parser.error("Provide an ordered date range")
        download(args.start, args.end, args.output)
    else:
        if args.forecast and args.offers is None:
            parser.error("A price forecast needs a historical offer volume file")
        if args.round_awards and args.offers is None:
            parser.error("Award rounding needs a simulated offer")
        run(args)


if __name__ == "__main__":
    main()
