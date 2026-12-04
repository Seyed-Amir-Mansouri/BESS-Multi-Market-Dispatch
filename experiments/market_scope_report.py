"""Reconcile the frozen challenger market-scope study and refresh the owner report."""

import argparse
import json
import re
from base64 import b64decode, b64encode
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.market_scope_replay import CASH, PLAN, PORTFOLIO, ROOT
from experiments.recovery_budget_report import tail_mean


CASE_NAMES = {"A": "Four auctions only", "B": "Four auctions + continuous intraday",
              "C": "Four auctions + aFRR capacity and balancing energy",
              "D": "Four auctions + continuous intraday + aFRR capacity and balancing energy"}
MARKETS = {"DA": "Day-ahead", "Continuous": "Continuous intraday", "aFRR energy": "aFRR balancing energy",
           "Imbalance": "Imbalance settlement"}
DISPLAY_NAMES = {f"IDA{number}": f"Intraday auction {number} (IDA{number})" for number in (1, 2, 3)}


def load_replays(root, period, first, last, cases):
    frames = []
    for folder in sorted((root / "replay").glob(f"{period}-*")):
        if not (folder / "report.json").exists():
            continue
        path = folder / "daily.csv"
        report = json.loads((folder / "report.json").read_bytes())
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (report["daily_sha256"] != fingerprint(path) or manifest["period"] != period
                or manifest["sources"][str(PLAN)] != fingerprint(PLAN)):
            raise ValueError(f"Replay source mismatch in {folder}")
        data = pd.read_csv(path)
        if report["dates"] != data.date.nunique():
            raise ValueError(f"Incomplete case replay in {folder}")
        frames.append(data)
    records = pd.concat(frames, ignore_index=True).set_index(["case", "export_first", "date"]).sort_index()
    if period == "summer":
        published = pd.read_csv(PORTFOLIO, low_memory=False)
        donor = published.loc[published["mode"].eq("all_markets") & published.variant.eq("forward_cash_screen")].copy()
        if not donor.verified.eq(True).all() or not donor.fully_delivered.eq(True).all():
            raise ValueError("The published all-market case did not verify every delivery")
        donor = donor.rename(columns={"opening_soc_mwh": "opening_mwh", "closing_soc_mwh": "closing_mwh"})
        donor = donor.assign(case="D").set_index(records.index.names)
        records = pd.concat([records, donor[records.columns]], verify_integrity=True).sort_index()
    dates = list(pd.date_range(first, last).strftime("%Y-%m-%d"))
    expected = [(case, order, day) for case in cases for order in ((False, True) if case in ("C", "D") else (False,))
                for day in dates]
    if (list(records.index) != expected or not np.isfinite(records[[*CASH, "net_eur"]]).all().all()
            or not np.allclose(records[CASH].sum(axis=1), records.net_eur, atol=.02, rtol=0)):
        raise ValueError(f"{period} requires full paired date and cash coverage")
    base = records.loc[("A", False)]
    for (case, order), rows in records.groupby(level=(0, 1)):
        if not np.allclose(base[["opening_mwh", "closing_mwh"]], rows[["opening_mwh", "closing_mwh"]], atol=1e-6, rtol=0):
            raise ValueError(f"{period} {case} changed the signed daily charge handoffs")
        if case in ("A", "C") and (rows.continuous_available.any() or not np.allclose(rows.cash_Continuous, 0., atol=.02)):
            raise ValueError(f"{period} {case} used continuous trading outside its permissions")
        if case in ("A", "B") and (rows.afrr_available.any() or not np.allclose(rows[["cash_aFRR capacity", "cash_aFRR energy"]], 0., atol=.02)):
            raise ValueError(f"{period} {case} used reserve outside its permissions")
    return records


def load_reference(root, period, case, order, replay):
    if case == "D":
        summary = pd.read_csv("docs/pilot-performance.csv")
        row = summary.loc[summary.scope.eq("all_markets") & summary.variant.eq("forward_cash_screen") & summary.export_first.eq(order)].iloc[0]
        if abs(row.net_eur - replay.net_eur.sum()) > .02:
            raise ValueError("Published all-market reference uses different strategy cash")
        attribution = root.parent / "market_hindsight_attribution/market-cash.csv"
        if not order and attribution.exists():
            old = pd.read_csv(attribution).query("scope == 'all_markets'").set_index("market").hindsight_eur
            reversals = {name: key for key, name in MARKETS.items()}
            cash = {f"cash_{reversals.get(name, name)}": value for name, value in old.items() if name != "Net profit"}
        else:
            cash = {}
        return float(row.hindsight_feasible_eur), float(row.hindsight_upper_eur), cash
    frames = []
    for folder in sorted((root / "reference").glob(f"{period}-*-{case}")):
        path = folder / "blocks.csv"
        report = json.loads((folder / "report.json").read_bytes())
        manifest = json.loads((folder / "manifest.json").read_bytes())
        data = pd.read_csv(path)
        if (report["sha256"] != fingerprint(path) or report["blocks"] != data["first"].nunique()
                or manifest["period"] != period or manifest["case"] != case or manifest["plan_sha256"] != fingerprint(PLAN)):
            raise ValueError(f"Reference source mismatch in {folder}")
        donor = (root / "replay" / folder.name.rsplit("-", 1)[0]) / "daily.csv"
        if manifest["replay_sha256"] != fingerprint(donor):
            raise ValueError(f"Reference does not match replay in {folder}")
        if case == "B" and period == "summer":
            auction = folder.with_name(folder.name.removesuffix("-B") + "-A") / "blocks.csv"
            evidence = json.loads(auction.with_name("report.json").read_bytes())
            if fingerprint(auction) != evidence["sha256"]:
                raise ValueError("The optional auction-only schedule changed")
            fallback = pd.read_csv(auction)[["first", "last", "feasible_eur", *CASH]]
        elif case == "B" and (folder / "auction-floor.json").is_file():
            audit = json.loads((folder / "auction-floor.json").read_bytes())
            optional = folder / "auction-floor.csv"
            if audit["primary_sha256"] != report["sha256"] or audit["sha256"] != fingerprint(optional):
                raise ValueError("The optional auction-only schedule uses different inputs")
            fallback = pd.read_csv(optional)
        else:
            fallback = None
        if fallback is not None and not fallback.empty:
            data = data.set_index(["first", "last"])
            fallback = fallback.set_index(data.index.names)
            if not data.index.is_unique or not fallback.index.is_unique or not fallback.index.isin(data.index).all():
                raise ValueError("Auction fallback does not share the continuous block charges")
            improved = fallback.feasible_eur.gt(data.loc[fallback.index, "feasible_eur"])
            data.update(fallback.loc[improved])
            data = data.reset_index()
        frames.append(data.loc[data.export_first.eq(order)])
    blocks = pd.concat(frames, ignore_index=True).sort_values("first")
    days = [stamp.date().isoformat() for row in blocks.itertuples() for stamp in pd.date_range(row.first, row.last)]
    if (days != replay.index.tolist() or not np.allclose(blocks.closing_mark.iloc[:-1], blocks.opening_mark.iloc[1:], atol=1e-8, rtol=0)
            or pd.notna(blocks.opening_mark.iat[0]) or pd.notna(blocks.closing_mark.iat[-1])
            or not np.allclose(blocks[CASH].sum(axis=1), blocks.feasible_eur, atol=.02, rtol=0)
            or not np.allclose(blocks.opening_mwh, replay.loc[blocks["first"], "opening_mwh"], atol=1e-6, rtol=0)
            or not np.allclose(blocks.closing_mwh, replay.loc[blocks["last"], "closing_mwh"], atol=1e-6, rtol=0)):
        raise ValueError(f"{period} {case} reference charge, cuts or cash did not reconcile")
    lower, upper = float(blocks.feasible_eur.sum()), float(blocks.priced_upper_eur.sum())
    marks = (blocks.closing_mark.fillna(0.) * blocks.closing_mwh - blocks.opening_mark.fillna(0.) * blocks.opening_mwh)
    if lower < replay.net_eur.sum() - .02 or upper < lower - .02 or (blocks.priced_upper_eur < blocks.feasible_eur + marks - .02).any():
        raise ValueError(f"{period} {case} benchmark excludes verified feasible cash")
    return lower, max(lower, upper), blocks[CASH].sum().to_dict()


def summarize(root):
    spec = json.loads(PLAN.read_bytes())["periods"]
    summary, markets, subgroup = [], [], []
    for period, setting in spec.items():
        first, last = setting["dates"]
        records = load_replays(root, period, first, last, setting["cases"])
        base = records.loc[("A", False)]
        eligible = records.loc[("D" if period == "summer" else "C", False)].afrr_available if "C" in setting["cases"] else None
        for (case, order), rows in records.groupby(level=(0, 1)):
            rows = rows.droplevel([0, 1])
            profit = float(rows.net_eur.sum())
            gain = rows.net_eur - base.net_eur
            lower, upper, cash = (load_reference(root, period, case, order, rows)
                                  if case != "A" or period == "summer" else (np.nan, np.nan, {}))
            months = gain.groupby(gain.index.str[:7]).sum()
            summary.append({"period": period, "case": case, "export_first": bool(order), "first": first, "last": last,
                            "days": len(rows), "continuous_days": int(rows.continuous_available.sum()),
                            "afrr_eligible_days": int(rows.afrr_available.sum()), "net_eur": profit,
                            "auctions_only_eur": float(base.net_eur.sum()), "gain_vs_auctions_eur": float(gain.sum()),
                            "hindsight_floor_eur": lower, "hindsight_upper_eur": upper,
                            "gap_min_eur": lower - profit, "gap_max_eur": upper - profit,
                            "capture_min_pct": 100 * profit / upper, "capture_max_pct": 100 * profit / lower,
                            "reused_continuous_days": int(rows.reserve_status.eq("verified energy-only donor").sum()),
                            "afrr_awarded_days": int(rows.reserve_status.eq("awarded").sum()),
                            "worst_decile_eur": tail_mean(rows.net_eur), "better_months": int(months.gt(.01).sum()),
                            "worse_months": int(months.lt(-.01).sum()), "replay_seconds": float(rows.seconds.sum())})
            for col in CASH:
                market = col.removeprefix("cash_")
                if ((case in ("A", "C") and market == "Continuous")
                        or (case in ("A", "B") and market.startswith("aFRR"))):
                    continue
                actual, benchmark = float(rows[col].sum()), cash.get(col, np.nan)
                markets.append({"period": period, "case": case, "export_first": bool(order), "market": MARKETS.get(market, market),
                                "latest_eur": actual, "attributed_hindsight_eur": benchmark,
                                "latest_pct_of_hindsight": 100 * actual / benchmark if abs(benchmark) > .005 else np.nan})
            if eligible is not None:
                for flag in (True, False):
                    which = eligible.eq(flag)
                    subgroup.append({"period": period, "case": case, "export_first": bool(order), "afrr_eligible": flag,
                                     "days": int(which.sum()), "net_eur": float(rows.loc[which, "net_eur"].sum()),
                                     "gain_vs_auctions_eur": float(gain.loc[which].sum())})
    return pd.DataFrame(summary), pd.DataFrame(markets), pd.DataFrame(subgroup)


def euro(amount, signed=False):
    sign = "−" if amount < -.005 else "+" if signed and amount > .005 else ""
    return f"{sign}€{abs(amount):,.2f}"


def capture(low, high):
    left, right = f"{low:.2f}%", f"{high:.2f}%"
    return left if left == right else f"{left}–{right}"


def html_table(label, headings, rows):
    head = "".join(f'<th scope="col">{escape(text)}</th>' for text in headings)
    body = "".join("<tr>" + "".join(f'<th scope="row">{escape(value)}</th>' if index == 0 else f"<td>{escape(value)}</td>"
                                    for index, value in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="table-region" role="region" aria-label="{escape(label)}" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def cash_and_share(amount, percent):
    return euro(amount) + (f" ({percent:.2f}%)" if np.isfinite(percent) else "")


def delivery_dates(row):
    dates = [pd.Timestamp(stamp) for stamp in (row.first, row.last)]
    return " – ".join(f"{stamp.day} {stamp:%B %Y}" for stamp in dates)


def market_comparison(label, configurations, summary, market):
    cases = [summary.loc[period].loc[case] for period, case in configurations]
    coverage = []
    for row in cases:
        parts = [f"{row.days} days"]
        if row.continuous_days:
            parts.append(f"{row.continuous_days} with continuous data")
        if row.afrr_eligible_days:
            parts.append(f"{row.afrr_eligible_days} aFRR-eligible")
        coverage.append(", ".join(parts))
    rows = [["Replay delivery dates", *[delivery_dates(row) for row in cases]], ["Coverage", *coverage]]
    for source in CASH:
        key = source.removeprefix("cash_")
        name = MARKETS.get(key, key)
        values = []
        for period, case in configurations:
            if (period, case, name) in market.index:
                cell = market.loc[(period, case, name)]
                values.append(cash_and_share(cell.latest_eur, cell.latest_pct_of_hindsight))
            else:
                values.append("Disabled")
        rows.append([DISPLAY_NAMES.get(name, name), *values])
    rows.append(["Total net profit", *[f"{euro(row.net_eur)} ({capture(row.capture_min_pct, row.capture_max_pct)})" for row in cases]])
    rows.append(["Net gain vs four auctions on the same dates", *[euro(row.gain_vs_auctions_eur, signed=True) for row in cases]])
    return html_table(label, ["Our cash (% of hindsight)", *[f"{case} · {CASE_NAMES[case]}" for _, case in configurations]], rows)


def scope_html(summary, markets, subgroup):
    reference = summary.loc[~summary.export_first]
    sections = []
    headings = ["Case", "Delivery dates", "Coverage", "Our net profit (% of hindsight)", "Change vs auctions on same dates", "Hindsight net profit"]
    for period, title in (("summer", "Same dates · 1 July–31 August 2026"), ("longest", "Longest verified windows")):
        data = reference.loc[reference.period.eq("summer")] if period == "summer" else reference.query("period != 'summer' and case != 'A'")
        rows = []
        for row in data.itertuples():
            coverage = f"{row.days} days"
            if row.continuous_days:
                coverage += f", {row.continuous_days} with continuous"
            if row.afrr_eligible_days:
                coverage += f", {row.afrr_eligible_days} with aFRR"
            rows.append([f"{row.case} · {CASE_NAMES[row.case]}", delivery_dates(row), coverage,
                         f"{euro(row.net_eur)} ({capture(row.capture_min_pct, row.capture_max_pct)})",
                         euro(row.gain_vs_auctions_eur, signed=True),
                         f"{euro(row.hindsight_floor_eur)}–{euro(row.hindsight_upper_eur)}"])
        sections.append(f'<h3>{title}</h3>' + html_table(title, headings, rows))
    eligible = subgroup.query("period == 'summer' and export_first == False and afrr_eligible == True")
    rows = [[f"{row.case} · {CASE_NAMES[row.case]}", euro(row.net_eur), euro(row.gain_vs_auctions_eur, signed=True)] for row in eligible.itertuples()]
    sections.append('<h3>Summer dates eligible for both markets</h3>' + html_table("24 overlapping summer dates",
                    ["Case", "Net profit on 24 common dates", "Change vs auctions"], rows))
    summary_index = reference.set_index(["period", "case"])
    market_index = markets.loc[~markets.export_first].set_index(["period", "case", "market"])
    sections.append('<h3>Market by market on the same summer dates</h3>' + market_comparison(
        "Summer market cash and hindsight share", [("summer", case) for case in "ABCD"], summary_index, market_index))
    sections.append('<h3>Market by market on the longest available windows</h3>' + market_comparison(
        "Longest market cash and hindsight share", [("continuous_long", "B"), ("reserve_long", "C")], summary_index, market_index))
    alternative = summary.loc[summary.case.isin(["C", "D"]) & summary.export_first]
    entries = [f"{row.case} ({row.period.replace('_', ' ')}) {euro(row.net_eur)}" for row in alternative.itertuples()]
    return ("\n    <section id=\"scope-comparison\" class=\"market-breakdown\" aria-labelledby=\"scope-title\">"
            '<h2 id="scope-title">Market cases, replay dates and profit</h2>'
            '<p class="intro">Four auctions means day-ahead and intraday auctions IDA1, IDA2 and IDA3. All cases use the frozen cash-screened challenger and the same charge path within each window. The tables use import-first reserve activation. The longest aFRR replay carries charge through the full calendar and enables reserve on verified dates.</p>'
            + "\n".join(sections) + f'<p class="intro">Export-first net profit was {escape(", ".join(entries))}.</p>'
            '<p class="intro">Parentheses show our cash as a percentage of the same market in a feasible hindsight schedule. The benchmark can shift cash between markets, so an individual market can exceed 100%. The battery-cost percentage compares costs. Total profit uses the portfolio hindsight range.</p>\n    </section>\n')


class HTMLReport(HTMLParser):
    def __init__(self):
        super().__init__()
        self.payload = None
        self.scope_sections = 0

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "a" and fields.get("id") == "download-report":
            self.payload = b64decode(fields["href"].partition(",")[2], validate=True)
        self.scope_sections += tag == "section" and fields.get("id") == "scope-comparison"


def refresh_html(path, section):
    page = path.read_text(encoding="utf-8")
    saved = HTMLReport()
    saved.feed(page)
    if saved.payload is None:
        raise ValueError("The owner report is missing its download payload")
    jump = '    <p class="market-jump"><a href="#scope-comparison">See the separate market cases</a></p>\n'

    def update(source):
        source = re.sub(r'\n    <section id="scope-comparison"[\s\S]*?\n    </section>\n', "", source).replace(jump, "")
        if source.count("  </main>") != 1 or source.count('    <div class="table-region" role="region" aria-label="Study dates') != 1:
            raise ValueError("The original report structure changed")
        return (source.replace('    <div class="table-region" role="region" aria-label="Study dates',
                               jump + '    <div class="table-region" role="region" aria-label="Study dates', 1)
                .replace("  </main>", section + "  </main>"))

    payload = update(saved.payload.decode("utf-8")).encode("utf-8")
    updated = update(page)
    updated, count = re.subn(r'(?<=base64,)[A-Za-z0-9+/=]+(?=" download=)', b64encode(payload).decode("ascii"), updated)
    check, copy = HTMLReport(), HTMLReport()
    check.feed(updated)
    copy.feed(payload.decode("utf-8"))
    if count != 1 or check.payload != payload or check.scope_sections != 1 or copy.scope_sections != 1:
        raise ValueError("The displayed and downloadable reports must contain the same scope comparison")
    atomic_write(path, updated.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    summary, markets, subgroup = summarize(args.root)
    if args.html:
        refresh_html(args.html, scope_html(summary, markets, subgroup))
    paths = []
    for name, table in (("summary", summary), ("market-cash", markets), ("eligible-dates", subgroup)):
        path = args.root / f"{name}.csv"
        atomic_write(path, table.to_csv(index=False, float_format="%.6f", lineterminator="\n").encode("utf-8"))
        paths.append(path)
    write_json(args.root / "report.json", {"policy": "forward_cash_screen", "plan_sha256": fingerprint(PLAN),
                                           "output_sha256": {path.name: fingerprint(path) for path in paths}})


if __name__ == "__main__":
    main()
