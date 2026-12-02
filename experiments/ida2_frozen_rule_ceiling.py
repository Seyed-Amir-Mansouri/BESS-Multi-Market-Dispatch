"""Measure the best possible daily switching among the saved IDA2 rules."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import PRIMARY_DATES
from experiments.auction_timing_confidence import CONTROL, score, target_checks


SOURCES = (
    ("shortlist", "ida2_dispatch_comparison.json", "ida2-dispatch-first-selection.json"),
    ("prints", "ida2_learning_comparison.json", "ida2-dispatch-prints-selection.json"),
    ("later_headroom", "summary.json", "ida2-later-headroom-selection.json"),
    ("late_shape", "summary.json", "ida2-late-shape-selection.json"),
    ("recovery_signal_replay", "summary.json", "ida2-recovery-signal-selection.json"),
    ("recovery_risk_overlay", "summary.json", "ida2-trim-recovery-selection.json"),
    ("recovery_regime", "replay.json", "ida2-recovery-regime-selection.json"),
    ("move_keep_on_skip", "summary.json", "ida2-keep-on-skip-selection.json"),
    ("round_replay", "summary.json", "ida2-round-selection.json"),
    ("charge_sale_replay", "replay.json", "ida2-charge-sale-selection.json"),
    ("charge_sale_fallback", "replay.json", "ida2-charge-sale-fallback-selection.json"),
)
FIRST_RULES = ("quarter_width", "recent_planning_median", "print_four_hour", "print_neighbors")
MATCH_FIELDS = ("markets", "overnight_bounds_mwh", "market_inputs_sha256", "control_settings", "dates", "days", "perfect_foresight_eur")
DAILY_FIELDS = ["net_eur", "net_with_inventory_eur", "opening_soc_mwh", "closing_soc_mwh"]
EXCLUDE = ("current", "da_context_error_risk", CONTROL)
ALL, RECEIPT_FILTER = "best_tested_rule_with_hindsight", "best_rule_excluding_flagged_receipts"


def load_reports(root, selections):
    provenance, candidates, unverified = {}, {}, set()
    baseline, matched = None, None
    days = pd.date_range(*PRIMARY_DATES).strftime("%Y-%m-%d")
    for label, report_name, selection_name in SOURCES:
        path = root / f"evaluation_{label}"
        report = read_json(path / report_name)
        proposed = read_json(selections / selection_name)
        saved = report.get("selection", report.get("settings"))
        frozen = proposed.get("settings", proposed)
        if (saved is None or "code_sha256" not in saved or "development_dates" not in saved
                or any(key not in frozen or frozen[key] != value for key, value in saved.items())):
            raise ValueError(f"{label}: the archived replay must use the recorded frozen selection")
        policies = saved.get("policies", [saved.get("policy")])
        if policies != frozen.get("policies", [frozen.get("policy")]):
            raise ValueError(f"{label}: the saved policy list is different from the frozen selection")
        comparison = {key: report[key] for key in MATCH_FIELDS}
        ledger = pd.read_csv(path / "daily.csv")
        if baseline is None:
            matched = comparison
            baseline = ledger.loc[ledger["policy"].isin(EXCLUDE)].sort_values(["date", "policy"])
        if comparison != matched or comparison["dates"] != list(PRIMARY_DATES):
            raise ValueError(f"{label}: the markets, inputs, charge policy or linked benchmark differ")
        base = ledger.loc[ledger["policy"].eq(CONTROL), ["date", *DAILY_FIELDS]].set_index("date").sort_index()
        pd.testing.assert_frame_equal(base, baseline.loc[baseline["policy"].eq(CONTROL)].set_index("date")[DAILY_FIELDS], atol=.002, rtol=0.)
        for rule in policies:
            if rule is None or rule not in report["results"]:
                raise ValueError(f"{label}: a frozen policy is missing from the replay results")
            rows = ledger.loc[ledger["policy"].eq(rule)].set_index("date").sort_index()
            if not rows.index.equals(pd.Index(days)):
                raise ValueError(f"{label}: every frozen policy must cover all 184 delivery dates")
            np.testing.assert_allclose(rows[DAILY_FIELDS[2:]], base[DAILY_FIELDS[2:]], atol=1e-6, rtol=0.)
            np.testing.assert_allclose(rows["net_with_inventory_eur"] - rows["net_eur"], base["net_with_inventory_eur"] - base["net_eur"],
                                       atol=.002, rtol=0.)
            np.testing.assert_allclose(rows["net_eur"].sum(), report["results"][rule]["net_profit_eur"], atol=.002, rtol=0.)
            if rule in candidates:
                pd.testing.assert_frame_equal(rows[DAILY_FIELDS], candidates[rule][DAILY_FIELDS], atol=.002, rtol=0.)
            candidates[rule] = rows
            if report.get("historical_live_receipt_verified") is False:
                unverified.add(rule)
        provenance[label] = {"report_sha256": fingerprint(path / report_name), "daily_sha256": fingerprint(path / "daily.csv"),
                             "selection_sha256": fingerprint(selections / selection_name), "policies": policies}
    return baseline, matched, candidates, unverified, provenance


def highest_day(cash, rules):
    return cash.loc[:, [CONTROL, *rules]].idxmax(axis=1)


def run(args):
    baseline, matched, candidates, unverified, sources = load_reports(args.replays, args.selections)
    fixed = baseline.loc[baseline["policy"].eq(CONTROL)].set_index("date")
    cash = pd.DataFrame({CONTROL: fixed["net_eur"], **{name: rows["net_eur"] for name, rows in candidates.items()}})
    inventory = {CONTROL: fixed["net_with_inventory_eur"], **{name: rows["net_with_inventory_eur"] for name, rows in candidates.items()}}
    first = cash.loc[:, [CONTROL, *FIRST_RULES]].max(axis=1).sub(cash[CONTROL]).sum()
    full = cash.max(axis=1)
    decisions = pd.DataFrame({ALL: highest_day(cash, list(candidates)),
                              RECEIPT_FILTER: highest_day(cash, [p for p in candidates if p not in unverified])})
    ledgers = [baseline, *(frame.reset_index() for frame in candidates.values())]
    for label in decisions:
        chosen = decisions[label]
        ledgers.append(pd.DataFrame({"date": chosen.index, "policy": label,
                                    "net_eur": [cash.at[day, rule] for day, rule in chosen.items()],
                                    "net_with_inventory_eur": [inventory[rule].at[day] for day, rule in chosen.items()]}))
    daily = pd.concat(ledgers, ignore_index=True)
    result = score(daily, matched["perfect_foresight_eur"])
    contributions = {rule: float((full - cash.drop(columns=rule).max(axis=1)).sum()) for rule in candidates}
    target = float(.005 * cash[CONTROL].sum())
    write_json(args.output / "summary.json", {**matched, "sources": sources, "count": len(candidates), "prior_four_rule_ceiling_eur": float(first),
               "unverified_receipt_policies": sorted(unverified), "results": result, "marginal_hindsight_gain_eur": contributions,
               "target_eur": target, "additional_gain_required_eur": target - result[ALL]["gain_vs_fixed_eur"],
               "checks": {name: target_checks(result[name]) for name in decisions}})
    atomic_write(args.output / "choices.csv", decisions.to_csv().encode())
    for name in decisions:
        print(f"{name}: {result[name]['gain_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--selections", type=Path, default=Path("docs"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
