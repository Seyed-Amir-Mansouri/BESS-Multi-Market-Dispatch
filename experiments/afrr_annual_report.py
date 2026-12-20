"""Combine verified historical aFRR replay shards into a paired performance report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.afrr_annual_replay import POLICIES, reference_summary
from experiments.afrr_bid_evaluation import RECOVERY_PREMIUM_EUR_MWH, summaries
from experiments.afrr_capacity_book_replay import BOOK_POLICY, CLOSING_MEDIAN_POLICY, CLOSING_TAIL_POLICY, JOINT_POLICY
from experiments.afrr_weekend_headroom import WEEKEND_POLICIES
from experiments.market_scope_replay import CASH


# These runner versions use the same reference model. The latter adds interval exports and
# an optional recovery allowance. Both are compared here at the original €10/MWh allowance.
ARCHIVED_ANNUAL_RUNNER = "2beba5f6851bc798d549e825b97ae3d51bbd81e17cf452ea9aacec8df958a9fc"
COMPONENT_ANNUAL_RUNNER = "dcabf71f120a0494f7909b0e4c25e46f41b2b3d0aff187e191f3131507507b82"


def archived_annual_reference(trials, archives, *, components=False, book_quotes=False, weekend_headroom=False):
    """Reuse a matched reference or retain its feasible schedules when the bid menu expands."""
    base_policies = ["control", "coordinated"]
    expected = [*base_policies, CLOSING_MEDIAN_POLICY, CLOSING_TAIL_POLICY]
    if components:
        expected = list(POLICIES)
    if book_quotes:
        expected = ["control", BOOK_POLICY, "coordinated", JOINT_POLICY]
    if weekend_headroom:
        expected = [*base_policies, *WEEKEND_POLICIES]
    if any(item[0]["policies"] != expected for item in trials):
        raise ValueError("The replay policies do not match the selected annual reference type")
    loaded = [load_shard(path) for path in archives]
    saved = {(item[0]["start"], item[0]["end"]): item for item in loaded}
    spans = [(item[0]["start"], item[0]["end"]) if components else tuple(item[0]["interval"]) for item in trials]
    if len(saved) != len(loaded) or set(saved) != set(spans):
        raise ValueError("An archived hindsight shard must match each delivery interval")
    keys = ["date", "policy", "export_first"]
    handoffs = ["opening_mwh", "closing_mwh"]
    critical_sources = {"coverage.csv", "capacity-clears.csv", "market-filled.csv", "activation-filled.csv", "provider-activation.csv",
                        "dispatch_annual.csv", "settings.json", "esios.csv", "omie.csv"}
    fixed_cash = [field for field in CASH if field not in {"cash_aFRR energy", "cash_Imbalance", "cash_Battery costs"}]
    references = []
    for (manifest, _, daily, fresh), span in zip(trials, spans, strict=True):
        past, _, old_daily, reference = saved[span]
        shared_sources = manifest["sources"].keys() & past["sources"].keys()
        changed = {(Path(path.replace("\\", "/")).name, past["sources"][path], manifest["sources"][path])
                   for path in shared_sources if manifest["sources"][path] != past["sources"][path]}
        allowed_changes = {("afrr_annual_replay.py", ARCHIVED_ANNUAL_RUNNER, COMPONENT_ANNUAL_RUNNER)} if components else set()
        uses_closing_prices = bool(manifest.get("closing_recovery"))
        if ((fresh is not None) != book_quotes or uses_closing_prices != (not components and not book_quotes and not weekend_headroom)
                or bool(manifest.get("weekend_headroom")) != weekend_headroom
                or manifest.get("late_capacity_mw") is not None
                or manifest["continuous"] or past["continuous"] or reference is None or past["policies"] != base_policies
                or manifest.get("recovery_premium_eur_mwh", RECOVERY_PREMIUM_EUR_MWH) != RECOVERY_PREMIUM_EUR_MWH
                or past.get("recovery_premium_eur_mwh", RECOVERY_PREMIUM_EUR_MWH) != RECOVERY_PREMIUM_EUR_MWH
                or manifest["settlement_delay_assumption_days"] != past["settlement_delay_assumption_days"]
                or not critical_sources <= {Path(path.replace("\\", "/")).name for path in shared_sources}
                or not changed <= allowed_changes):
            raise ValueError(f"{span[0]} to {span[1]}: the archived reference requires matching sources and market actions")
        if book_quotes:
            reference = retain_feasible_reference(fresh, reference)
        controls = daily.loc[daily.policy.isin(base_policies)].set_index(keys).sort_index()
        if weekend_headroom:
            old_daily = old_daily.loc[pd.to_datetime(old_daily.date).dt.day_of_week.ge(5)]
        archived = old_daily.set_index(keys).sort_index()
        fields = [*CASH, *handoffs, "requested_mwh", "missed_mwh"]
        if not controls.index.equals(archived.index) or not np.allclose(controls[fields], archived[fields], rtol=0, atol=.02):
            raise ValueError("The replay does not reproduce the archived control and coordination")
        if not components and not book_quotes and not weekend_headroom:
            alternatives = daily.loc[~daily.policy.isin(base_policies)]
            coordinated = daily.loc[daily.policy.eq("coordinated")]
            fields = [*fixed_cash, *handoffs]
            compared = alternatives.merge(coordinated[["date", "export_first", *fields]], on=["date", "export_first"],
                                          suffixes=("", "_original"), validate="many_to_one")
            if not np.allclose(compared[fields], compared[[f"{name}_original" for name in fields]], rtol=0, atol=.02):
                raise ValueError("The closing-price alternative changed a fixed auction trade, award or charge handoff")
        witnessed = daily.merge(reference[["date", "export_first", "feasible_eur"]],
                                on=["date", "export_first"], validate="many_to_one")
        if witnessed.net_eur.gt(witnessed.feasible_eur + .02).any():
            raise ValueError("Recalculate hindsight for the new feasible schedule")
        references.append(reference)
    return pd.concat(references, ignore_index=True)


def retain_feasible_reference(fresh, archived):
    """Keep the best verified schedule and the upper bound solved with the expanded offer menu."""
    keys = ["date", "export_first"]
    latest = fresh.set_index(keys).sort_index()
    earlier = archived.set_index(keys).sort_index()
    if (not latest.index.is_unique or not latest.index.equals(earlier.index)
            or not latest.capacity_access.equals(earlier.capacity_access)):
        raise ValueError("The expanded reference must have matching delivery dates and reserve access")
    if (earlier.feasible_eur > latest.upper_eur + .02).any():
        raise ValueError("The expanded upper bound excludes a verified earlier schedule")
    use_earlier = earlier.feasible_eur > latest.feasible_eur
    cash = ["feasible_eur", *CASH]
    latest.loc[use_earlier, cash] = earlier.loc[use_earlier, cash]
    return latest.assign(archived_witness=use_earlier).reset_index()


def load_shard(path):
    manifest = json.loads((path / "manifest.json").read_bytes())
    summary = json.loads((path / "summary.json").read_bytes())
    ledger = path / "daily.csv"
    if not manifest["development_only"] or fingerprint(ledger) != summary["daily_sha256"]:
        raise ValueError(f"{path}: strategy results do not match the finalized historical manifest")
    daily = pd.read_csv(ledger)
    expected = {(policy, order) for policy in manifest["policies"] for order in (False, True)}
    if (sorted(daily.date.unique()) != summary["completed_dates"]
            or set(daily.date).union(row["date"] for row in summary["skipped"]) != set(manifest["eligible_dates"])
            or any(len(rows) != len(expected) or set(zip(rows.policy, rows.export_first, strict=True)) != expected
                   for _, rows in daily.groupby("date"))):
        raise ValueError(f"{path}: missing or duplicate paired days, policies or activation orders")
    if (not np.allclose(daily[CASH].sum(axis=1), daily.net_eur, rtol=0, atol=.02)
            or daily.groupby("date")[["opening_mwh", "closing_mwh"]].nunique().gt(1).any().any()):
        raise ValueError(f"{path}: strategy cash or charge handoffs do not match")
    reference = pd.read_csv(path / "hindsight.csv") if manifest["hindsight"] else None
    keys = ["date", "export_first"]
    if reference is not None:
        if (reference.duplicated(keys).any() or set(zip(reference.date, reference.export_first, strict=True))
                != set(zip(daily.date, daily.export_first, strict=True))
                or not np.allclose(reference[CASH].sum(axis=1), reference.feasible_eur, rtol=0, atol=.02)
                or reference.upper_eur.lt(reference.feasible_eur - .02).any()):
            raise ValueError(f"{path}: invalid paired hindsight, cash ledger or solver bound")
        for date, rows in reference.groupby("date"):
            records = json.loads((path / "days" / f"{date}.json").read_bytes())["hindsight"]
            verified = pd.DataFrame(records).sort_values("export_first").reset_index(drop=True)
            observed = rows.sort_values("export_first").reset_index(drop=True)
            if not np.allclose(verified[["feasible_eur", "upper_eur", *CASH]],
                               observed[["feasible_eur", "upper_eur", *CASH]], rtol=0, atol=.02):
                raise ValueError(f"{path}: the hindsight ledger differs from a validated daily checkpoint")
    return manifest, summary, daily, reference


def report(shards, output, closing_references=(), component_references=(), book_references=(), weekend_references=()):
    if sum(bool(paths) for paths in (closing_references, component_references, book_references, weekend_references)) > 1:
        raise ValueError("Choose one archived reference type for the report")
    loaded = [load_shard(path) for path in shards]
    common = ["policies", "continuous", "hindsight", "seconds", "hindsight_seconds", "settlement_delay_assumption_days",
              "recovery_premium_eur_mwh", "late_capacity_mw", "closing_recovery", "weekend_headroom"]
    original = loaded[0][0]
    for manifest, *_ in loaded[1:]:
        if (any(manifest.get(key) != original.get(key) for key in common)
                or any(digest != original["sources"][path] for path, digest in manifest["sources"].items()
                       if path in original["sources"])):
            raise ValueError("Report shards must share policy settings and source versions")
    daily = pd.concat([item[2] for item in loaded], ignore_index=True)
    if daily.duplicated(["date", "policy", "export_first"]).any():
        raise ValueError("The replay shards overlap")
    reference = None
    archives = closing_references or component_references or book_references or weekend_references
    if archives:
        reference = archived_annual_reference(loaded, archives, components=bool(component_references),
                                              book_quotes=bool(book_references), weekend_headroom=bool(weekend_references))
        if weekend_references:
            ordinary = pd.concat([load_shard(path)[2] for path in archives], ignore_index=True)
            weekdays = ordinary.loc[pd.to_datetime(ordinary.date).dt.day_of_week.lt(5)]
            coordination = weekdays.loc[weekdays.policy.eq("coordinated")]
            weekday_variants = [coordination.assign(policy=policy) for policy in WEEKEND_POLICIES]
            daily = pd.concat([daily, weekdays, *weekday_variants], ignore_index=True)
    elif original["hindsight"]:
        reference = pd.concat([item[3] for item in loaded], ignore_index=True)
    metadata = {"skipped": [reason for _, summary, *_ in loaded for reason in summary["skipped"]],
                "shards": {str(path): fingerprint(path / "summary.json") for path in shards},
                "archived_hindsight": {str(path): fingerprint(path / "hindsight.csv") for path in archives}}
    if book_references:
        metadata["retained_archive_witnesses"] = int(reference.archived_witness.sum())
    if weekend_references:
        metadata["new_valuation_dates"] = sorted(daily.loc[pd.to_datetime(daily.date).dt.day_of_week.ge(5), "date"].unique())
    write_comparison(daily, reference, output, metadata)


def write_comparison(daily, reference, output, metadata, *, historical=True):
    performance = pd.DataFrame(summaries(daily))
    if reference is not None:
        comparison = pd.DataFrame(reference_summary(daily, reference)).drop(columns=["days", "net_eur"])
        performance = performance.merge(comparison, on=["policy", "export_first"], validate="one_to_one")
    month_rows = []
    for month, rows in daily.groupby(daily.date.str[:7], sort=True):
        monthly = pd.DataFrame(summaries(rows)).drop(columns=["monthly_change_eur", "market_cash_eur", "market_change_eur"])
        if reference is not None:
            ref_month = reference.loc[reference.date.str[:7].eq(month)]
            matched = pd.DataFrame(reference_summary(rows, ref_month)).drop(columns=["days", "net_eur"])
            monthly = monthly.merge(matched, on=["policy", "export_first"], validate="one_to_one")
        month_rows.append(monthly.assign(month=month))
    market_rows = []
    for case in performance.to_dict("records"):
        hindsight = reference.loc[reference.export_first.eq(case["export_first"]), CASH].sum() if reference is not None else None
        for market in CASH:
            amount = case["market_cash_eur"][market]
            row = {"policy": case["policy"], "export_first": case["export_first"], "market": market.removeprefix("cash_"),
                   "net_eur": amount, "change_eur": case["market_change_eur"][market]}
            if hindsight is not None:
                reference_cash = hindsight[market]
                row.update(verified_hindsight_cash_eur=reference_cash, gap_eur=reference_cash - amount,
                           cash_pct_of_verified_hindsight=100 * amount / reference_cash if reference_cash > 0 else None)
            market_rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("comparison.csv", performance.drop(columns=["monthly_change_eur", "market_cash_eur", "market_change_eur"])),
                        ("monthly.csv", pd.concat(month_rows, ignore_index=True)), ("market-cash.csv", pd.DataFrame(market_rows))):
        atomic_write(output / name, frame.to_csv(index=False).encode())
    write_json(output / "report.json", {**metadata, "historical_development_only": historical, "first_delivery": daily.date.min(),
               "last_delivery": daily.date.max(), "replayed_dates": sorted(daily.date.unique()),
               "cases": performance.to_dict("records"), "matched_hindsight": reference is not None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--closing-recovery-reference", type=Path, action="append", default=[],
                           help="Reuse a certified annual reference for the same closing-recovery delivery interval")
    reference.add_argument("--annual-component-reference", type=Path, action="append", default=[],
                           help="Reuse a certified annual reference for the same component replay delivery interval")
    reference.add_argument("--annual-book-reference", type=Path, action="append", default=[],
                           help="Retain verified schedules from the narrower annual capacity offer menu")
    reference.add_argument("--annual-weekend-reference", type=Path, action="append", default=[],
                           help="Pair the weekend replay with unchanged weekday strategies and the same hindsight")
    options = parser.parse_args()
    report(options.shard, options.output, options.closing_recovery_reference, options.annual_component_reference,
           options.annual_book_reference, options.annual_weekend_reference)
