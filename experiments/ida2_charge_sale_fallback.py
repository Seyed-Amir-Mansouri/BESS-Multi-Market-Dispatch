"""Combine two replayed IDA2 rules using the late-sale review's gate-time decision."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import PRIMARY_DATES
from experiments.auction_timing_confidence import CONTROL, score, target_checks
from experiments.ida2_charge_sale_holdout import DEVELOPMENT, STRESS_WINDOWS
from experiments.ida2_limit_review import LIKELY


FALLBACK = "recent_imbalance_analogs"
POLICY = "charge_sale_review_then_recent_imbalance"
MATCH_FIELDS = ("markets", "overnight_bounds_mwh", "control_settings", "market_inputs_sha256", "dates", "days",
                "fixed_replay_sha256", "perfect_foresight_eur")
LEDGER_FIELDS = ["net_eur", "net_with_inventory_eur", "opening_soc_mwh", "closing_soc_mwh"]


def combine(primary, secondary, decisions):
    fixed = primary.loc[primary["policy"].eq(CONTROL)].set_index("date").sort_index()
    other_fixed = secondary.loc[secondary["policy"].eq(CONTROL)].set_index("date").sort_index()
    pd.testing.assert_frame_equal(fixed[LEDGER_FIELDS], other_fixed[LEDGER_FIELDS], atol=.002, rtol=0.)
    first = primary.loc[primary["policy"].eq(LIKELY)].set_index("date").sort_index()
    second = secondary.loc[secondary["policy"].eq(FALLBACK)].set_index("date").sort_index()
    for frame in (first, second):
        if not frame.index.is_unique or not frame.index.equals(fixed.index):
            raise ValueError("Every delivery date needs both policies and the fixed reference")
        np.testing.assert_allclose(frame[LEDGER_FIELDS[2:]], fixed[LEDGER_FIELDS[2:]], atol=1e-6, rtol=0.)
    review = decisions.set_index("date")["changed_quarters"]
    if not review.index.is_unique or not review.index.isin(fixed.index).all() or not review.ge(0).all():
        raise ValueError("The IDA2 decision ledger needs one valid entry per reviewed date")
    changed = review.reindex(fixed.index, fill_value=0).gt(0)
    np.testing.assert_allclose(first.loc[~changed, "net_eur"], fixed.loc[~changed, "net_eur"], atol=.02, rtol=0.)
    combined = pd.concat([first.loc[changed], second.loc[~changed]], axis=0).sort_index()
    combined.loc[:, "policy"] = POLICY
    result = pd.concat([primary, combined.reset_index()], ignore_index=True).sort_values(["date", "policy"])
    selected = pd.Series(np.where(changed, LIKELY, FALLBACK), index=changed.index, name="selected_at_gate")
    return result, selected


def run(args):
    primary = read_json(args.charge_sale / "replay.json")
    secondary = read_json(args.recovery / "replay.json")
    if any(primary[key] != secondary[key] for key in MATCH_FIELDS):
        raise ValueError("The two replays must use the same markets, inputs, charge policy, control and benchmark")
    window = tuple(primary["dates"])
    settings = {"development_dates": list(DEVELOPMENT), "policy": POLICY, "priority": [LIKELY, FALLBACK],
                "primary_selection": primary["selection"], "fallback_selection": secondary["selection"],
                "code_sha256": sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest()}
    development = window == DEVELOPMENT
    if not development and (window not in (PRIMARY_DATES, *STRESS_WINDOWS) or primary["perfect_foresight_eur"] is None
                            or read_json(args.selection)["settings"] != settings):
        raise ValueError("The combined rule needs frozen settings and a matched benchmark for a registered window")
    primary_daily, secondary_daily, decisions = (args.charge_sale / "daily.csv", args.recovery / "daily.csv",
                                                args.charge_sale / "decisions.csv")
    daily, chosen = combine(pd.read_csv(primary_daily), pd.read_csv(secondary_daily), pd.read_csv(decisions))
    dates = pd.date_range(*window).strftime("%Y-%m-%d")
    if not chosen.index.equals(pd.Index(dates)) or len(chosen) != primary["days"]:
        raise ValueError("Both policies must cover the full registered delivery window")
    stats = score(daily, primary["perfect_foresight_eur"])
    result = stats[POLICY]
    sources = {label: fingerprint(path) for label, path in zip(("primary_daily", "fallback_daily", "gate_decisions"),
                                                              (primary_daily, secondary_daily, decisions), strict=True)}
    if development:
        if (result["gain_vs_fixed_eur"] <= stats[LIKELY]["gain_vs_fixed_eur"]
                or result["positive_months_vs_fixed"] != 2 or result["worst_days_change_vs_fixed_eur"] < 0.):
            raise ValueError("Advance only if the fallback improves development with stable downside")
        write_json(args.selection, {"settings": settings, "development": result, "development_inputs_sha256": sources})
    write_json(args.output / "replay.json", {**{key: primary[key] for key in MATCH_FIELDS}, "selection": settings,
               "sources_sha256": sources, "results": stats, "targets": target_checks(result) if window == PRIMARY_DATES else {},
               "days_by_rule": chosen.value_counts().to_dict()})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "gate_choices.csv", chosen.to_csv().encode())
    print(f"Gain vs fixed: {result['gain_vs_fixed_eur']:+.2f} EUR; weakest days: {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("charge-sale", "recovery", "selection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
