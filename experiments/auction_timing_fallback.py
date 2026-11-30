"""Select a confidence rule before bidding and reuse its fully audited daily settlement."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import ADAPTIVE, DESIGN_END, PRIMARY_DATES
from experiments.auction_timing_confidence import CONTROL, GATED, score, source_fingerprint, target_checks


PERIOD = "period_weight"
FALLBACK = "confidence_fallback"
CHARGE_COLUMNS = ["opening_soc_mwh", "closing_soc_mwh"]


def decision_signals(replay):
    audit = read_json(replay / "forecast_audit.json")["blend_weights"]
    signals = pd.DataFrame(audit).set_index("date").sort_index()
    gates = pd.Series((Market.DAY_AHEAD.auction_gate(pd.Timestamp(day).date()) for day in signals.index), index=signals.index)
    issues = pd.to_datetime(signals["latest_issue_utc"], utc=True)
    if not signals.index.is_unique or issues.ge(gates).any():
        raise ValueError("The confidence rule needs unique dates and reports published before each bid")
    return signals.assign(period_strength=signals["mean_weights"].map(lambda weights: weights[PERIOD]))


def choose_settlements(daily, strength, cutoff):
    pair = {name: daily.loc[daily["policy"].eq(name)].set_index("date").sort_index() for name in (CONTROL, PERIOD, GATED)}
    for rows in pair.values():
        if not rows.index.equals(strength.index) or rows.index.empty or not rows.index.is_unique:
            raise ValueError("Each rule must represent the same dates as the confidence signal")
        np.testing.assert_allclose(rows[CHARGE_COLUMNS], pair[CONTROL][CHARGE_COLUMNS], atol=1e-6, rtol=0.)
    if not np.isfinite(strength).all():
        raise ValueError("Need a finite forecast weight for each decision")
    use_period = strength.lt(cutoff)
    picked = pd.concat([pair[PERIOD].loc[use_period], pair[GATED].loc[~use_period]]).sort_index()
    return picked.assign(policy=FALLBACK, selected_rule=np.where(use_period, PERIOD, GATED)).reset_index()


def code_fingerprint():
    return sha256(Path(__file__).read_text(encoding="utf-8").encode() + source_fingerprint().encode()).hexdigest()


def settings_fingerprint(path):
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def freeze(args, replay, signals):
    if replay["dates"] != ["2026-03-01", DESIGN_END] or args.fixed is None:
        raise ValueError("Use the two March–April development runs")
    fixed_report = read_json(args.fixed / "timing_confidence_comparison.json")
    for field in ("dates", "markets", "control_settings", "market_inputs_sha256", "control_daily_sha256", "submission_audit"):
        if replay[field] != fixed_report[field]:
            raise ValueError("Development references differ")
    components = read_json(args.confidence_selection)
    dev_cutoff = components["match_distance_cutoff"]
    close = signals["distance"].lt(dev_cutoff)
    low, high = signals.index[~close], signals.index[close]
    fixed = pd.read_csv(args.fixed / "daily.csv")
    gated = fixed.loc[(fixed["policy"].eq("fixed_45") & fixed["date"].isin(high))
                      | (fixed["policy"].eq("fixed_10") & fixed["date"].isin(low))].assign(policy=GATED)
    training = signals.loc[signals.index < "2026-04-01", "period_strength"]
    cutoff = float(training.median())
    core = pd.read_csv(args.replay / "daily.csv")
    result = choose_settlements(pd.concat([core, gated]), signals["period_strength"], cutoff)
    control = core.loc[core["policy"].isin(("current", CONTROL))]
    metrics = score(pd.concat([control, result]), None)[FALLBACK]
    if metrics["positive_months_vs_fixed"] != 2 or metrics["worst_days_change_vs_fixed_eur"] < 0.:
        raise ValueError("The fallback failed development consistency or downside")
    write_json(args.selection, {"policy": FALLBACK, "development_dates": replay["dates"], "code_sha256": code_fingerprint(),
                                "component_settings_sha256": settings_fingerprint(args.confidence_selection),
                                "training_dates": [str(training.index[0]), str(training.index[-1])], "cutoff": cutoff,
                                "development_gain_eur": metrics["gain_vs_fixed_eur"],
                                "monthly_gain_eur": metrics["monthly_gain_vs_fixed_eur"],
                                "development_worst_days_change_eur": metrics["worst_days_change_vs_fixed_eur"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("replay", "confidence-selection", "selection"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--fixed", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    replay = read_json(args.replay / "timing_confidence_comparison.json")
    if replay["submission_audit"] != "partial_fill_extrema":
        raise ValueError("The saved daily outcomes must pass the full four-auction audit")
    signals = decision_signals(args.replay)
    if args.freeze:
        freeze(args, replay, signals)
        return
    selection = read_json(args.selection)
    if (args.output is None or replay["dates"][0] <= selection["development_dates"][-1]
            or selection["code_sha256"] != code_fingerprint() or replay["code_sha256"] != source_fingerprint()
            or selection["component_settings_sha256"] != settings_fingerprint(args.confidence_selection)
            or replay["selection"] != read_json(args.confidence_selection)):
        raise ValueError("Use a later replay and its frozen development choices")
    daily = pd.read_csv(args.replay / "daily.csv")
    chosen = choose_settlements(daily, signals["period_strength"], selection["cutoff"])
    ranked = pd.concat([daily, chosen], ignore_index=True)
    metrics = score(ranked, replay["perfect_foresight_eur"])
    targets = {FALLBACK: target_checks(metrics[FALLBACK])} if tuple(replay["dates"]) == PRIMARY_DATES else {}
    write_json(args.output / "timing_confidence_comparison.json", {**replay, "fallback_selection": selection,
               "results": metrics, "targets": {**replay["targets"], **targets}})
    atomic_write(args.output / "daily.csv", ranked.to_csv(index=False).encode())
    print(f"Fallback gain vs fixed: {metrics[FALLBACK]['gain_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    main()
