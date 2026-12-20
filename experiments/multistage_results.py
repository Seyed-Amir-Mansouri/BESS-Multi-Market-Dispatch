"""Recheck causal witnesses against the exact core hindsight domain and compare net cash."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments import multistage_archive as evidence
from experiments import multistage_refinement as refinement
from experiments import multistage_replay as runner
from experiments import recovery_reference_market as domain
from experiments.recovery_results import uncertainty

PHYSICAL = ["da_mwh", "ida2_mwh", "ida3_mwh", "cap_up_mw_quarters", "cap_down_mw_quarters",
            "activated_mwh", "manual_mwh", "recovery_mwh"]

# The first run predates the optional refinement callbacks. Preserve its
# immutable receipt, then check every daily hash and replay each base witness.
FIRST_RUN = "3edf94c2c17b07cc53ed17284c863ce3383ce46382894e6809b69e581615d09f"


def match_domain(tape, led, row):
    """The registered EUR 500 core allows exactly these gates and quote menus."""
    domain.verify.same(row.tail_eur, domain.policy.downside(tape["da_paths"], led["da"], tape["signed"]), "DA tail")
    if row.tail_eur < -500.01:
        raise ValueError("DA outside registered reference")
    day, allowed, known, _ = domain.clocks(tape)
    if not allowed and led["cap_bid"].any():
        raise ValueError("Capacity outside reference")
    if led["cap_bid"].any():
        quotes = np.maximum(.01, np.round(tape["cap_forecast"][:, :, 3], 2))
        domain.verify.same(led["cap_quote"], quotes, "reference quote")
        domain.policy.free(led["da"], tape["endpoints"], led["cap_bid"])
    energy = domain.energy_quotes(tape, pd.DatetimeIndex(Market.DAY_AHEAD.periods(day)), led["da"], led["cap_win"])
    active = led["cap_win"] > 0
    domain.verify.same(energy[active], led["energy_quote"][active], "mandatory prices")
    for market in (Market.IDA2, Market.IDA3):
        name = market.value.lower()
        menu = domain.ida_menu(tape, market, known)
        for t in np.flatnonzero(led[name]):
            x = led[name][t]
            key = t, int(x < 0)
            if key not in menu or abs(x)*40. > menu[key].lots+1.e-6:
                raise ValueError("Fill outside the reference menu")
            domain.verify.same(led[name+"_price"][t], menu[key].quote, "IDA quote")
        if led[name+"_bid"].any():
            known = pd.Timestamp(tape[name+"_known"])+domain.DELAY
    if ((led["manual_calls"] > domain.manual_caps(tape)).any()
            or np.any((led["delivered"] > 0) & ~domain.energy_eligibility(tape))):
        raise ValueError("Service exceeds the reference envelope")


def load_verified(root, source):
    audit = json.loads((source/"audit.json").read_bytes())
    rules, days, receipts = evidence.checked_study(root)
    base, ref = evidence.controls(root, rules, days)
    labels = [day for day, period in days.items() if period == "design"]
    expected_sources = refinement.source_lock() if audit.get("refinement") else runner.source_lock()
    if runner.fingerprint(source/"audit.json") == FIRST_RUN:
        expected_sources.update({
            "multistage_link.py": "b678d697424302b0f20179b2cc5188f1372e54135aabaf87aa9860d5a1664f59",
            "multistage_replay.py": "9465704d7a6983fe9c3b5cf2da1f54529e4b201860212984e45d909a7e2ce510"})
    if (audit["study"] != rules["study"] or audit["split"] != "design" or audit["days"] != labels
            or audit["sources"] != expected_sources):
        raise ValueError("Study definition or implementation changed")
    df = pd.read_csv(evidence.verified(source/"daily.csv", audit["outputs"]["daily.csv"]))
    expected = {(b, s) for b in runner.BRANCHES for s in runner.decisions.TESTS if b != "fixed-DA" or s == "base"}
    if set(df.groupby(["branch", "scenario"]).groups) != expected:
        raise ValueError("Unmatched stress scenarios")
    for _, group in df.groupby(["branch", "scenario"]):
        evidence.check_daily(group, labels)
    for day, group in df.groupby("date"):
        tape = evidence.tape(root, receipts, "design", day)
        path = source/(day+".npz")
        with np.load(evidence.verified(path, audit["outputs"][path.name]), allow_pickle=False) as archive:
            for _, row in group[group.scenario == "base"].iterrows():
                if date.fromisoformat(row.latest_history) > date.fromisoformat(day)-timedelta(days=runner.history.LAG):
                    raise ValueError("Historical cutoff violated")
                prefix = row.branch+"_base_"
                led = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
                runner.validate(tape, row.to_dict(), led)
                match_domain(tape, led, row)
    aligned = df[df.scenario == "base"].pivot(index="date", columns="branch", values="net_eur")
    bound = ref.loc["coord-original"].loc[labels, ["net_eur", "upper_eur"]].copy()
    # New verified base schedules may strengthen a prior feasible daily lower bound.
    bound["lower_eur"] = pd.concat([bound.net_eur, aligned], axis=1).max(axis=1)
    if (bound.lower_eur > bound.upper_eur+.01).any():
        raise ValueError("Candidate exceeds matched upper bound")
    bound["upper_eur"] = np.maximum(bound.upper_eur, bound.lower_eur)
    return df, base, bound, audit


def summary(trial, comparator, bounds=None):
    if not trial.index.equals(comparator.index) or not trial.index.is_unique or len(trial) == 0:
        raise ValueError("Comparison dates do not align")
    gain = trial.net_eur-comparator.net_eur
    by_month = gain.groupby(gain.index.str[:7]).sum()
    n = int(np.ceil(.10*len(trial)))
    net = trial.net_eur.sum()
    turnover = trial.activated_mwh+trial.manual_mwh-comparator.activated_mwh-comparator.manual_mwh
    lo, hi = uncertainty(gain)
    result = dict(days=len(trial), first=trial.index[0], last=trial.index[-1], net_eur=net, delta_eur=gain.sum(),
                  delta_pct=100.*gain.sum()/comparator.net_eur.sum(), adverse_eur=gain.sum()-10.*turnover.clip(lower=0.).sum(),
                  positive_months=(by_month > .005).sum(), months=len(by_month), ex_best_eur=gain.sum()-by_month.max(),
                  worst_date=trial.net_eur.idxmin(), worst_eur=trial.net_eur.min(),
                  tail_eur=trial.net_eur.nsmallest(n).mean(), control_tail_eur=comparator.net_eur.nsmallest(n).mean(),
                  worst_pair_eur=gain.min(), loss_dates=(gain < -.005).sum(), paired_low=lo, paired_high=hi,
                  **trial[evidence.CASH+PHYSICAL].sum().to_dict())
    if bounds is not None:
        if not bounds.index.equals(trial.index):
            raise ValueError("Reference dates differ")
        lower, upper = bounds.lower_eur.sum(), bounds.upper_eur.sum()
        result.update(lower_eur=lower, upper_eur=upper, gap_min_eur=lower-net, gap_max_eur=upper-net,
                      capture_min_pct=100.*net/upper, capture_max_pct=100.*net/lower)
    return result


def compare(df, base, bounds):
    labels = bounds.index
    economic = base.loc["C"].loc[labels]
    rows = []
    for name in ("A", "C", "restore", "coord-original", "coord-revised"):
        rows.append(dict(branch=name, scenario="base", against="C",
                         **summary(base.loc[name].loc[labels], economic, bounds if name == "coord-original" else None)))
    for (branch, scenario), group in df.groupby(["branch", "scenario"]):
        trial = group.set_index("date").loc[labels]
        if scenario == "base":
            rows.append(dict(branch=branch, scenario=scenario, against="C", **summary(trial, economic, bounds)))
        if branch != "protected-C":
            match = df[(df.branch == "protected-C") & (df.scenario == scenario)].set_index("date").loc[labels]
            rows.append(dict(branch=branch, scenario=scenario, against="protected-C",
                             **summary(trial, match, bounds if scenario == "base" else None)))
    return pd.DataFrame(rows)


def diagnostics(df, base):
    chosen = df[(df.branch == "linked") & (df.scenario == "base")].set_index("date").sort_index()
    fixed = df[(df.branch == "fixed-DA") & (df.scenario == "base")].set_index("date").loc[chosen.index]
    control = base.loc["C"].loc[chosen.index]
    sub = chosen[chosen.eligible]
    forecast = sub.expected_capacity_eur
    realized = sub.capacity
    print("Selected bid capacity forecast vs actual EUR", round(forecast.sum(), 2), round(realized.sum(), 2),
          "daily MAE", round((forecast-realized).abs().mean(), 2))
    print("Award forecast and observed MW-quarters", round(sub.expected_award_mw_quarters.sum(), 1),
          (sub.cap_up_mw_quarters+sub.cap_down_mw_quarters).sum())
    print("Computed seconds per date (median, max)",
          (chosen.feature_seconds+chosen.replay_seconds).agg(["median", "max"]).round(4).to_dict())
    print("Status", df.da_status.value_counts().to_dict(), df.capacity_choice.value_counts().to_dict(),
          "max endpoint error", df.terminal_error.max(), "repair fallbacks", df.repair_fallbacks.sum())
    print("DA and subsequent effects by delivery month in EUR")
    monthly = pd.DataFrame(dict(control=control.net_eur, linked=chosen.net_eur,
                                later=fixed.net_eur-control.net_eur, DA=chosen.net_eur-fixed.net_eur,
                                total=chosen.net_eur-control.net_eur))
    print(monthly.groupby(monthly.index.str[:7]).sum().round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    daily, controls, reference, record = load_verified(args.archive.resolve(), args.source)
    result = compare(daily, controls, reference)
    print(result[["branch", "scenario", "against", "net_eur", "delta_eur", "tail_eur",
                  "positive_months", "capture_min_pct", "capture_max_pct"]].round(2).to_string(index=False))
    diagnostics(daily, controls)
    if args.csv:
        result.to_csv(args.csv, index=False, mode="x", float_format="%.6f", lineterminator="\n")
