"""Use quarter-hour confidence weights when support for the nearest matches is weak."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END, PRIMARY_DATES
from experiments.auction_timing_confidence import CONTROL, GATED, score, source_fingerprint, target_checks
from experiments.auction_timing_fallback import PERIOD, choose_settlements, code_fingerprint as fallback_fingerprint, decision_signals
from experiments.auction_timing_neighborhood import code_fingerprint as neighborhood_fingerprint


POLICY = "nearest_confidence_mix"
NEAREST = "nearest_neighbors"


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + fallback_fingerprint().encode() + neighborhood_fingerprint().encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("confidence", "neighborhood", "selection"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    conf = read_json(args.confidence / "timing_confidence_comparison.json")
    nearest = read_json(args.neighborhood / "timing_neighborhood_comparison.json")
    for key in ("dates", "days", "markets", "control_settings", "market_inputs_sha256", "control_daily_sha256", "overnight_bounds_mwh",
                "submission_audit", "perfect_foresight_eur"):
        if conf[key] != nearest[key]:
            raise ValueError(f"The paired replays differ in {key}")
    if conf["submission_audit"] != "partial_fill_extrema":
        raise ValueError("The replays need verified auction executions")
    signals = decision_signals(args.confidence)["period_strength"]
    day_first, day_last = conf["dates"]
    if args.freeze:
        if [day_first, day_last] != ["2026-03-01", DESIGN_END]:
            raise ValueError("Freeze choices on the March–April development period")
        first_month = signals.loc[signals.index < "2026-04-01"]
        cutoff = float(first_month.quantile(.25))
    else:
        selection = read_json(args.selection)
        if (args.output is None or day_first <= selection["development_dates"][-1] or selection["code_sha256"] != code_fingerprint()
                or conf["code_sha256"] != source_fingerprint() or nearest["code_sha256"] != neighborhood_fingerprint()):
            raise ValueError("Choose frozen settings and complete later replays")
        cutoff = selection["cutoff"]
    daily = pd.read_csv(args.neighborhood / "daily.csv")
    source = pd.read_csv(args.confidence / "daily.csv")
    first_control = daily.loc[daily["policy"].eq(CONTROL)].set_index("date").sort_index()
    second_control = source.loc[source["policy"].eq(CONTROL)].set_index("date").reindex(first_control.index)
    np.testing.assert_allclose(first_control[["net_eur", "net_with_inventory_eur"]],
                               second_control[["net_eur", "net_with_inventory_eur"]], atol=.02, rtol=0.)
    second_rule = daily.loc[daily["policy"].eq(NEAREST)].assign(policy=GATED)
    mix = choose_settlements(pd.concat([first_control.reset_index().assign(policy=CONTROL), source.loc[source["policy"].eq(PERIOD)],
                                        second_rule]), signals, cutoff)
    mix = mix.assign(policy=POLICY, selected_rule=mix["selected_rule"].replace({GATED: NEAREST}))
    compared = pd.concat([daily, mix], ignore_index=True)
    metrics = score(compared, conf["perfect_foresight_eur"])
    result = metrics[POLICY]
    if args.freeze:
        if result["positive_months_vs_fixed"] != 2 or result["worst_days_change_vs_fixed_eur"] < 0.:
            raise ValueError("The mixed rule failed development consistency or downside")
        write_json(args.selection, {"policy": POLICY, "cutoff": cutoff, "quantile": .25, "development_dates": conf["dates"],
                                    "code_sha256": code_fingerprint(),
                                    **{field: result[field] for field in ("gain_vs_fixed_eur", "monthly_gain_vs_fixed_eur",
                                                                         "worst_days_change_vs_fixed_eur")}})
        return
    checks = {POLICY: target_checks(result)} if (day_first, day_last) == PRIMARY_DATES else {}
    write_json(args.output / "timing_mix_comparison.json", {**nearest, "mix_selection": selection, "results": metrics, "targets": checks})
    atomic_write(args.output / "daily.csv", compared.to_csv(index=False).encode())
    print(f"Mixed rule: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    main()
