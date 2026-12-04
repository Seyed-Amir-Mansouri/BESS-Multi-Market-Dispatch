"""Verify and report the charge-matched calibration comparison."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_report import collect, monthly_and_market_cash, summary
from experiments.forecast_coordination_study import CALIBRATION, PLAN, ROOT


def collect_candidate(mode, baseline):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    paths = sorted((ROOT / mode).glob("*/daily.csv"))
    if not paths:
        raise ValueError(f"The charge-matched {mode} replay has no checkpoints")
    frames = []
    script = Path("experiments/forecast_coordination_study.py")
    controls = {str(path): fingerprint(path) for path in sorted((CALIBRATION / mode).glob("*/daily.csv"))}
    for path in paths:
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["mode"] != mode or manifest["plan_sha256"] != fingerprint(PLAN)
                or manifest["prepared_audit_sha256"] != fingerprint(CALIBRATION / "prepared" / "audit.json")
                or manifest["source_sha256"] != fingerprint(script) or manifest["controls"] != controls
                or any(fingerprint(Path(file)) != digest for file, digest in manifest["replay_sources"].items())):
            raise ValueError("The charge-matched replay has different sources or assumptions")
        block = pd.read_csv(path)
        days = pd.DatetimeIndex(pd.to_datetime(block.date.unique())).sort_values()
        if not days.equals(pd.date_range(*manifest["dates"])):
            raise ValueError("A charge-matched replay block is incomplete")
        frames.append(block)
    keys = ["date", "export_first"]
    data = pd.concat(frames, ignore_index=True).set_index(keys).sort_index()
    control = baseline.loc[baseline.variant.eq("current")].set_index(keys).sort_index()
    if (not data.index.equals(control.index) or not data.index.is_unique or not data.verified.eq(True).all()
            or not data.variant.eq(plan["variant"]).all() or not data["mode"].eq(mode).all()):
        raise ValueError("Only the full paired set of verified charge-matched cases can be reported")
    if (not np.allclose(data.published_control_eur, control.net_eur, atol=.02, rtol=0)
            or not np.allclose(data[["opening_soc_mwh", "closing_soc_mwh"]],
                               control[["opening_soc_mwh", "closing_soc_mwh"]], atol=1e-6, rtol=0)):
        raise ValueError("The charge-matched replay did not preserve each day's inventory or paired control")
    cash = data[[f"cash_{market}" for market in MARKET_CASH_FIELDS]]
    if not np.isfinite(cash).all().all() or not np.allclose(cash.sum(axis=1), data.net_eur, atol=.02, rtol=0):
        raise ValueError("The charge-matched replay cash does not reconcile")
    if mode == "all_markets":
        if (not data.fully_delivered.eq(True).all() or not data.afrr_available.equals(control.afrr_available)
                or not data.continuous_available.equals(control.continuous_available)):
            raise ValueError("The charge-matched replay has failed reserve delivery or changed market coverage")
    return data.reset_index()


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    parts = []
    for mode, window in (("auctions", "annual_dates"), ("all_markets", "joint_validation_dates")):
        baseline = collect(mode, *plan[window])
        parts.append(pd.concat([baseline.loc[baseline.variant.isin(["current", "da_recent"])],
                                collect_candidate(mode, baseline)], ignore_index=True))
    data = pd.concat(parts, ignore_index=True)
    result = pd.concat([summary(part) for part in parts], ignore_index=True)
    monthly, markets = monthly_and_market_cash(data)
    output = Path("docs/forecast-coordination-results.md")
    candidate = result.loc[result.variant.eq(plan["variant"])]
    passed = candidate.gain_eur.gt(.02).all() and candidate.worst_decile_gain_eur.ge(-.02).all()
    verdict = ("The charge-matched policy improved net profit and preserved worst-decile performance in both scopes."
               if passed else "The charge-matched policy failed at least one of the paired profit or worst-decile checks.")
    lines = ["# Charge-matched forecast calibration", "",
             "The candidate uses recent day-ahead price calibration while preserving the original two-day strategy's "
             "charge target at every delivery-day boundary. The control target is available at the same day-ahead gate. "
             "Intraday, continuous and reserve policies keep their original decision models and protections.", "",
             "| Scope | Policy | Export first | Net EUR | Gain EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in result.itertuples():
        lines.append(f"| {row.mode} | {row.variant} | {row.export_first} | {row.net_eur:,.2f} | {row.gain_eur:+,.2f} | "
                     f"{row.worst_decile_eur:,.2f} | {row.better_months} / {row.worse_months} | {row.seconds:,.1f} |")
    lines += ["", verdict, "",
              "These are historical development comparisons on the registered calibration windows. See the "
              "[registered plan](forecast-coordination-plan.json), [monthly results](forecast-coordination-results-monthly.csv) "
              "and [market cash](forecast-coordination-results-markets.csv). Default change requires the "
              "[prospective evaluation](pilot-validation-plan.md) and owner approval.", ""]
    atomic_write(output, "\n".join(lines).encode("utf-8"))
    atomic_write(output.with_suffix(".csv"), result.to_csv(index=False).encode("utf-8"))
    atomic_write(output.with_name(f"{output.stem}-monthly.csv"), monthly.to_csv(index=False).encode("utf-8"))
    atomic_write(output.with_name(f"{output.stem}-markets.csv"), markets.to_csv(index=False).encode("utf-8"))
    print(result[["mode", "variant", "export_first", "net_eur", "gain_eur", "worst_decile_gain_eur"]].to_string(index=False))


if __name__ == "__main__":
    main()
