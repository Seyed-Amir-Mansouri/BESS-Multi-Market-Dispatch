"""Report matched prospective cash, downside, runtime, coverage and hindsight."""

import numpy as np
import pandas as pd

from bess_optimizer.auction_validation import write_json
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_report import monthly_and_market_cash, summary
from experiments.recovery_budget_report import tail_mean


KEYS = ["mode", "export_first"]
MARKET_COLUMNS = [f"cash_{market}" for market in MARKET_CASH_FIELDS]


def write_csv(output, name, data):
    atomic_write(output / f"{name}.csv", data.to_csv(index=False).encode())


def verify_cash_and_coverage(daily, availability):
    if (not daily.verified.eq(True).all() or not np.isfinite(daily[MARKET_COLUMNS + ["net_eur"]]).all().all()
            or not np.allclose(daily[MARKET_COLUMNS].sum(axis=1), daily.net_eur, atol=.02, rtol=0)):
        raise ValueError("The matched daily cash ledger is incomplete or does not settle")
    combined = daily.loc[daily["mode"].eq("all_markets")]
    for market, flag in (("Continuous", "continuous_available"), ("aFRR capacity", "afrr_available"),
                         ("aFRR energy", "afrr_available")):
        if (not combined[flag].eq(combined.date.map(availability[flag])).all()
                or not np.allclose(daily.loc[~daily[flag], f"cash_{market}"], 0., atol=.02, rtol=0)):
            raise ValueError(f"{market} scope or cash contradicts the shared availability ledger")


def conditions(daily):
    control = daily.loc[daily.variant.eq("current"), [*KEYS, "date", "net_eur"]].rename(columns={"net_eur": "control_eur"})
    paired = daily.merge(control, on=[*KEYS, "date"], validate="many_to_one")
    paired["gain_eur"] = paired.net_eur - paired.control_eur
    paired["day_ahead_spread"] = pd.cut(paired.day_ahead_spread_eur_mwh, [0., 50., 100., 200., np.inf], right=False,
                                       labels=["Below 50", "50 to under 100", "100 to under 200", "200 or more"])
    combined = paired.loc[paired["mode"].eq("all_markets")]
    groups = []
    for data, condition in ((paired, "day_ahead_spread"), (combined, "afrr_available"),
                            (combined, "continuous_available")):
        frame = data.groupby([*KEYS, "variant", condition], observed=True, as_index=False).agg(
            days=("date", "size"), intervals=("delivery_intervals", "sum"), net_eur=("net_eur", "sum"),
            gain_eur=("gain_eur", "sum"), worst_decile_eur=("net_eur", tail_mean),
            control_worst_decile_eur=("control_eur", tail_mean))
        groups.append(frame.rename(columns={condition: "level"}).assign(condition=condition))
    return pd.concat(groups, ignore_index=True)


def publish(output, daily, references, availability, scores, decisions, runtime, rehearsal):
    verify_cash_and_coverage(daily, availability)
    control = daily.loc[daily.variant.eq("current"), [*KEYS, "date", "net_eur"]]
    daily = daily.merge(control.rename(columns={"net_eur": "published_control_eur"}),
                        on=[*KEYS, "date"], validate="many_to_one")
    detail = pd.concat([summary(rows) for _, rows in daily.groupby("mode", sort=False)], ignore_index=True)
    report = detail.merge(references, on=KEYS, validate="many_to_one")
    for label, bound in (("low", "hindsight_feasible_eur"), ("high", "hindsight_upper_eur")):
        report[f"gap_{label}_eur"] = (report[bound] - report.net_eur).clip(lower=0.)
    positive = report.net_eur.gt(0.) & report.hindsight_feasible_eur.gt(0.)
    report["capture_low_percent"] = (100. * report.net_eur / report.hindsight_upper_eur).where(positive)
    report["capture_high_percent"] = (100. * report.net_eur / report.hindsight_feasible_eur).where(positive)
    report["strongest_month_share_percent"] = (100. * report.best_month_gain_eur / report.gain_eur.where(report.gain_eur.gt(0.)))
    report["planning_seconds"] = report.variant.map(runtime)
    monthly, markets = monthly_and_market_cash(daily)
    for name, data in (("performance", report), ("monthly", monthly), ("market_cash", markets), ("conditions", conditions(daily)),
                       ("forecast_accuracy", pd.DataFrame(scores)), ("screen_decisions", decisions), ("hindsight", references)):
        write_csv(output, name, data)
    combined = daily.loc[daily["mode"].eq("all_markets") & daily.variant.eq("current") & ~daily.export_first].set_index("date")
    coverage = availability.assign(delivery_intervals=combined.delivery_intervals)
    write_csv(output, "coverage", coverage.reset_index())
    intervals = coverage.delivery_intervals
    overlaps = coverage.continuous_available & coverage.afrr_available
    thresholds = []
    for row in report.loc[report.variant.eq("forward_cash_screen")].itertuples():
        thresholds.append({"mode": row.mode, "export_first": row.export_first,
                           "positive_paired_gain": bool(row.gain_eur > .01), "at_least_two_better_months": row.better_months >= 2,
                           "worst_decile_at_least_control": bool(row.worst_decile_gain_eur >= -.01)})
    write_json(output / "review.json", {"historical_rehearsal": rehearsal, "days": len(coverage),
               "auction_intervals": int(intervals.sum()), "continuous_days": int(coverage.continuous_available.sum()),
               "continuous_intervals": int(intervals.loc[coverage.continuous_available].sum()),
               "afrr_days": int(coverage.afrr_available.sum()), "afrr_intervals": int(intervals.loc[coverage.afrr_available].sum()),
               "overlap_days": int(overlaps.sum()), "overlap_intervals": int(intervals.loc[overlaps].sum()),
               "activation_cash_basis": "modeled plant response to public system indicators",
               "runtime_seconds": runtime, "prospective_thresholds": [] if rehearsal else thresholds,
               "approval_required_before_promotion": True})
