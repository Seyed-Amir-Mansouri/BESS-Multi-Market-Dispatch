"""Calibrate the forecast error of the IDA2 trims the reviewer would actually choose."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.ida2_buyback_guard import MIN_GAIN_EUR
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_delivery_calibration import LABEL_DELAY_DAYS, MOVE, eligible_days
from experiments.ida2_learned_trim_review import MATCHED_SETTINGS, WINTER_DATES, load_menu
from experiments.ida2_replacement_attribution import choices, inventory_impact


BASE, MEDIAN, LOWER = POLICIES = "forecast_rank", "median_error_penalty", "lower_quartile_error_penalty"
MIN_LABEL_DAYS = 8
MAX_PENALTY_EUR = 25.


def trimmed_side(changes):
    sides = {np.sign(float(before)) for _, before, after in MOVE.findall(changes) if abs(float(after)) < abs(float(before))}
    if not sides:
        raise ValueError("Every eligible action must cut at least one original order")
    return "both" if len(sides) == 2 else "buy" if -1. in sides else "sell"


def directional_winners(frame):
    eligible = frame.loc[frame["forecast_all"].gt(MIN_GAIN_EUR) & frame["action"].ne("current")].copy()
    eligible["direction"] = eligible["changes"].map(trimmed_side)
    return eligible.loc[eligible.groupby(["date", "direction"])["forecast_all"].idxmax()].copy()


def score_winners(winners):
    rows = winners.copy()
    rows["forecast_error_eur"] = rows["settled_gain_eur"] - rows["forecast_all"]
    dates = pd.to_datetime(rows["date"])
    output = rows.loc[rows["date"].between(*DEVELOPMENT)].copy()
    output[BASE] = output["forecast_all"]
    output[MEDIAN] = 0.
    output[LOWER] = 0.
    output["earlier_label_days"] = 0
    output["latest_label_date"] = ""
    for (day, direction), group in output.groupby(["date", "direction"], sort=True):
        prior = rows.loc[eligible_days(dates, pd.Timestamp(day)) & rows["direction"].eq(direction)]
        output.loc[group.index, "earlier_label_days"] = len(prior)
        if len(prior) < MIN_LABEL_DAYS:
            continue
        output.loc[group.index, "latest_label_date"] = prior["date"].max()
        for variant, level in ((MEDIAN, .50), (LOWER, .25)):
            correction = np.clip(prior["forecast_error_eur"].quantile(level), -MAX_PENALTY_EUR, 0.)
            output.loc[group.index, variant] = group["forecast_all"] + correction
    return output.assign(window="ida2", changed_orders=output["changes"])


def run(args):
    winter, _, warm, winter_hash = load_menu(args.winter_attribution, args.winter_control_replay, WINTER_DATES)
    development, fixed, audit, development_hash = load_menu(args.attribution, args.control_replay, DEVELOPMENT)
    if not warm.get("winter_trim_labels") or any(warm[key] != audit[key] for key in MATCHED_SETTINGS):
        raise ValueError("Use winter and development alternatives with identical trading assumptions")
    frame = pd.concat([winter, development], ignore_index=True)
    winners = directional_winners(frame)
    ranked = score_winners(winners)
    daily = choices(ranked, POLICIES, "settled_gain_eur")
    totals = daily.groupby("information")["settled_gain_eur"].sum()
    forecast_menu = development.loc[development["forecast_all"].gt(MIN_GAIN_EUR)]
    hindsight = {label: float(rows.groupby("date")["settled_gain_eur"].max().clip(lower=0.).sum())
                 for label, rows in (("full_menu", development), ("forecast_above_minimum", forecast_menu),
                                     ("best_forecast_by_direction", ranked))}
    standalone = ranked.groupby("direction")["settled_gain_eur"].apply(lambda values: values.clip(lower=0.).sum())
    write_json(args.output / "summary.json", {"dates": list(DEVELOPMENT), "initial_history": list(WINTER_DATES),
               "minimum_earlier_label_days": MIN_LABEL_DAYS, "label_delay_days": LABEL_DELAY_DAYS,
               "maximum_penalty_eur": MAX_PENALTY_EUR, "market_settings": {key: audit[key] for key in MATCHED_SETTINGS},
               "winter_sources": winter_hash, "development_sources": development_hash,
               "forecast_winners": ranked.groupby("direction").size().to_dict(), "gain_eur": totals.to_dict(),
               "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"]),
               "best_choice_with_hindsight_eur": hindsight,
               "hindsight_gains_by_direction_eur": standalone.to_dict()})
    columns = ["date", "order", "action", "direction", "changes", "forecast_all", "settled_gain_eur", "earlier_label_days",
               "latest_label_date", *POLICIES]
    atomic_write(args.output / "scores.csv", ranked[columns].to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("attribution", "control-replay", "winter-attribution", "winter-control-replay", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    run(parser.parse_args())
