"""Find which forecast components hide profitable IDA2 reductions in development."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import ridge_fit
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.ida2_buyback_guard import MIN_GAIN_EUR
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_delivery_calibration import (
    CORRECTION_WEIGHT, LABEL_DELAY_DAYS, MAX_CORRECTION_EUR, MIN_HISTORY_DAYS, RIDGE_PENALTY, eligible_days,
)
from experiments.ida2_directional_error_review import trimmed_side
from experiments.ida2_learned_trim_review import MATCHED_SETTINGS, WINTER_DATES, build_features, load_menu
from experiments.ida2_replacement_attribution import choices, inventory_impact
from experiments.ida2_value_waterfall import COMPONENTS


FORECAST, ROOT, DELIVERY, ALL = PROBES = "forecast_all", "known_root", "known_root_and_delivery", "all_known"
ROOT_CAL, LATE_CAL, BOTH_CAL = CORRECTED = "calibrated_ida2", "calibrated_later_cash", "calibrated_all_cash"
ERROR_COMPONENTS = ("ida2_cash", "imbalance_cash", "ida3_response")


def calibrated_forecasts(frame):
    features = build_features(frame)
    direction = frame["changes"].map(trimmed_side)
    features["cuts_buys"] = direction.ne("sell").astype(float)
    features["cuts_sales"] = direction.ne("buy").astype(float)
    design = features.to_numpy(dtype=float)
    target = np.column_stack([frame[f"actual_{name}"] - frame[f"predicted_{name}"] for name in ERROR_COMPONENTS])
    dates = pd.to_datetime(frame["date"])
    daily = frame.loc[frame["date"].between(*DEVELOPMENT)].copy()
    for case in CORRECTED:
        daily[case] = daily[FORECAST]
    audits = {}
    for date, rows in daily.groupby("date", sort=True):
        ready = eligible_days(dates, pd.Timestamp(date)).to_numpy()
        training = frame.loc[ready, "date"]
        if training.nunique() < MIN_HISTORY_DAYS:
            continue
        weights = 1. / training.map(training.value_counts()).to_numpy(dtype=float)
        scale = np.sqrt(weights / weights.mean())
        earlier = design[ready] * scale[:, None]
        positions = frame.index.get_indexer(rows.index)
        errors = [design[positions] @ ridge_fit(earlier, values[ready] * scale, RIDGE_PENALTY) for values in target.T]
        root, late = CORRECTION_WEIGHT * np.clip([errors[0], errors[1] + errors[2]], -MAX_CORRECTION_EUR, MAX_CORRECTION_EUR)
        daily.loc[rows.index, list(CORRECTED)] = rows[FORECAST].to_numpy()[:, None] + np.column_stack((root, late, root + late))
        audits[date] = {"days": int(training.nunique()), "rows": len(training), "last_delivery": training.max()}
    return daily, audits


def run(args):
    early, _, warm, history_hash = load_menu(args.winter_attribution, args.winter_control_replay, WINTER_DATES)
    development, control, audit, development_hash = load_menu(args.attribution, args.control_replay, DEVELOPMENT)
    if not warm.get("winter_trim_labels") or any(warm[key] != audit[key] for key in MATCHED_SETTINGS):
        raise ValueError("The earlier labels must match the development asset, order caps and cash assumptions")
    frame = pd.concat([early, development], ignore_index=True)
    ranked, training = calibrated_forecasts(frame.loc[frame["action"].ne("current")])
    ranked = ranked.assign(window="ida2", changed_orders=ranked["changes"])
    wanted = ranked.loc[ranked.groupby("date")["settled_gain_eur"].idxmax()]
    omitted = wanted.loc[wanted["settled_gain_eur"].gt(.02) & wanted[FORECAST].le(MIN_GAIN_EUR)]
    cash_columns = [f"{stage}_{part}" for stage in ("predicted", "conditional", "actual") for part in COMPONENTS]
    ceiling = {case: float(ranked.loc[ranked[case].gt(MIN_GAIN_EUR)].groupby("date")["settled_gain_eur"].max().clip(lower=0.).sum())
               for case in (*PROBES, *CORRECTED)}
    daily = choices(ranked, (*PROBES, *CORRECTED), "settled_gain_eur")
    totals = daily.groupby("information")["settled_gain_eur"].sum()
    write_json(args.output / "summary.json", {"dates": list(DEVELOPMENT), "history": list(WINTER_DATES), "earliest_training_days": MIN_HISTORY_DAYS,
               "label_delay_days": LABEL_DELAY_DAYS, "correction_weight": CORRECTION_WEIGHT, "maximum_correction_eur": MAX_CORRECTION_EUR,
               "ridge_penalty": RIDGE_PENALTY, "source_files": {"history": history_hash, "development": development_hash}, "training": training,
               "omitted_winners": len(omitted), "omitted_winner_gain_eur": float(omitted["settled_gain_eur"].sum()),
               "omitted_winner_mean_components_eur": omitted[cash_columns].mean().to_dict(), "eligible_menu_hindsight_eur": ceiling,
               "gain_eur": totals.to_dict(), "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                                                  for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, control["net_with_inventory_eur"])})
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "omitted_winners.csv", omitted[["date", "order", "action", "changes", "settled_gain_eur", *PROBES, *cash_columns]].to_csv(index=False).encode())
    print(totals.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("attribution", "control-replay", "winter-attribution", "winter-control-replay", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    run(parser.parse_args())
