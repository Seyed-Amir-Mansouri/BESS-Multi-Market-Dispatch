"""Screen pre-IDA2 signals for the price of residual overnight charge recovery."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, gate_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import parse_csv_source, read_source
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END
from experiments.ida2_curve_replay import START


SETTLEMENT = ["imbalance_up", "imbalance_down"]
CONTEXT = ["late_da", "late_da_vs_day", "da_range", "late_ida1_spread", "ida1_shift_vs_day", "weekend"]
QUARTERS = [92, 93, 94, 95]
QUANTILES = np.array([.10, .50, .90])
FLOOR_SCALE = np.array([15., 12., 20., 4., 4., 1.])
WARMUP = "2025-11-01"
PUBLICATION_BUFFER_DAYS = 3


def published_context(auctions, last=DESIGN_END):
    """Include a context day only when DA and IDA1 were confirmed before IDA2."""
    data = auctions.loc[auctions["market"].isin((Market.DAY_AHEAD, Market.IDA1))].copy()
    data["date"] = pd.to_datetime(data["delivery_date"]).dt.normalize()
    data = data.loc[data["date"].between(WARMUP, last) & data["duration_minutes"].eq(15)].copy()
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    data["deadline"] = gate_times(data["date"], Market.IDA2)
    prices = []
    for market, label in ((Market.DAY_AHEAD, "da"), (Market.IDA1, "ida1")):
        rows = data.loc[data["market"].eq(market)].copy()
        issue = confirmed_issues(rows["volume_report_issued_at"], gate_times(rows["date"], market))
        valid = rows["status"].eq("cleared") & issue.lt(rows["deadline"]) & np.isfinite(rows["price_eur_mwh"])
        rows[label] = rows["price_eur_mwh"].where(valid)
        prices.append(rows.set_index(["date", "delivery_utc"])[label])
    panel = pd.concat(prices, axis=1).reset_index().sort_values("delivery_utc")
    periods = panel["delivery_utc"].dt.tz_convert(MADRID)
    panel["quarter"] = periods.dt.hour * 4 + periods.dt.minute // 15
    panel["ida1_spread"] = panel["ida1"] - panel["da"]
    context = []
    for date, rows in panel.groupby("date", sort=True):
        periods = pd.DatetimeIndex(Market.IDA2.periods(date.date()))
        if not pd.DatetimeIndex(rows["delivery_utc"]).equals(periods) or rows[["da", "ida1"]].isna().any().any():
            continue
        late = rows.loc[rows["quarter"].isin(QUARTERS)]
        if late["quarter"].tolist() != QUARTERS:
            continue
        da, spread = rows["da"], rows["ida1_spread"]
        context.append({"date": date, "late_da": late["da"].mean(), "late_da_vs_day": late["da"].mean() - da.mean(),
                        "da_range": da.quantile(.9) - da.quantile(.1), "late_ida1_spread": late["ida1_spread"].mean(),
                        "ida1_shift_vs_day": late["ida1_spread"].mean() - spread.mean(), "weekend": float(date.weekday() >= 5)})
    return pd.DataFrame(context, columns=["date", *CONTEXT]).set_index("date"), panel


def signed_spreads(panel, settlement):
    """Join target prices only after constructing the pre-gate context."""
    prices = settlement[["delivery_utc", *SETTLEMENT]].copy()
    prices["delivery_utc"] = pd.to_datetime(prices["delivery_utc"], utc=True, format="mixed")
    late = panel.loc[panel["quarter"].isin(QUARTERS) & panel["da"].notna()]
    late = late.merge(prices, on="delivery_utc", validate="one_to_one")
    late[SETTLEMENT] = late[SETTLEMENT].sub(late["da"], axis=0)
    late = late.loc[np.isfinite(late[SETTLEMENT]).all(axis=1)]
    return late.pivot(index="date", columns="quarter", values=SETTLEMENT).dropna()


def weighted_quantiles(values, weights):
    result = []
    for column in values.T:
        order = np.argsort(column, kind="stable")
        sorted_weights = weights[order]
        centers = (np.cumsum(sorted_weights) - .5 * sorted_weights) / sorted_weights.sum()
        result.append(np.interp(QUANTILES, centers, column[order]))
    return np.array(result)


def forecasts_for_day(date, spreads, context):
    eligible = spreads.loc[date - pd.Timedelta(days=120):date - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS)]
    recent = eligible.loc[date - pd.Timedelta(days=31):]
    if len(recent) < 10:
        return None
    predictions = {
        "trailing": weighted_quantiles(recent.to_numpy(), np.ones(len(recent))),
        "longer_history": weighted_quantiles(eligible.to_numpy(), np.ones(len(eligible))),
    }
    analog_dates = eligible.index.intersection(context.index)
    if date in context.index and len(analog_dates) >= 20:
        signals = context.loc[analog_dates, CONTEXT].to_numpy()
        scale = np.maximum(np.quantile(signals, .8, axis=0) - np.quantile(signals, .2, axis=0), FLOOR_SCALE)
        difference = (signals - context.loc[date, CONTEXT].to_numpy()) / scale
        distance = np.mean(np.square(np.clip(difference, -5., 5.)), axis=1)
        age = (date - analog_dates).days.to_numpy()
        log_weight = -3. * distance - age / 45.
        weights = np.exp(log_weight - log_weight.max())
        weights = .8 * weights / weights.sum() + .2 / len(weights)
        predictions["earlier_auction_analogs"] = weighted_quantiles(eligible.loc[analog_dates].to_numpy(), weights)
    return predictions, eligible.index[-1], int(len(analog_dates))


def score_predictions(frame):
    score = {}
    for policy, rows in frame.groupby("policy"):
        observed = rows["observed"].to_numpy()
        forecast = rows[["low", "median", "high"]].to_numpy()
        errors = observed[:, None] - forecast
        score[policy] = {"observations": len(rows), "pinball_eur_mwh": float(np.maximum(QUANTILES * errors, (QUANTILES - 1.) * errors).mean()),
                         "median_mae_eur_mwh": float(np.abs(errors[:, 1]).mean()),
                         "coverage": float(((errors[:, 0] >= 0.) & (errors[:, 2] <= 0.)).mean())}
    return score


def run(auctions, esios, output):
    context, panel = published_context(parse_csv_source(read_source(auctions)[0], auctions))
    spread = signed_spreads(panel, parse_csv_source(read_source(esios)[0], esios))
    records = []
    for date in spread.loc[START:DESIGN_END].index:
        result = forecasts_for_day(date, spread, context)
        if result is None:
            continue
        predictions, last, analogs = result
        observed = spread.loc[date]
        for policy, forecast in predictions.items():
            for (direction, quarter), value, (low, median, high) in zip(spread.columns, observed, forecast, strict=True):
                records.append({"date": date, "policy": policy, "direction": direction, "quarter": int(quarter),
                                "latest_target_day": last, "eligible_analogs": analogs, "observed": value,
                                "low": low, "median": median, "high": high})
    frame = pd.DataFrame(records)
    common = frame.loc[frame["date"].isin(frame.loc[frame["policy"].eq("earlier_auction_analogs"), "date"])]
    results = {"dates": [START, DESIGN_END], "common_days": common["date"].nunique(),
               "publication_buffer_days": PUBLICATION_BUFFER_DAYS, "market_sha256": fingerprint(auctions),
               "imbalance_sha256": fingerprint(esios), "late_hour": score_predictions(common),
               "last_quarter": score_predictions(common.loc[common["quarter"].eq(95)]),
               "monthly": {date: score_predictions(rows) for date, rows in common.groupby(common["date"].dt.strftime("%Y-%m"))}}
    atomic_write(output / "forecasts.csv", frame.to_csv(index=False).encode())
    write_json(output / "summary.json", results)
    print(pd.DataFrame(results["last_quarter"]).T.round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("auctions", "esios", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    run(args.auctions, args.esios, args.output)


if __name__ == "__main__":
    main()
