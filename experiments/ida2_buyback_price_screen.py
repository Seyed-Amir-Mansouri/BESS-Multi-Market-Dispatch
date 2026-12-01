"""Check whether earlier trade prices help predict IDA3 quote acceptance at the IDA2 gate."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import auction_quote_limits, price_fill_fraction
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END
from experiments.ida2_curve_replay import START
from experiments.ida2_forward_spread import prepared_forward
from experiments.ida2_market_prints import earlier_prints, price_change


def implied_buy_acceptance(quotes, quantiles):
    result = []
    for quote, prices in zip(quotes, quantiles, strict=True):
        # Average the left and right CDF limits at an atom in the price distribution.
        values, first, counts = np.unique(prices, return_index=True, return_counts=True)
        midpoint = (QUANTILES[first] + QUANTILES[first + counts - 1]) / 2.
        result.append(np.interp(quote, values, midpoint, left=0., right=1.))
    return np.asarray(result)


def screen_day(study, day, forecast, observations):
    rows, quantiles, inputs = forecast
    gate = pd.Timestamp(Market.IDA2.auction_gate(day.date()))
    if not rows["gate"].eq(gate).all() or "ida2_known_spread" in rows:
        raise ValueError("IDA3 bid forecasts must be available at the IDA2 gate")
    if inputs is None:
        return []
    actual = rows["ida_price"].to_numpy()
    good = rows["ida_status"].eq("cleared").to_numpy() & rows["ida_published_at"].notna().to_numpy() & np.isfinite(actual)
    quote, _ = auction_quote_limits(quantiles, study.auction)
    correct = price_fill_fraction(quote - actual, study.auction.marginal_fill)
    base = implied_buy_acceptance(quote, quantiles)
    comparisons = []
    for window, observation in observations.items():
        timeline, prices, depth, known = observation
        locations = timeline.get_indexer(rows.index)
        if (locations < 0).any():
            raise ValueError("IDA3 and earlier trade records must align by delivery quarter")
        observed = np.isin(locations, known)
        score = observed & good
        if not score.any():
            continue
        shift = price_change(quantiles[:, 4], prices[locations], depth[locations], np.flatnonzero(observed), window == "short")
        moved = implied_buy_acceptance(quote, quantiles + shift[:, None])
        comparisons.append(pd.DataFrame({"date": day.strftime("%Y-%m-%d"), "delivery_utc": rows.index[score],
                            "window": window, "evening": rows["quarter"].to_numpy()[score] >= 80,
                            "actual_eur_mwh": actual[score], "original_eur_mwh": quantiles[score, 4],
                            "with_trades_eur_mwh": quantiles[score, 4] + shift[score], "fixed_quote_eur_mwh": quote[score],
                            "actual_quote_acceptance": correct[score], "original_acceptance": base[score],
                            "with_trades_acceptance": moved[score]}))
    return comparisons


def measures(rows):
    if rows.empty:
        return {"quarters": 0, "days": 0}
    return {"quarters": len(rows), "days": int(rows["date"].nunique()),
            **{name: {"mae_eur_mwh": float((rows["actual_eur_mwh"] - rows[f"{name}_eur_mwh"]).abs().mean()),
                      "brier": float((rows["actual_quote_acceptance"] - rows[f"{name}_acceptance"]).pow(2).mean())}
               for name in ("original", "with_trades")}}


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    prepared, later = prepared_forward(study, START, DESIGN_END)
    prints, audit = earlier_prints(study, args.print_archives)
    rows = [table for day, snapshots in prints.items() for table in screen_day(study, day, later[day], snapshots)]
    if not rows:
        raise ValueError("No eligible earlier trade observations overlap confirmed outcomes")
    data = pd.concat(rows, ignore_index=True)
    fields = {window: {"all": measures(group), "evening": measures(group.loc[group["evening"]]),
                       "months": {month: measures(days) for month, days in group.groupby(group["date"].str[:7])}}
              for window, group in data.groupby("window")}
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "archive_sha256": [fingerprint(path) for path in args.print_archives],
               "published_price_history": prepared[-1]["published_history"], "trade_cutoff_audit": audit,
               "historical_live_receipt_verified": False, "conditional_price_results": fields})
    atomic_write(args.output / "quote_acceptance.csv", data.to_csv(index=False).encode())
    print(fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--print-archives", type=Path, nargs="+", required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
