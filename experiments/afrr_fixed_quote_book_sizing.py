"""Estimate capacity receipts by offered MW while preserving the original bid quote."""

from dataclasses import replace

import numpy as np

from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.market import MADRID
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, MIN_BOOKS, Offer
from bess_optimizer.reserve_commitment import ReserveCommitment


CHARGE_CHECK_FAILED = "Independent charge check failed the reserve and recovery limits"
VALIDATION_BOOK_DAYS = 10
CAPACITY_FIELDS = ("reserve_up_mw", "reserve_down_mw")
PARTIAL_SIZE_FRACTIONS = (.25, .5, .75)


def checked_size_bid(build, solver):
    """Retry a rejected sizing result without widening the independent charge check."""
    try:
        result = build()
        note = "regular solve"
    except RuntimeError as error:
        if str(error) != CHARGE_CHECK_FAILED:
            raise
        if solver[0] != "gurobi":
            return None, "bid failed the independent charge check"
        options = solver[1].options
        tighter = {"FeasibilityTol": 1e-9, "IntFeasTol": 1e-9}
        previous = {name: options.get(name) for name in tighter}
        try:
            options.update(tighter)
            result = build()
            note = "passed independent charge check after tighter solve"
        except RuntimeError as retry:
            if str(retry) != CHARGE_CHECK_FAILED:
                raise
            return None, "bid failed the independent charge check after tighter solve"
        finally:
            for name, value in previous.items():
                if value is None:
                    options.pop(name, None)
                else:
                    options[name] = value
    status = result[2]["solver_status"]
    if status not in {"optimal", "time limit with a bid"}:
        return None, status
    return result, note


def fixed_quote_scenarios(books, market_quantiles, quote, sizes, *, nominal_mw=None):
    order = np.argsort([book.clearing_price for book in books], kind="stable")
    ranks = (np.arange(len(books)) + .5) / len(books)
    anchors = np.maximum(.01, np.interp(ranks, QUANTILES, market_quantiles))
    ordered = [books[index] for index in order]
    if nominal_mw is not None:
        # Preserve the earlier book's calibrated price scale and move the clearing volume on that curve.
        ordered = [replace(book, target_mw=nominal_mw) for book in ordered]
    return order, np.asarray([book.offers(anchor, quote, sizes) for book, anchor in zip(ordered, anchors, strict=True)])


def day_ahead_weighted_mean(scenarios, historical_prices, current_price):
    # Keep half the weight across all earlier books and half on the closest third by clearing price.
    nearest = np.argsort(np.abs(np.asarray(historical_prices) - current_price), kind="stable")[: (len(scenarios) + 2) // 3]
    return .5 * scenarios.mean(axis=0) + .5 * scenarios[nearest].mean(axis=0)


def fixed_quote_options(books, market_quantiles, quote, maximum_mw, *, day_ahead_context=None):
    sizes = np.arange(1, int(maximum_mw) + 1)
    order, scenarios = fixed_quote_scenarios(books, market_quantiles, quote, sizes)
    if day_ahead_context is None:
        fills, payments = scenarios.mean(axis=0)
    else:
        current_price, historical_prices = day_ahead_context
        fills, payments = day_ahead_weighted_mean(scenarios, np.asarray(historical_prices)[order], current_price)
    smaller_cash = np.r_[0., np.maximum.accumulate(payments[:-1])] if len(sizes) else np.array([])
    keep = payments > smaller_cash + 1e-8
    return tuple(Offer(int(mw), quote, float(fill), float(cash))
                 for mw, fill, cash in zip(sizes[keep], fills[keep], payments[keep], strict=True))


def earlier_books(books, timeline):
    delivery = timeline[0].tz_convert(MADRID).date()
    return [(date, values) for date, values in sorted(books.items())
            if CURVE_DELAY_DAYS <= (delivery - date).days <= CURVE_LOOKBACK_DAYS]


def validate_size_change(validation, timeline, market_forecast, original, proposed):
    """Score paired bid changes on earlier complete books withheld from size selection."""
    old_mw = original.loc[timeline, list(CAPACITY_FIELDS)].to_numpy(dtype=int)
    new_mw = proposed.loc[timeline, list(CAPACITY_FIELDS)].to_numpy(dtype=int)
    changed = np.argwhere(old_mw != new_mw)
    if not len(changed):
        return {"validated": False, "reason": "unchanged quantities", "books": 0}

    local = timeline.tz_convert(MADRID)
    sides = ("up", "down")
    products = [(local[t].hour * 4 + local[t].minute // 15, sides[side]) for t, side in changed]
    complete = [book for _, book in validation if all(key in book for key in products)]
    if len(complete) < MIN_BOOKS:
        return {"validated": False, "reason": "insufficient complete validation books", "books": len(complete)}

    changes = np.zeros(len(complete))
    ranks = (np.arange(len(complete)) + .5) / len(complete)
    for (period, side), key in zip(changed, products, strict=True):
        books = [book[key] for book in complete]
        order = sorted(range(len(books)), key=lambda index: books[index].clearing_price)
        quantiles = market_forecast.loc[timeline[period], list(CAPACITY_QUANTILE_FIELDS[side])].to_numpy(dtype=float)
        anchors = np.maximum(.01, np.interp(ranks, QUANTILES, quantiles))
        quote = round(float(original.at[timeline[period], PRICE_FIELDS[side]]), 2)
        sizes = np.array([old_mw[period, side], new_mw[period, side]])
        active = sizes > 0
        for index, anchor in zip(order, anchors, strict=True):
            receipts = np.zeros(2)
            _, priced_receipts = books[index].offers(anchor, quote, sizes[active])
            receipts[active] = priced_receipts
            changes[index] += receipts[1] - receipts[0]

    weights = np.clip(len(changes) / 3 - np.arange(len(changes)), 0., 1.)
    downside = float(weights @ np.sort(changes) / weights.sum())
    expected = float(changes.mean())
    accepted = bool(expected > .02 and downside >= -.02)
    return {"validated": accepted, "reason": "passed capacity cash check" if accepted else "failed capacity cash check",
            "books": len(complete), "mean_capacity_gain_eur": expected, "worst_third_capacity_gain_eur": downside}


def validated_size_bids(validation, timeline, prices, original, proposed, position, battery, duty, recovery_start,
                        *, try_partial=False):
    full = validate_size_change(validation, timeline, prices, original, proposed)
    if full["validated"]:
        return proposed, {**full, "size_change_fraction": 1.}
    if not try_partial or full["reason"] == "unchanged quantities":
        return original, {**full, "size_change_fraction": 0.}

    old_mw = original[list(CAPACITY_FIELDS)].to_numpy(dtype=int)
    difference = proposed[list(CAPACITY_FIELDS)].to_numpy(dtype=int) - old_mw
    best_bid, best = original, {**full, "size_change_fraction": 0.}
    for fraction in PARTIAL_SIZE_FRACTIONS:
        amounts = old_mw + np.trunc(fraction * difference).astype(int)
        if np.array_equal(amounts, old_mw):
            continue
        commitment = ReserveCommitment(amounts[:, 0], amounts[:, 1], 1, 2., repeat_fractions=duty,
                                       combine_full_call=True, mode_specific_efficiency=True)
        if not commitment.baseline_is_feasible(position, np.full(len(timeline), .25), battery, recovery_start, None):
            continue
        candidate = original.assign(**{field: amounts[:, i] for i, field in enumerate(CAPACITY_FIELDS)})
        result = validate_size_change(validation, timeline, prices, original, candidate)
        if result["validated"] and (not best["validated"] or result["mean_capacity_gain_eur"] > best["mean_capacity_gain_eur"]):
            best_bid, best = candidate, {**result, "size_change_fraction": fraction}
    return best_bid, best


def fixed_quote_menu(books, timeline, market_forecast, fixed_quotes, limits, recovery_start, *, downward_day_ahead=None):
    local = timeline.tz_convert(MADRID)
    history = earlier_books(books, timeline)
    if len(history) < MIN_BOOKS:
        return None
    forecasts = np.stack([market_forecast.loc[timeline, list(fields)].to_numpy(dtype=float)
                          for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
    quotes = fixed_quotes.loc[timeline, list(PRICE_FIELDS)].to_numpy(dtype=float)
    if not np.isfinite(forecasts).all() or not np.isfinite(quotes).all() or np.any(np.diff(forecasts, axis=2) < 0.):
        raise ValueError("Fixed-price sizing requires finite, ordered forecasts and one quote per direction and quarter")
    options = {}
    for t, stamp in enumerate(local):
        quarter = stamp.hour * 4 + stamp.minute // 15
        for side, direction in enumerate(("up", "down")):
            key = t, side
            options[key] = ()
            if t >= recovery_start:
                continue
            earlier = [values[quarter, direction] for _, values in history if (quarter, direction) in values]
            if len(earlier) < MIN_BOOKS:
                return None
            context = None
            if direction == "down" and downward_day_ahead:
                current = downward_day_ahead.get(local[0].date(), {}).get(quarter)
                matches = [(values[quarter, direction], downward_day_ahead[date][quarter]) for date, values in history
                           if (quarter, direction) in values and quarter in downward_day_ahead.get(date, {})]
                if current is not None and len(matches) >= MIN_BOOKS:
                    earlier, known_prices = zip(*matches, strict=True)
                    context = current, known_prices
            options[key] = fixed_quote_options(earlier, forecasts[t, side], round(float(quotes[t, side]), 2), limits[side],
                                               day_ahead_context=context)
    return options
