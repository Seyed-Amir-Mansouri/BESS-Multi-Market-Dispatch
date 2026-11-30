"""Use earlier timestamped trades as a price signal for IDA2 sizing."""

from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.rolling_continuous import archive_days, price_snapshot, read_tape


PRINT_RULES = ("print_median", "print_neighbors")
ARRIVAL_BUFFER = pd.Timedelta(minutes=5)


def merge_tapes(tapes):
    combined = {}
    for period in set().union(*(tape.keys() for tape in tapes)):
        stamps, prices, volumes = [np.concatenate(column) for column in zip(*(tape[period] for tape in tapes if period in tape), strict=True)]
        order = np.argsort(stamps, kind="stable")
        combined[period] = stamps[order], prices[order], volumes[order]
    return combined


def earlier_prints(study, paths):
    forecasts, audits = {}, []
    with ExitStack() as stack:
        sessions = {}
        for path in paths:
            archive = stack.enter_context(ZipFile(path))
            for date, member in archive_days(archive).items():
                older = sessions.get(date)
                if older is None or int(member.rsplit(".", 1)[1]) > int(older[1].rsplit(".", 1)[1]):
                    sessions[date] = archive, member
        for day in study.dates:
            timeline = pd.DatetimeIndex(study.sessions[day]["delivery_utc"])
            gate = pd.Timestamp(Market.IDA2.auction_gate(day.date())).tz_convert("UTC")
            cut = gate - ARRIVAL_BUFFER
            earlier = day - pd.Timedelta(days=1)
            sources = [sessions[d] for d in (earlier, day) if d in sessions]
            row = {"date": day.strftime("%Y-%m-%d"), "gate_utc": gate.isoformat(), "cutoff_utc": cut.isoformat(),
                   "known_quarters": 0}
            audits.append(row)
            if not sources:
                continue
            if len(sources) == 2 and sources[0][0] is sources[1][0]:
                tape, _ = read_tape(sources[1][0], sources[1][1], timeline, prior_session=sources[0][1])
            else:
                tape = merge_tapes([read_tape(book, member, timeline)[0] for book, member in sources])
            estimates, depth, times = price_snapshot(tape, np.zeros(len(timeline)), np.ones(len(timeline), dtype=bool),
                                                     cut, use_recent=True)
            if times:
                latest = max(times.values())
                if not latest < cut:
                    raise ValueError(f"{day:%Y-%m-%d}: a trade timestamp is too late for the IDA2 price snapshot")
                row.update(known_quarters=len(times), latest_trade_utc=latest.isoformat())
                forecasts[day] = timeline, estimates[:, 4], depth[:, 0], np.array(sorted(times))
            if (day - study.dates[0]).days % 14 == 0:
                print(f"Checked earlier IDA2 price signals through {day:%Y-%m-%d}", flush=True)
    return forecasts, audits


def price_change(median, printed, depth, known, smooth):
    gap = np.zeros(len(median))
    weight = np.zeros(len(median))
    gap[known] = np.clip(printed[known] - median[known], -35., 35.)
    weight[known] = .45 + .30 * np.clip(depth[known] / .75, 0., 1.)
    if not smooth:
        return weight * gap
    window = np.array([.1, .2, .4, .2, .1])
    weighted = np.convolve(gap * weight, window, mode="same")
    total = np.convolve(weight, window, mode="same")
    count = np.convolve((weight > 0.).astype(int), np.ones(len(window)), mode="same")
    estimate = np.divide(weighted, total, out=np.zeros_like(total), where=count >= 2.)
    return np.where(weight > 0., .7 * weight * gap + .25 * estimate, .40 * estimate)


def print_hooks(policy, study, day, forecast):
    signal = forecast.get(day)
    rows = study.stages[Market.IDA2][day][0]

    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        baseline = auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)
        if market != Market.IDA2 or signal is None:
            return baseline
        times, observed, depth, index = signal
        location = times.get_indexer(rows.index)
        if (location < 0).any():
            raise ValueError(f"{day:%Y-%m-%d}: continuous price signal does not align with IDA2 delivery")
        local = np.flatnonzero(np.isin(location, index))
        median = estimates[:, 4]
        smooth = policy == "print_neighbors"
        shift = price_change(median, observed[location], depth[location], local, smooth)
        recomputed = median + shift
        return recomputed + .25 * (scenarios - median) * (shift != 0.) if smooth else recomputed[None, :]

    return {"auction_scenario_policy": paths}
