"""Reproduce the standalone scheduled mFRR comparison with independent replay checks."""

import argparse
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments import mfrr_scheduled_replay as market
from experiments import recovery_cohort as cohort
from experiments import recovery_mfrr_standalone as standalone


OUT = cohort.OUT / "mfrr-standalone-v1"
SCENARIOS = ("depth", "half_depth", "competitive")
GROUP = ["policy", "power", "limit", "execution"]
TOTAL = ["up_mwh", "down_mwh", "up_eur", "down_eur", "imbalance_eur", "wear_eur", "net_eur",
         "transfer_eur", "including_transfer_eur", "recovery_mwh", "stressed_eur"]


def inputs():
    rows, _ = cohort.inputs()
    tape = market.inputs()
    tape = tape.loc[tape.date.isin(rows.date)].reset_index(drop=True)
    if not tape.delivery_utc.equals(rows.delivery_utc) or not np.allclose(
            tape[["opening_mwh", "closing_mwh", "price_eur_mwh", "imbalance_up", "imbalance_down"]],
            rows[["opening_mwh", "closing_mwh", "price_eur_mwh", "imbalance_up", "imbalance_down"]], rtol=0., atol=1e-8):
        raise ValueError("Scheduled prices or obligations differ from the frozen cohort")
    return tape


def verify(c, result, caps, prices, *, causal):
    offered, wins, metrics = result
    standalone.certify(c, offered, wins)
    if (wins > caps).any():
        raise ValueError("Assumed fill exceeds screened volume")
    if causal:
        limits = market.limits(c.program, c.da, "protected")
        expected = np.where((prices - limits)*market.SIGN >= 1.-1e-8, np.minimum(offered, caps), 0)
        if not np.array_equal(expected, wins):
            raise ValueError("Causal price test differs from awards")
    else:
        # A winning sub-block, with any remaining available MW priced outside
        # the historical range, can replicate the reference at each gate.
        quotes = np.where(wins > 0, np.round(prices - market.SIGN*1.01, 2), market.SIGN*1999.)
        if (np.max(abs(quotes)) >= 2000. or (quotes[:, 0] <= quotes[:, 1]).any()
                or np.any((wins > 0) & ((prices-quotes)*market.SIGN < 1.-1e-8))
                or np.any((wins == 0) & (caps > 0) & ((prices-quotes)*market.SIGN >= 1.))):
            raise ValueError("Hindsight price menu cannot produce the schedule")
    # Independent gross cash and a second check of the stored actions.
    paid = (np.where(wins > 0, prices, 0.) * wins * market.SIGN).sum() * .25
    if abs(paid + metrics["imbalance_eur"] + metrics["wear_eur"] - metrics["net_eur"]) > 1e-5:
        raise ValueError("Energy payment or cost mismatch")


def summarize(daily, key):
    rows = []
    for group, df in daily.groupby(key):
        stats = dict(zip(key, group))
        for field in ("gross_screen_eur", "upper_eur", "seconds", *TOTAL, *("pf_"+k for k in TOTAL)):
            stats[field] = df[field].sum()
        tail = df.net_eur.nsmallest(int(np.ceil(len(df)*.1))).mean()
        stats.update(days=len(df), ready=int(df.ready.sum()), negative_days=int((df.net_eur < -.005).sum()),
                     worst_eur=df.net_eur.min(), worst_decile_eur=tail, max_error_mwh=max(
                         df.terminal_error_mwh.max(), df.pf_terminal_error_mwh.max()))
        rows.append(stats)
    return pd.DataFrame(rows)


def run(output):
    cohort.require_local_execution()
    started = perf_counter()
    if output.exists():
        raise FileExistsError("Use a new report directory")
    sources = [cohort.PROTOCOL, Path(__file__), Path(standalone.__file__), Path(cohort.__file__), Path(market.__file__),
               Path("experiments/recovery_afrr_standalone.py"), Path("experiments/recovery_single_call.py"),
               market.MARKET / "evidence.json", market.POSITIONS / "audit.json", market.CONTROL / "audit.json"]
    digests = {str(f): fingerprint(f) for f in sources}
    tape = inputs()
    results = []
    bids = []
    for label, rows in tape.groupby("date"):
        prices, volume, depth, missing = market.tape(rows)
        if missing or (np.abs(prices[volume > 0]) >= 1998.).any():
            raise ValueError(f"{label} unusable active observations")
        restricted = np.minimum(volume, depth)
        scenarios = {"depth": restricted, "half_depth": restricted//2, "competitive": volume}
        for policy in ("matched", "midpoint"):
            for power, limit in ((5, 2.), (5, 40.), (20, 40.)):
                c = standalone.case(rows, policy, power, limit)
                for name in SCENARIOS if power == 20 else ("depth",):
                    start = perf_counter()
                    caps = scenarios[name]
                    forecast, oracle, bound, screen = standalone.potential(c, prices, caps)
                    verify(c, forecast, caps, prices, causal=True)
                    verify(c, oracle, caps, prices, causal=False)
                    bids.append(np.stack([*forecast[:2], *oracle[:2]]).astype(np.int8))
                    results.append(dict(date=label, month=label[:7], policy=policy, power=power, limit=limit, execution=name,
                                        ready=c.ready, gross_screen_eur=screen, upper_eur=bound, **forecast[2],
                                        **{"pf_"+k: v for k, v in oracle[2].items()}, seconds=perf_counter()-start))
        if label.endswith("-20"):
            print(f"{label} verified", flush=True)
    daily = pd.DataFrame(results)
    if ((daily.net_eur > daily.pf_net_eur+1e-5).any() or (daily.pf_net_eur > daily.upper_eur+1e-5).any()
            or daily.duplicated([*GROUP, "date"]).any() or daily.groupby(GROUP).size().ne(254).any()
            or not np.isfinite(daily.select_dtypes(include=np.number)).all().all()):
        raise ValueError("Inconsistent dates or profit bounds")
    output.mkdir(parents=True)
    archive = BytesIO()
    np.savez_compressed(archive, orders=np.stack(bids))
    atomic_write(output/"orders.npz", archive.getvalue())
    for name, data in [("daily", daily), ("monthly", summarize(daily, [*GROUP, "month"])),
                       ("total", summarize(daily, GROUP))]:
        data.to_csv(output/f"{name}.csv", index=False)
    outputs = {p.name: fingerprint(p) for p in output.iterdir()}
    write_json(output / "audit.json", dict(sources=digests, outputs=outputs, seconds=perf_counter()-started,
                                           order_axes=["daily row", "causal bid, causal award, reference bid, reference award",
                                                       "delivery quarter", "up, down"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
