"""Replay each retained lower witness and report paired policy and hindsight cash."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from experiments import recovery_reference_study as study
from experiments import recovery_reference_market as book
from experiments.recovery_coord_verify import same


def check_bounds(frame):
    if (frame.duplicated(["date", "branch"]).any() or set(frame.branch) != set(study.BUDGET)
            or not np.isfinite(frame[["policy_eur", "net_eur", "upper_eur", "raw_upper_eur", "tail_eur"]]).all().all()
            or (frame.net_eur+.01 < frame.policy_eur).any()
            or (frame.upper_eur < frame.net_eur).any()
            or (frame.tail_eur+frame.branch.map(study.BUDGET) < -1e-6).any()):
        raise ValueError("Invalid cash, risk or reference ordering")
    original, revised = study.BUDGET
    for key in ("net_eur", "upper_eur"):
        paired = frame.pivot(index="date", columns="branch", values=key)
        if paired.isna().any().any() or (paired[original]+.01 < paired[revised]).any():
            raise ValueError("Nested risk sets out of order")
    raw = frame.pivot(index="date", columns="branch", values="raw_upper_eur")
    for branch in study.BUDGET:
        subset = frame.loc[frame.branch == branch]
        expected = raw[original] if branch == original else raw.min(axis=1)
        same(subset.upper_eur.to_numpy(), expected.loc[subset.date].to_numpy(), "raw bound", .01)


def check_lower(tape, row, led, files, table):
    name = row.witness
    original = table.loc[tape["date"], row.branch]
    same(row.policy_eur, original.net_eur, "policy cash")
    same(row.tail_eur, study.tail(tape, led), "scenario cash")
    if name not in {branch+"_"+key for branch in study.BUDGET for key in ("frozen", "sized", "skip_ida")}:
        raise ValueError("Invalid witness identifier")
    if name.endswith("_frozen"):
        result, expected = study.frozen(tape, name[:-7], files, table)
    else:
        fills = np.rint(40.*np.stack([led["ida2"], led["ida3"]])).astype(int)
        result, expected = book.witness(tape, led["da"], led["cap_bid"], fills, study.BUDGET[row.branch])
    if set(expected) != set(led):
        raise ValueError("Incomplete witness")
    for key, value in expected.items():
        np.testing.assert_allclose(value, led[key], rtol=0., atol=1e-6, equal_nan=True, err_msg=key)
    for key, value in study.amounts(result, led).items():
        same(value, row[key], key)
    book.verify.check_day(tape, led, pd.concat([row, pd.Series({"scenario": "base"})]))
    same(led["soc"][-1], tape["endpoints"][1], "required handoff")
    return float(abs(led["soc"][-1]-tape["endpoints"][1]))


def verify(folder):
    files, table = study.population()
    stamp = study.sources()
    proofs, checks = [], {}
    for segment in ("design", "rolling"):
        for day, tape in study.inputs.load_all(segment):
            record, target = folder/f"{day}.json", folder/f"{day}.npz"
            data = json.loads(record.read_bytes())
            frame = pd.DataFrame(data["rows"])
            if (data["sources"] != stamp or data["sha256"] != fingerprint(target)
                    or frame.date.tolist() != [day, day] or frame.branch.tolist() != list(study.BUDGET)):
                raise ValueError(f"{day} incorrect dates, revisions or receipts")
            checks[record.name] = fingerprint(record)
            check_bounds(frame)
            with np.load(target, allow_pickle=False) as archive:
                for _, row in frame.iterrows():
                    prefix = row.branch+"_"
                    led = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
                    error = check_lower(tape, row, led, files, table)
                    proofs.append(dict(segment=segment, **row.to_dict(), handoff_error_mwh=error))
    if len(proofs) != 508 or study.sources() != stamp:
        raise ValueError("Incomplete study or changed code")
    dates = pd.DataFrame(proofs)
    check_bounds(dates)
    return dates, checks


def summarize(group):
    policy, low, high = group[["policy_eur", "net_eur", "upper_eur"]].sum()
    if not 0. < policy <= low+.01 <= high+.01:
        raise ValueError("Invalid aggregate denominator")
    cols = study.results.FIELDS+study.results.PHYSICAL
    return dict(days=len(group), first=group.date.min(), last=group.date.max(),
                policy_eur=policy, lower_eur=low, upper_eur=high,
                min_gap_eur=low-policy, max_gap_eur=high-policy,
                min_capture_pct=100.*policy/high, max_capture_pct=100.*policy/low,
                solver_seconds=group.solver_seconds.sum(), compute_seconds=group.elapsed.sum(),
                max_error_mwh=group.handoff_error_mwh.max(), **group[cols].sum().to_dict())


def report(frame):
    for branch, values in frame.groupby("branch"):
        for field in ("all", "segment", "month"):
            for name, group in values.groupby(dict(all=["all"]*len(values), segment=values.segment,
                                                   month=values.date.str[:7])[field]):
                yield dict(period=name, branch=branch, **summarize(group))


def run(folder, output):
    study.results.cohort.require_local_execution()
    frame, checks = verify(folder)
    summary = pd.DataFrame(report(frame))
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, data in [("daily", frame), ("summary", summary)]:
        path = output/(name+".csv")
        data.to_csv(path, index=False, float_format="%.8f")
        files[path.name] = fingerprint(path)
    write_json(output/"verified.json", dict(sources=study.sources(), checker=fingerprint(Path(__file__)),
                                            inputs=checks, outputs=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=study.OUT)
    parser.add_argument("--output", type=Path, default=study.results.cohort.OUT/"reference-coord-report-v1")
    args = parser.parse_args()
    run(args.folder, args.output)
