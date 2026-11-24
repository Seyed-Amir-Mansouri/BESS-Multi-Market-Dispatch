"""Join consecutive archive exports into an input set for a later replay."""

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from .market import MADRID
from .omie import atomic_write

ARCHIVES = {
    "omie": ("market", "delivery_utc"),
    "esios": ("delivery_utc",),
    "mibgas": ("gas_delivery_date",),
}


def extend(source, historical, recent, *, replace_from=None):
    previous, new = pd.read_csv(historical), pd.read_csv(recent)
    if list(previous.columns) != list(new.columns):
        raise ValueError(f"{source}: previous and new archives have different schemas")
    keys = list(ARCHIVES[source])
    stamp = keys[-1]
    for frame in (previous, new):
        frame[stamp] = pd.to_datetime(frame[stamp], utc=True, format="mixed")
        if frame[keys].isna().any().any():
            raise ValueError(f"{source}: missing archive keys")
        if frame.duplicated(keys).any():
            raise ValueError(f"{source}: duplicate delivery keys in an export")
    if replace_from is not None:
        zone = "UTC" if source == "mibgas" else MADRID
        cutoff = pd.Timestamp(replace_from, tz=zone)
        if new.empty or new[stamp].min().tz_convert(zone).date() != replace_from:
            raise ValueError(f"{source}: recent export must start on the replacement delivery date")
        last_replaced = previous.loc[previous[stamp].ge(cutoff), stamp].max()
        if pd.notna(last_replaced) and new[stamp].max() < last_replaced:
            raise ValueError(f"{source}: recent export ends before the historical archive")
        previous = previous.loc[previous[stamp].lt(cutoff)]
    combined = pd.concat([previous, new], ignore_index=True)
    if combined.empty:
        raise ValueError(f"{source}: missing archive keys")
    if combined.duplicated(keys).any():
        raise ValueError(f"{source}: duplicate delivery keys across exports")
    combined = combined.sort_values(keys, kind="stable")
    if source == "mibgas":
        combined[stamp] = combined[stamp].dt.date
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ARCHIVES:
        parser.add_argument(f"--{source}", nargs=2, required=True, type=Path, metavar=("HISTORICAL", "NEW"))
    parser.add_argument("--output", type=Path, default=Path("data/fresh"))
    parser.add_argument("--replace-from", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Replace overlapping delivery dates from this date using the newer export")
    args = parser.parse_args()
    frames = {source: extend(source, *getattr(args, source), replace_from=args.replace_from) for source in ARCHIVES}
    for source, frame in frames.items():
        atomic_write(args.output / f"{source}_combined.csv", frame.to_csv(index=False).encode("utf-8"))
        print(f"{source}: {len(frame):,} combined rows")


if __name__ == "__main__":
    main()
