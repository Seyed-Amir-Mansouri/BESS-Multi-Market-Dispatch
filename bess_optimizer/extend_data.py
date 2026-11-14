"""Join consecutive archive exports into an input set for a later replay."""

import argparse
from pathlib import Path

import pandas as pd

from .omie import atomic_write

ARCHIVES = {
    "omie": ("market", "delivery_utc"),
    "esios": ("delivery_utc",),
    "mibgas": ("gas_delivery_date",),
}


def extend(source, historical, recent):
    previous, new = pd.read_csv(historical), pd.read_csv(recent)
    if list(previous.columns) != list(new.columns):
        raise ValueError(f"{source}: previous and new archives have different schemas")
    keys = list(ARCHIVES[source])
    stamp = keys[-1]
    combined = pd.concat([previous, new], ignore_index=True)
    if combined.empty or combined[keys].isna().any().any():
        raise ValueError(f"{source}: missing archive keys")
    combined[stamp] = pd.to_datetime(combined[stamp], utc=True, format="mixed")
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
    args = parser.parse_args()
    frames = {source: extend(source, *getattr(args, source)) for source in ARCHIVES}
    for source, frame in frames.items():
        atomic_write(args.output / f"{source}_combined.csv", frame.to_csv(index=False).encode("utf-8"))
        print(f"{source}: {len(frame):,} combined rows")


if __name__ == "__main__":
    main()
