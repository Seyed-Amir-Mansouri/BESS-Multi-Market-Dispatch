"""Read market inputs and fingerprint the same bytes used in a replay."""

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd


MARKET_INPUT_DEFAULTS = {
    "auctions": Path("data/fresh/day_ahead_study/omie_combined.csv"),
    "esios": Path("data/fresh/day_ahead_study/esios_combined.csv"),
    "gas": Path("data/fresh/day_ahead_study/mibgas_combined.csv"),
}

CSV_COMPRESSIONS = {".tar.gz": "tar", ".tar.xz": "tar", ".tar.bz2": "tar", ".tar": "tar",
                    ".gz": "gzip", ".bz2": "bz2", ".zip": "zip", ".xz": "xz", ".zst": "zstd"}


def market_input_paths(args, recorded=None):
    recorded = recorded or {}
    return {label: getattr(args, label) or Path(recorded.get(label, default)) for label, default in MARKET_INPUT_DEFAULTS.items()}


def read_source(path):
    content = path.read_bytes()
    return content, hashlib.sha256(content).hexdigest()


def parse_csv_source(content, path):
    filename = path.name.lower()
    compression = next((kind for suffix, kind in CSV_COMPRESSIONS.items() if filename.endswith(suffix)), None)
    return pd.read_csv(BytesIO(content), compression=compression)


def read_market_inputs(auctions, esios, gas, *, expected=None, reference="saved rolling replay"):
    sources = {"auctions": auctions, "esios": esios, "gas": gas}
    frames, fingerprints = [], {}
    for label, path in sources.items():
        content, fingerprint = read_source(path)
        if expected is not None and fingerprint != expected.get(label):
            raise ValueError(f"The {label} input differs from the {reference}")
        fingerprints[label] = fingerprint
        frames.append(pd.read_csv(BytesIO(content)))
    return frames, fingerprints
