"""Select demand and renewable forecasts from archived receipt timestamps."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_history import report_times

FUNDAMENTALS = ["demand_d1", "wind_d1", "solar_d1"]
DELIVERY_HOUR = "delivery_hour_utc"
RECEIVED = "received_utc"
ARCHIVE_KEY = "fundamental_archive"
ARCHIVE_FIELDS = [DELIVERY_HOUR, RECEIVED, "indicator", "value"]


def load_archive(path, expected_sha256=None):
    path = Path(path)
    source = path.read_bytes()
    fingerprint = hashlib.sha256(source).hexdigest()
    if expected_sha256 is not None and fingerprint != expected_sha256:
        raise ValueError("The fundamental forecast archive differs from the saved replay")
    archive = pd.read_csv(BytesIO(source), usecols=ARCHIVE_FIELDS)
    for field in (DELIVERY_HOUR, RECEIVED):
        archive[field] = report_times(archive[field]).astype("datetime64[ns, UTC]")
    archive["value"] = pd.to_numeric(archive["value"], errors="raise")
    delivery = archive[DELIVERY_HOUR]
    if (archive.empty or archive[[DELIVERY_HOUR, RECEIVED]].isna().any().any()
            or not delivery.eq(delivery.dt.floor("h")).all() or not archive["indicator"].isin(FUNDAMENTALS).all()
            or not np.isfinite(archive["value"]).all()):
        raise ValueError("Provide finite demand, wind or solar forecasts with offset-aware receipt and delivery-hour timestamps")
    if archive.duplicated([DELIVERY_HOUR, RECEIVED, "indicator"]).any():
        raise ValueError("Provide one forecast value per delivery hour, receipt time and indicator")
    return archive.sort_values(RECEIVED), {"path": str(path), "sha256": fingerprint}


def saved_archive(settings):
    source = settings.get(ARCHIVE_KEY)
    return load_archive(source["path"], source["sha256"])[0] if source is not None else None


def as_of_fundamentals(frame, archive, gates):
    lookup = pd.DataFrame({DELIVERY_HOUR: frame["delivery_utc"].dt.floor("h").astype("datetime64[ns, UTC]"),
                           "gate_utc": gates.astype("datetime64[ns, UTC]")}).reset_index(drop=True)
    lookup["row"] = np.arange(len(lookup))
    lookup = lookup.sort_values("gate_utc")
    out = frame.copy()
    for field in FUNDAMENTALS:
        records = archive.loc[archive["indicator"].eq(field), [DELIVERY_HOUR, RECEIVED, "value"]]
        selected = pd.merge_asof(lookup, records, left_on="gate_utc", right_on=RECEIVED,
                                 by=DELIVERY_HOUR, allow_exact_matches=False).sort_values("row")
        out[field] = selected["value"].to_numpy()
        out[f"{field}_{RECEIVED}"] = selected[RECEIVED].array
    out["net_demand"] = out["demand_d1"] - out["wind_d1"] - out["solar_d1"]
    return out


def coverage(frame):
    return {field: int(frame[field].count()) for field in FUNDAMENTALS}
