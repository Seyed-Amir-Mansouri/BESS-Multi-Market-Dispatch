"""Size aFRR capacity shadow offers against energy positions and activation risk."""

import json
from dataclasses import asdict, dataclass, replace
from datetime import date
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import REPEAT_FIELDS, read_activation_history, repeat_call_fractions, validate_fractions
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS, expected_capacity_payment
from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.market import Market, afrr_capacity_times, continuous_gate
from bess_optimizer.reserve import reserve_plan
from bess_optimizer.reserve_commitment import ReserveCommitment, charge_change

from .continuous import WORKING
from .intraday import EPSILON, POSITION_FIELDS, QUARTER_HOURS, owner_terms, position_snapshot
from .schedule import read_schedule, utc_timestamp


MARKET = "aFRR capacity"
QUOTE_FIELDS = tuple(field for side in CAPACITY_QUANTILE_FIELDS for field in side)
ACTIVATION_FIELDS = [f"afrr_{prefix}_{side}_{unit}" for prefix, unit in (("activation", "mwh"), ("reserve", "mw"))
                     for side in ("up", "down")]


@dataclass(frozen=True)
class Qualification:
    asset_sha256: str
    valid_from: str
    valid_through: str
    received_utc: str
    max_up_mw: float
    max_down_mw: float
    full_call_quarters: int
    recovery_quarters: int
    terminal_margin_mwh: float

    def check(self, asset, day, snapshot, asset_hash, count):
        if (self.asset_sha256 != asset_hash
                or not date.fromisoformat(self.valid_from) <= day <= date.fromisoformat(self.valid_through)
                or utc_timestamp(self.received_utc) >= snapshot):
            raise ValueError("Provide current site qualification for this battery, recorded before the snapshot")
        for value, maximum in ((self.max_up_mw, asset.export_mw), (self.max_down_mw, asset.import_mw),
                               (self.terminal_margin_mwh, asset.usable_mwh)):
            if not isfinite(value) or not 0 <= value <= maximum:
                raise ValueError("The qualification exceeds the asset's power or usable charge")
        if (type(self.full_call_quarters) is not int or type(self.recovery_quarters) is not int
                or not 1 <= self.full_call_quarters <= count or not 1 <= self.recovery_quarters < count):
            raise ValueError("Site qualification needs integer call and recovery windows")


def forecast_evidence(payload, lock_payload, day, timeline, snapshot, gate):
    lock = json.loads(lock_payload)
    if (lock["kind"] != "capacity_gate_evidence_lock" or not lock["window"][0] <= day.isoformat() <= lock["window"][1]
            or utc_timestamp(lock["locked_at_utc"]) >= utc_timestamp(lock["first_gate_utc"])):
        raise ValueError("Use the pre-gate model lock for the captured delivery window")
    with ZipFile(BytesIO(payload)) as archive:
        expected = {"receipt.json", "quotes.csv", "sources/auctions.csv", "sources/fundamentals.csv", "sources/market.csv"}
        if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError("The capacity forecast archive has incomplete or duplicate evidence")
        receipt = json.loads(archive.read("receipt.json"))
        csv = archive.read("quotes.csv")
        upstream = {name: sha256(archive.read(f"sources/{name}.csv")).hexdigest()
                    for name in ("auctions", "fundamentals", "market")}
    received, forecast_at = (utc_timestamp(receipt[name]) for name in ("received_utc", "snapshot_utc"))
    if (receipt["kind"] != "pre_gate_capacity_forecast" or receipt["schema_version"] != 1
            or receipt["date"] != day.isoformat() or utc_timestamp(receipt["gate_utc"]) != gate
            or not utc_timestamp(lock["locked_at_utc"]) <= forecast_at <= received < snapshot
            or receipt["model_sha256"] != lock["model_sha256"] or receipt["inputs"] != upstream
            or receipt["quotes_sha256"] != sha256(csv).hexdigest()):
        raise ValueError("The capacity forecast receipt is late or inconsistent with its locked model and source hashes")
    rows = pd.read_csv(BytesIO(csv), usecols=["date", "delivery_utc", "received_utc", *QUOTE_FIELDS])
    if (not rows.date.eq(day.isoformat()).all() or not rows.received_utc.map(utc_timestamp).eq(received).all()
            or not pd.DatetimeIndex(rows.delivery_utc.map(utc_timestamp)).equals(timeline)):
        raise ValueError("The forecast capture must cover every ordered delivery quarter and one receipt time")
    quantiles = np.stack([rows[list(fields)].to_numpy(dtype=float) for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
    if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=2) < 0.).any():
        raise ValueError("Capacity quantiles must be finite and ordered")
    return quantiles, received, receipt["model_sha256"]


def activation_profile(payload, timeline, snapshot):
    data = pd.read_csv(BytesIO(payload), usecols=["delivery_utc", "received_utc", *ACTIVATION_FIELDS])
    for column in ("delivery_utc", "received_utc"):
        data[column] = data[column].map(utc_timestamp)
    history = data.loc[data.received_utc.lt(snapshot) & data.delivery_utc.lt(snapshot)]
    if history.received_utc.lt(history.delivery_utc + pd.Timedelta(hours=QUARTER_HOURS)).any():
        raise ValueError("An activation observation predates the end of its delivery quarter")
    if history.duplicated(["delivery_utc", "received_utc"]).any():
        raise ValueError("Duplicate activation history receipt for a delivery quarter")
    history = history.sort_values("received_utc").drop_duplicates("delivery_utc", keep="last")
    with TemporaryDirectory() as work:
        file = Path(work) / "available-activation.csv"
        history.to_csv(file, index=False)
        profile = repeat_call_fractions(read_activation_history(file), timeline)
    if profile is None:
        raise ValueError("At least seven available historical activation days per quarter are needed for repeated-call protection")
    return profile


def recovery_index(timeline, qualification):
    return max(len(timeline) - qualification.recovery_quarters,
               timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))


def endpoint_positions(rows):
    if (rows[["reserve_up_mw", "reserve_down_mw", *REPEAT_FIELDS]] != 0.).any().any():
        raise ValueError("The new capacity offer starts from an unawarded reserve position")
    pending = rows[WORKING].to_numpy(dtype=float)
    if (pending < 0.).any():
        raise ValueError("Provide nonnegative working buy and sell quantities")
    nominal = rows.committed_mwh.to_numpy(dtype=float)
    buys, sells = (pending * QUARTER_HOURS).T
    return nominal, nominal - buys, nominal + sells


def commitment_for(offers, duty, qualification):
    return ReserveCommitment(offers[:, 0], offers[:, 1], qualification.full_call_quarters, qualification.terminal_margin_mwh,
                             repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True)


def check_capacity(rows, offers, duty, asset, qualification, recovery):
    if (not np.isfinite(offers).all() or (offers < 0.).any() or not np.allclose(offers, np.rint(offers), atol=EPSILON, rtol=0.)
            or (offers > [qualification.max_up_mw + EPSILON, qualification.max_down_mw + EPSILON]).any()
            or np.any(offers[len(rows) - qualification.recovery_quarters:] > 0.)):
        raise ValueError("Capacity offers violate qualified MW, whole lots or reserve-free recovery quarters")
    position, lower, upper = endpoint_positions(rows)
    hours = np.full(len(rows), QUARTER_HOURS)
    commitment = commitment_for(offers, duty, qualification)
    min_net, max_net, minimum, maximum = commitment.position_bounds(position, hours, asset, recovery, None)
    low = asset.initial_soc_mwh + np.cumsum(charge_change(upper, asset))
    high = asset.initial_soc_mwh + np.cumsum(charge_change(lower, asset))
    if ((lower < min_net - EPSILON).any() or (upper > max_net + EPSILON).any()
            or (low < minimum - EPSILON).any() or (high > maximum + EPSILON).any()):
        raise ValueError("Working fills and reserve calls exceed fixed-mode power, charge or recovery limits")
    return low, high, low - minimum, maximum - high


def size_capacity(rows, weights, duty, asset, qualification, recovery, solver, deadline):
    nominal, lower, upper = endpoint_positions(rows)
    weights = weights.copy()
    weights[-qualification.recovery_quarters:] = 0.
    # Keep every working-fill outcome in the mode supporting the reserve offer.
    up_allowed = np.where(nominal < -EPSILON, upper <= EPSILON, lower >= -EPSILON)
    down_allowed = np.where(nominal > EPSILON, lower >= -EPSILON, upper <= EPSILON)
    weights[~up_allowed, 0] = 0.
    weights[~down_allowed, 1] = 0.
    qualified = (qualification.max_up_mw, qualification.max_down_mw)
    audit = []

    def solve(position, prices, label):
        budget = deadline()
        if budget <= 0. or not np.any(prices > 0.):
            audit.append({"direction": label, "solver_status": "budget expired" if budget <= 0. else "no priced capacity"})
            return np.zeros((len(rows), 2), dtype=int)
        entry = {"direction": label}
        up, down, _ = reserve_plan(position, prices, asset, qualification.full_call_quarters, qualification.terminal_margin_mwh,
                                   solver, qualified_mw=qualified, recovery_periods=len(rows) - recovery,
                                   repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True,
                                   solve_seconds=budget, solve_audit=entry)
        audit.append(entry)
        return np.column_stack((up, down))

    if np.array_equal(lower, upper):
        return solve(nominal, weights, "both"), audit
    # In fixed mode, an upward call consumes most charge margin after all
    # pending sells, and a downward call after all pending buys.
    up = solve(upper, np.column_stack((weights[:, 0], np.zeros(len(rows)))), "up")
    down = solve(lower, np.column_stack((np.zeros(len(rows)), weights[:, 1])), "down")
    return up + down, audit


def build_capacity(args):
    started = perf_counter()
    sources = {name: getattr(args, name).read_bytes() for name in (
        "plan", "asset_config", "forecast_archive", "model_lock", "positions", "opening", "qualification", "activation_history")}
    plan = json.loads(sources["plan"])
    read_schedule(plan)
    day = date.fromisoformat(plan["delivery_date"])
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    if Market.DAY_AHEAD.duration(day) != pd.Timedelta(hours=QUARTER_HOURS):
        raise ValueError("Capacity offers require a quarter-hour delivery day")
    earliest = pd.Timestamp(Market.IDA1.auction_gate(day)).tz_convert("UTC")
    gate = pd.Timestamp(afrr_capacity_times(day)[0]).tz_convert("UTC")
    now = pd.Timestamp.now(tz="UTC")
    snapshot = utc_timestamp(args.as_of) if args.as_of else now
    if not earliest <= snapshot < gate or snapshot > now:
        raise ValueError("Review capacity after IDA1 and strictly before the capacity gate")
    if not all(isfinite(value) and value > 0. for value in (args.solve_seconds, args.max_input_age_minutes)):
        raise ValueError("Use positive solve and freshness budgets")
    configured, _, _, _ = owner_terms(args.asset_config, sources["asset_config"], plan)
    opening = json.loads(sources["opening"])
    opening_received = utc_timestamp(opening["received_utc"])
    if utc_timestamp(opening["delivery_utc"]) != timeline[0] or opening_received >= snapshot:
        raise ValueError("Provide the opening charge projection before the snapshot for the first delivery quarter")
    asset = replace(configured, initial_soc_mwh=float(opening["soc_mwh"]), terminal_soc_mwh=plan["closing_soc_mwh"])
    qualification = Qualification(**json.loads(sources["qualification"]))
    qualification.check(asset, day, snapshot, plan["asset_sha256"], len(timeline))
    rows = position_snapshot(sources["positions"], timeline, snapshot, earliest, fields=[*POSITION_FIELDS, *WORKING])
    quantiles, forecast_received, model_hash = forecast_evidence(sources["forecast_archive"], sources["model_lock"],
                                                               day, timeline, snapshot, gate)
    oldest = min(forecast_received, opening_received, rows.received_utc.min())
    expires = min(gate, oldest + pd.Timedelta(minutes=args.max_input_age_minutes))
    if expires <= snapshot:
        raise ValueError("The forecast, confirmed position or opening projection is stale")
    duty = activation_profile(sources["activation_history"], timeline, snapshot)
    recovery = recovery_index(timeline, qualification)
    check_capacity(rows, np.zeros((len(rows), 2)), duty, asset, qualification, recovery)
    weights = expected_capacity_payment(quantiles)
    median = quantiles[:, :, len(CAPACITY_QUANTILE_FIELDS[0]) // 2]
    weights[median < 0.] = 0.
    solver = make_solver(args.solver)

    def budget():
        remaining = args.solve_seconds - (perf_counter() - solve_start)
        if args.as_of is None:
            return min(remaining, (expires - pd.Timestamp.now(tz="UTC")).total_seconds())
        return remaining

    solve_start = perf_counter()
    offers, audit = size_capacity(rows, weights, duty, asset, qualification, recovery, solver, budget)
    low, high, lower_margin, upper_margin = check_capacity(rows, offers, duty, asset, qualification, recovery)
    if args.as_of is None and pd.Timestamp.now(tz="UTC") >= expires:
        raise ValueError("The capacity preview expired before it was ready")
    receipts = weights * offers
    quotes = np.where(offers > 0., np.floor(median * 100 + 1e-8) / 100., np.nan)
    report = rows.assign(offer_up_mw=offers[:, 0], offer_down_mw=offers[:, 1],
                         quote_up_eur_mw=quotes[:, 0], quote_down_eur_mw=quotes[:, 1],
                         median_up_eur_mw=median[:, 0], median_down_eur_mw=median[:, 1],
                         modeled_up_eur=receipts[:, 0], modeled_down_eur=receipts[:, 1],
                         projected_low_soc_mwh=low, projected_high_soc_mwh=high,
                         up_inventory_margin_mwh=lower_margin, down_inventory_margin_mwh=upper_margin,
                         history_repeat_up=duty[:, 0], history_repeat_down=duty[:, 1])
    report.index.name = "delivery_utc"
    return {"schema_version": 1, "kind": "capacity_shadow_offers", "market": MARKET, "delivery_date": day.isoformat(),
            "as_of_utc": snapshot.isoformat(), "gate_utc": gate.isoformat(), "expires_utc": expires.isoformat(),
            "historical_snapshot": args.as_of is not None, "forecast_model_sha256": model_hash,
            "input_sha256": {name: sha256(payload).hexdigest() for name, payload in sources.items()},
            "oldest_input_received_utc": oldest.isoformat(), "max_age_minutes": args.max_input_age_minutes,
            "battery": asdict(asset), "qualification": asdict(qualification), "recovery_start_index": int(recovery),
            "runtime_seconds": perf_counter() - started, "solver_audit": audit,
            "active_intervals": int(np.count_nonzero(offers.any(axis=1))), "modeled_capacity_receipts_eur": float(receipts.sum()),
            "offers": json.loads(report.reset_index().to_json(orient="records", date_format="iso", date_unit="ns", double_precision=15))}


def read_capacity_preview(report):
    if not isinstance(report, dict) or report.get("kind") != "capacity_shadow_offers" or report.get("schema_version") != 1:
        raise ValueError("Choose a supported capacity shadow preview")
    day = date.fromisoformat(report["delivery_date"])
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    snapshot = utc_timestamp(report["as_of_utc"])
    gate = pd.Timestamp(afrr_capacity_times(day)[0]).tz_convert("UTC")
    earliest = pd.Timestamp(Market.IDA1.auction_gate(day)).tz_convert("UTC")
    oldest = utc_timestamp(report["oldest_input_received_utc"])
    age = report["max_age_minutes"]
    if not isfinite(age) or age <= 0.:
        raise ValueError("The preview has invalid freshness")
    expires = min(gate, oldest + pd.Timedelta(minutes=age))
    if (not earliest <= snapshot < expires or oldest >= snapshot or utc_timestamp(report["expires_utc"]) != expires
            or utc_timestamp(report["gate_utc"]) != gate or Market.DAY_AHEAD.duration(day) != pd.Timedelta(hours=QUARTER_HOURS)):
        raise ValueError("The preview has inconsistent capacity gate times")
    rows = pd.DataFrame(report["offers"])
    for field in ("delivery_utc", "received_utc"):
        rows[field] = rows[field].map(utc_timestamp)
    if (not pd.DatetimeIndex(rows.delivery_utc).equals(timeline)
            or not (rows.received_utc.ge(max(earliest, oldest)) & rows.received_utc.lt(snapshot)).all()
            or not np.isfinite(rows[[*POSITION_FIELDS, *WORKING]].to_numpy(dtype=float)).all()):
        raise ValueError("The preview has invalid confirmed energy or working positions")
    qualification = Qualification(**report["qualification"])
    asset = Battery(**report["battery"])
    qualification.check(asset, day, snapshot, report["input_sha256"]["asset_config"], len(rows))
    recovery = recovery_index(timeline, qualification)
    if report["recovery_start_index"] != recovery:
        raise ValueError("The preview changed the qualified recovery window")
    offers = rows[["offer_up_mw", "offer_down_mw"]].to_numpy(dtype=float)
    duty = validate_fractions(rows[["history_repeat_up", "history_repeat_down"]].to_numpy(dtype=float), len(rows))
    physical = check_capacity(rows, offers, duty, asset, qualification, recovery)
    quote = rows[["quote_up_eur_mw", "quote_down_eur_mw"]].to_numpy(dtype=float)
    median = rows[["median_up_eur_mw", "median_down_eur_mw"]].to_numpy(dtype=float)
    active = offers > 0.
    cash = rows[["modeled_up_eur", "modeled_down_eur"]].to_numpy(dtype=float)
    fields = ("projected_low_soc_mwh", "projected_high_soc_mwh", "up_inventory_margin_mwh", "down_inventory_margin_mwh")
    if (not np.array_equal(active, np.isfinite(quote)) or not np.isnan(quote[~active]).all()
            or (quote[active] < 0.).any()
            or not np.allclose(quote[active], np.floor(median[active] * 100 + 1e-8) / 100., atol=EPSILON, rtol=0.)
            or not all(np.allclose(rows[field], values, atol=EPSILON, rtol=0.) for field, values in zip(fields, physical, strict=True))
            or np.count_nonzero(active.any(axis=1)) != report["active_intervals"] or not np.isfinite(cash).all()
            or (cash < 0.).any() or (cash[~active] > EPSILON).any()
            or not np.isclose(cash.sum(), report["modeled_capacity_receipts_eur"], atol=EPSILON, rtol=0.)):
        raise ValueError("The preview quotes, margins or capacity cash do not reconcile")
    return rows


def capacity_status(report, now):
    read_capacity_preview(report)
    expires = utc_timestamp(report["expires_utc"])
    if now < utc_timestamp(report["as_of_utc"]):
        status = "future_snapshot"
    elif now >= expires:
        status = "capacity_preview_expired"
    elif report["historical_snapshot"]:
        status = "historical_snapshot"
    else:
        status = "ready_for_shadow_review"
    return {"status": status, "market": MARKET, "expires_utc": expires.isoformat(),
            "checked_utc": now.isoformat(), "active_intervals": report["active_intervals"]}
