"""Bound energy-market hindsight with linked overnight battery charge."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .auction_stack import AUCTIONS, STACK_LABELS, fit_auction
from .continuous_forecast_study import CALIBRATION_ARCHIVE, TRAIN_ARCHIVE, digest, reproduce_model
from .day_ahead_horizon import GUARDED_CARRY, OVERNIGHT_MARGIN_FRACTION
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import TradingBatch, available_batches, build_benchmark, check_continuous_fills, solve_benchmark_model
from .ida1 import AuctionAssumptions, BASELINE
from .market import Market, continuous_gate
from .omie import atomic_write
from .reserve import stress_margins
from .reserve_activation import activation_ledger
from .rolling_continuous import CALIBRATED, RECENT, archive_days, read_tape


@dataclass(frozen=True)
class DeliveryDay:
    date: pd.Timestamp
    prices: np.ndarray
    imbalance_up: np.ndarray
    imbalance_down: np.ndarray
    batches: tuple[TradingBatch, ...]
    recovery_start: int
    opening_mwh: float
    closing_mwh: float
    net_eur: float
    revisable_overnight_bounds: tuple[float, float] | None = None
    joint_reserve: object | None = None


def linked_model(days, bounds, battery, costs, fee, tolerance, solver, *, fractional_lots=False,
                 opening_mark=None, closing_mark=None):
    """Use the actual replay's endpoints at the outside edges unless a cut is priced."""
    model = pyo.ConcreteModel()
    model.day = pyo.Block(range(len(days)))
    model.link = pyo.ConstraintList()
    for i, day in enumerate(days):
        asset = replace(battery, initial_soc_mwh=day.opening_mwh, terminal_soc_mwh=day.closing_mwh)
        block = build_benchmark(
            day.prices, day.imbalance_up, day.imbalance_down, day.batches, day.recovery_start,
            tolerance, asset, costs, fee, solver, fractional_lots=fractional_lots,
            opening_bounds=bounds if i or opening_mark is not None else None,
            closing_bounds=bounds if i < len(days) - 1 or closing_mark is not None else None,
            revisable_overnight_bounds=day.revisable_overnight_bounds,
            joint_reserve=day.joint_reserve,
        )
        model.day[i].transfer_attributes_from(block)
        if i:
            previous = model.day[i - 1].soc[len(days[i - 1].prices) - 1]
            model.link.add(model.day[i].opening_soc == previous)
    net = sum(block.net_eur for block in model.day.values())
    if opening_mark is not None:
        net -= opening_mark * model.day[0].opening_soc
    if closing_mark is not None:
        net += closing_mark * model.day[len(days) - 1].soc[len(days[-1].prices) - 1]
    model.objective = pyo.Objective(expr=net, sense=pyo.maximize)
    return model


def verify_linked_delivery(model, days, battery, costs, fee):
    """Reconstruct linked physical charge and aFRR cash outside the solver model."""
    previous = None
    for i, day in enumerate(days):
        block = model.day[i]
        opening = float(pyo.value(block.opening_soc)) if hasattr(block, "opening_soc") else day.opening_mwh
        charge, discharge, inventory = (np.array([pyo.value(v[t]) for t in block.period])
                                        for v in (block.charge, block.discharge, block.soc))
        closing = float(inventory[-1])
        asset = replace(battery, initial_soc_mwh=opening, terminal_soc_mwh=closing)
        reconstructed = opening + np.cumsum(charge * asset.charge_efficiency - discharge / asset.discharge_efficiency)
        plain = [t for t in block.period if not hasattr(block, "activation") or t not in block.activation]
        if (previous is not None and abs(opening - previous) > 1e-6
                or not np.allclose(inventory, reconstructed, atol=1e-5, rtol=0)
                or charge.min() < -1e-6 or discharge.min() < -1e-6
                or charge.max() > asset.import_mw / 4 + 1e-6 or discharge.max() > asset.export_mw / 4 + 1e-6
                or (plain and np.minimum(charge[plain], discharge[plain]).max() > 1e-6)
                or inventory.min() < -1e-6 or inventory.max() > asset.usable_mwh + 1e-6):
            overlap = float(np.minimum(charge[plain], discharge[plain]).max()) if plain else 0.
            raise RuntimeError(f"{day.date:%Y-%m-%d}: linked hindsight failed physical charge verification: "
                               f"inventory difference={np.max(np.abs(inventory - reconstructed)):.9f}, "
                               f"handoff difference={opening - previous if previous is not None else 0.:.9f}, "
                               f"simultaneous charge/discharge MWh={overlap:.9f}")
        previous = closing
        reserve = day.joint_reserve
        if reserve is None:
            continue
        position = np.array([pyo.value(block.nominal[t]) for t in block.period])
        pre_award = np.array([pyo.value(block.reserve_gate.nominal[t]) for t in block.period])
        awards, offered, fractions = (np.zeros((len(position), 2)) for _ in range(3))
        for (t, side), bid in block.capacity.items():
            offered[t, side] = round(pyo.value(bid.offered))
            awards[t, side] = round(pyo.value(bid.award))
            if awards[t, side] > 0 and pyo.value(bid.call) > .5:
                fractions[t, side] = reserve.fractions[t, side]
        for schedule, obligations in ((pre_award, offered), (position, awards)):
            if min(stress_margins(schedule, *obligations.T, asset, 1, reserve.terminal_margin_mwh)) < -1e-5:
                raise RuntimeError(f"{day.date:%Y-%m-%d}: linked hindsight failed its full-call check")
        rows = pd.DataFrame({"delivery_utc": range(len(position)), "scheduled_mwh": position,
                             "imbalance_up": day.imbalance_up, "imbalance_down": day.imbalance_down})
        audit, cash = activation_ledger(rows, awards, (fractions, reserve.rates), asset, costs, day.recovery_start,
                                       export_first=reserve.export_first)
        changes = cash[["activation_eur", "imbalance_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum().to_numpy()
        reconstructed_net = pyo.value(block.energy_and_capacity_eur) + changes @ [1, 1, -1, -1, -1] - fee * np.maximum(-position, 0).sum()
        if not audit["fully_delivered"] or abs(reconstructed_net - pyo.value(block.net_eur)) > .02:
            raise RuntimeError(f"{day.date:%Y-%m-%d}: linked hindsight failed its activation and cash replay")


def compare(days, block_days, bounds, battery, costs, fee, tolerance, solver, *, fractional_lots=False,
            opening_mark=None, closing_mark=None, checkpoint=None):
    """Join feasible blocks and sum dual bounds with canceling boundary charges."""
    cuts = {i: float(np.median(days[i].prices[:16])) * battery.discharge_efficiency
            for i in range(block_days, len(days), block_days)}
    cuts[0], cuts[len(days)] = opening_mark, closing_mark
    records = []
    saved = pd.read_csv(checkpoint).to_dict("records") if checkpoint is not None and checkpoint.is_file() else []
    saved = {row["first"]: row for row in saved}
    shared = (bounds, battery, costs, fee, tolerance, solver)
    for start in range(0, len(days), block_days):
        stop = min(len(days), start + block_days)
        window = days[start:stop]
        left, right = cuts.get(start), cuts.get(stop)
        observed = sum(day.net_eur for day in window)
        first, last = window[0].date.date().isoformat(), window[-1].date.date().isoformat()
        if first in saved:
            row = saved[first]
            matches = lambda a, b: (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and abs(a - b) < 1e-8)
            if (row["last"] != last or abs(row["strategy_eur"] - observed) > .02
                    or not matches(row["opening_mark_eur_mwh"], left) or not matches(row["closing_mark_eur_mwh"], right)
                    or abs(row["opening_soc_mwh"] - window[0].opening_mwh) > 1e-6
                    or abs(row["closing_soc_mwh"] - window[-1].closing_mwh) > 1e-6):
                raise ValueError("Linked reference checkpoint differs from the requested replay")
            records.append(row)
            print(f"Restored linked reference {first} to {last}", flush=True)
            continue
        model = linked_model(window, *shared, fractional_lots=fractional_lots)
        feasible = solve_benchmark_model(model, solver)
        if feasible.feasible_eur is not None:
            verify_linked_delivery(model, window, battery, costs, fee)
        lower = max(observed, feasible.feasible_eur) if feasible.feasible_eur is not None else observed
        if lower < feasible.upper_eur - .02 and any(day.batches for day in window):
            # The simpler plan can find a better profit floor when the full solve hits its time limit.
            base = linked_model([replace(day, batches=()) for day in window], *shared, fractional_lots=fractional_lots)
            day_ahead = solve_benchmark_model(base, solver).feasible_eur
            if day_ahead is not None:
                verify_linked_delivery(base, window, battery, costs, fee)
                lower = max(lower, day_ahead)
        if feasible.upper_eur < lower - .02:
            raise RuntimeError(f"{window[0].date:%Y-%m-%d}: hindsight excludes the reference trades")
        if left is None and right is None:
            upper = feasible.upper_eur
        else:
            relaxed = linked_model(window, *shared, fractional_lots=fractional_lots, opening_mark=left, closing_mark=right)
            upper = solve_benchmark_model(relaxed, solver).upper_eur
        mark = (right or 0.) * window[-1].closing_mwh - (left or 0.) * window[0].opening_mwh
        if upper < lower + mark - .02:
            raise RuntimeError(f"{window[0].date:%Y-%m-%d}: priced bound excludes a linked feasible plan")
        upper = max(upper, lower + mark)
        records.append({"first": window[0].date.date().isoformat(), "last": window[-1].date.date().isoformat(),
                        "strategy_eur": observed, "hindsight_feasible_eur": lower, "priced_upper_eur": upper,
                        "opening_mark_eur_mwh": left, "closing_mark_eur_mwh": right,
                        "opening_soc_mwh": window[0].opening_mwh, "closing_soc_mwh": window[-1].closing_mwh})
        if checkpoint is not None:
            atomic_write(checkpoint, pd.DataFrame(records).to_csv(index=False).encode())
        print(f"{window[0].date:%Y-%m-%d} to {window[-1].date:%Y-%m-%d} linked, feasible profit €{lower:.2f}", flush=True)
    return pd.DataFrame(records)


def load_dispatch(path):
    data = pd.read_csv(path / "dispatch.csv", parse_dates=["date"])
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    return data


def match_continuous_study(args, metadata, hashes, actual):
    study = args.continuous_study
    audit = json.loads((study / "continuous_forecast_study.json").read_text(encoding="utf-8"))
    settings = json.loads((study / "run.json").read_text(encoding="utf-8"))
    keys = ("test_start", "test_end", "train_end", "calibration_end", "battery", "costs", "forecast_mode", "rolling_continuous")
    if (audit["source_replay"] != "carry" or any(settings[key] != metadata[key] for key in keys)
            or any(settings["auction_stack"].get(key) != metadata["auction_stack"].get(key)
                   for key in ("assumptions", "risk_weight", "max_terminal_error_mwh", "quote_quantiles"))):
        raise ValueError("The calibrated study must use the same overnight schedule, auction settings and timeline")
    config = metadata["rolling_continuous"]
    model = reproduce_model(audit, args.train_archive, args.calibration_archive, hashes, actual, config,
                            pd.Timestamp(metadata["test_start"]))
    orders = pd.read_csv(study / "orders.csv")
    orders = orders.loc[orders["strategy"].eq(CALIBRATED)].copy()
    for key in ("delivery_utc", "decision_utc"):
        orders[key] = pd.to_datetime(orders[key], utc=True, format="mixed")
    if (orders[["delivery_utc", "decision_utc"]].isna().any().any()
            or orders.duplicated(["delivery_utc", "decision_utc"]).any()
            or not np.isfinite(orders[["filled_mwh", "limit_eur_mwh"]]).all().all()
            or int(orders["filled_mwh"].ne(0).sum()) != audit["summary"][CALIBRATED].get("filled_orders", 0)):
        raise ValueError("The calibrated order ledger must contain finite, unique recorded quotes")
    return load_dispatch(study), orders, model, audit


def load_days(args, report, metadata, battery, auctions, bounds):
    data = load_dispatch(args.replay / "carry")
    inputs = {name: getattr(args, name) for name in ("auctions", "esios", "gas")}
    hashes = {}
    for name, path in inputs.items():
        with path.open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    if metadata.get("market_input_sha256", hashes) != hashes:
        raise ValueError("The hindsight benchmark needs the same market input files as the replay")
    actual, esios, gas = (pd.read_csv(path) for path in inputs.values())
    for frame in (actual, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    stages = {market: fit_auction(actual, esios, gas, market, imbalance, metadata)[0] for market in AUCTIONS}
    config = metadata.get("rolling_continuous")
    continuous = (replace(auctions, fee_eur_mwh=config["fee_eur_mwh"], opposing_volume_share=config["volume_share"],
                          quote_buffer_eur_mwh=config["quote_buffer_eur_mwh"]) if config else auctions)
    if bool(config) != bool(args.archive) or bool(config) != report["continuous"]:
        raise ValueError("Match the trade archive to the energy markets in the overnight replay")
    if config:
        if digest(args.archive) != config["archive_sha256"]:
            raise ValueError("The hindsight benchmark needs the same trade archive as the replay")
    model, audit = None, None
    if args.continuous_study:
        if not config:
            raise ValueError("The calibrated study needs a replay covering continuous trading")
        study_data, orders, model, audit = match_continuous_study(args, metadata, hashes, actual)
    da_rows = data.loc[data["strategy"].eq(BASELINE)].sort_values("delivery_utc")
    forecast = data.loc[data["strategy"].eq(RECENT if config else STACK_LABELS[-1])]
    daily = forecast.groupby("date")["net_eur"].sum()
    expected = pd.date_range(metadata["test_start"], metadata["test_end"], name="date")
    rows_by_day = da_rows.groupby("date")
    if (report["test_start"] != metadata["test_start"] or report["test_end"] != metadata["test_end"]
            or not daily.index.equals(expected) or not rows_by_day.size().index.equals(expected)):
        raise ValueError("The replay must cover the complete contiguous benchmark window")
    if abs(daily.sum() - report["summary"][report["carry_policy"]]["profit_eur"]) > .02:
        raise ValueError("The replay dispatch does not match its reported profit")
    if audit is not None:
        control = study_data.loc[study_data["strategy"].eq(RECENT)].groupby("date")["net_eur"].sum()
        forecast = study_data.loc[study_data["strategy"].eq(CALIBRATED)]
        candidate = forecast.groupby("date")["net_eur"].sum()
        if (not control.index.equals(expected) or not np.allclose(control, daily, atol=.02, rtol=0)
                or not candidate.index.equals(expected) or not orders["delivery_utc"].isin(da_rows["delivery_utc"]).all()
                or abs(candidate.sum() - audit["summary"][CALIBRATED]["profit_eur"]) > .02):
            raise ValueError("The calibrated study must account for the same delivery days and reference trades")
        daily = candidate
    days = []
    opening = battery.initial_soc_mwh
    with ZipFile(args.archive) if config else nullcontext() as book:
        names = archive_days(book) if config else {}
        for day, rows in rows_by_day:
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            delivered = forecast.loc[forecast["date"].eq(day)].sort_values("delivery_utc")
            if (not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))
                    or not timeline.equals(pd.DatetimeIndex(delivered["delivery_utc"]))
                    or not rows["duration_minutes"].eq(15).all() or not np.isfinite(delivered["net_eur"]).all()):
                raise ValueError(f"{day:%Y-%m-%d}: benchmark requires complete delivery intervals")
            asset = battery_for_delivery(battery, rows)
            target = asset.target_soc_mwh
            if (abs(opening - asset.initial_soc_mwh) > 1e-6 or not bounds[0] - 1e-6 <= target <= bounds[1] + 1e-6
                    or abs(target - delivered["soc_mwh"].iat[-1]) > 1e-6):
                raise ValueError(f"{day:%Y-%m-%d}: charge commitments and physical handoff differ")
            prices = rows["price_eur_mwh"].to_numpy()
            source_price = stages[Market.IDA1][day][0].reindex(timeline)["da_price"].to_numpy()
            up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
            if (not np.isfinite([prices, up, down]).all() or not np.allclose(prices, source_price, atol=1e-8, rtol=0)
                    or not np.allclose(np.stack([up, down], axis=1), imbalance.loc[timeline], atol=1e-8, rtol=0)):
                raise ValueError(f"{day:%Y-%m-%d}: market prices differ from the replay")
            tape = {}
            if config:
                previous = names.get(day - pd.Timedelta(days=1)) if config.get("prior_session_tape") else None
                tape, _ = read_tape(book, names[day], timeline, prior_session=previous)
            batches = tuple(available_batches(day, timeline, stages, tape, prices, battery, auctions, continuous,
                                              config["slippage_eur_mwh"] if config else 0.,
                                              quote_quantiles=tuple(metadata["auction_stack"].get("quote_quantiles", ())),
                                              continuous_model=model))
            if model is not None:
                check_continuous_fills(day, timeline, rows, delivered, batches,
                                       orders.loc[orders["delivery_utc"].isin(timeline)], continuous.fee_eur_mwh)
            recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            days.append(DeliveryDay(day, prices, up, down, batches, recovery, opening, target, float(daily.at[day])))
            opening = target
    if abs(opening - battery.target_soc_mwh) > 1e-6:
        raise ValueError("Reference replay must finish at the common final charge")
    return days, config, hashes, audit


def run(args):
    report = json.loads((args.replay / "overnight_replay.json").read_text(encoding="utf-8"))
    report.setdefault("carry_policy", GUARDED_CARRY)
    metadata = json.loads((args.replay / "carry" / "run.json").read_text(encoding="utf-8"))
    battery, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    spec = metadata["auction_stack"]
    auctions = AuctionAssumptions(**spec["assumptions"])
    margin = report.get("overnight_margin_fraction", OVERNIGHT_MARGIN_FRACTION) * battery.usable_mwh
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("The overnight replay must have a finite nonnegative charge margin")
    bounds = max(0., battery.initial_soc_mwh - margin), min(battery.usable_mwh, battery.initial_soc_mwh + margin)
    solver = make_solver(args.solver)
    solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.time_limit
    days, config, hashes, audit = load_days(args, report, metadata, battery, auctions, bounds)
    results = compare(days, args.block_days, bounds, battery, costs, auctions.final_import_fee_eur_mwh,
                      spec["max_terminal_error_mwh"], solver, fractional_lots=args.fractional_lots)
    strategy, feasible, upper = (float(results[name].sum()) for name in
                                 ("strategy_eur", "hindsight_feasible_eur", "priced_upper_eur"))
    output = {"first": metadata["test_start"], "last": metadata["test_end"], "days": len(days),
              "carry_policy": report["carry_policy"], "strategy_eur": strategy,
              "hindsight_feasible_eur": feasible, "hindsight_upper_eur": upper,
              "gap_fraction_range": [1 - strategy / feasible, 1 - strategy / upper] if strategy > 0 else None,
              "continuous": bool(config), "replay": args.replay.name, "fractional_lots": args.fractional_lots,
              "archive_sha256": config["archive_sha256"] if config else None,
              "market_input_sha256": hashes, "replay_market_inputs_verified": "market_input_sha256" in metadata or audit is not None,
              "overnight_soc_bounds_mwh": bounds, "begin_soc_mwh": battery.initial_soc_mwh,
              "end_soc_mwh": battery.target_soc_mwh, "block_days": args.block_days, "solver": solver[0],
              "time_limit_per_solve_seconds": args.time_limit}
    if audit is not None:
        output.update(continuous_study=args.continuous_study.name, continuous_quote_policy=CALIBRATED,
                      verified_continuous_fills=audit["summary"][CALIBRATED].get("filled_orders", 0),
                      continuous_fit=audit["fit"], continuous_study_inputs_sha256=audit["inputs_sha256"])
    atomic_write(args.output / "overnight_hindsight_blocks.csv", results.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "overnight_hindsight.json", json.dumps(output, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(output, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--continuous-study", type=Path, help="Compare the saved calibrated continuous policy at its own order limits")
    parser.add_argument("--train-archive", type=Path, default=TRAIN_ARCHIVE)
    parser.add_argument("--calibration-archive", type=Path, default=CALIBRATION_ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("auctions", "esios", "gas"):
        file = {"auctions": "omie", "esios": "esios", "gas": "mibgas"}[name]
        parser.add_argument(f"--{name}", type=Path, default=Path(f"data/fresh/shape_holdout/{file}_combined.csv"))
    parser.add_argument("--block-days", type=int, default=2)
    parser.add_argument("--time-limit", type=float, default=15.)
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    parser.add_argument("--fractional-lots", action="store_true")
    args = parser.parse_args()
    if args.block_days < 1 or not np.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("Use at least one delivery day per block and a positive solve time")
    run(args)


if __name__ == "__main__":
    main()
