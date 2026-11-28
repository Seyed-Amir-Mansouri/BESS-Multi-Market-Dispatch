"""Availability of auction files at model-fit and trading decision times."""

import numpy as np
import pandas as pd

from .market import Market


def gate_times(delivery_days, market):
    by_day = {day: market.auction_gate(day.date()) for day in delivery_days.dropna().drop_duplicates()}
    return pd.to_datetime(delivery_days.map(by_day), utc=True)


def report_times(issued_at):
    text = issued_at.astype("string")
    offset = text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, na=False)
    return pd.to_datetime(text.where(offset), utc=True, format="mixed", errors="coerce")


def confirmed_issues(issued_at, gates):
    issued = report_times(issued_at)
    return issued.where(issued.ge(gates))


def confirmed_prices(frame):
    """Timestamp the complete day-ahead outcome using the last associated report."""
    gates = gate_times(frame["date"], Market.DAY_AHEAD)
    issued = confirmed_issues(frame["volume_report_issued_at"], gates)
    valid = issued.notna() & frame["status"].eq("cleared") & np.isfinite(frame["price_eur_mwh"])
    complete = [day for day, rows in frame.groupby("date", sort=False)
                if valid.loc[rows.index].all() and pd.DatetimeIndex(rows["delivery_utc"]).equals(
                    pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))]
    return issued.groupby(frame["date"]).transform("max").where(frame["date"].isin(complete))


def published_history(history, calibration_start, evaluation_start):
    dates, known = history["date"], history["known_at"]
    train_gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(calibration_start.date()))
    evaluation_gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(evaluation_start.date()))
    training_dates = dates.lt(calibration_start)
    calibration_dates = dates.ge(calibration_start) & dates.lt(evaluation_start)
    train = history.loc[training_dates & known.lt(train_gate)]
    calibration = history.loc[calibration_dates & known.lt(evaluation_gate)]
    audit = {"train_cutoff_utc": train_gate.tz_convert("UTC").isoformat(),
             "calibration_cutoff_utc": evaluation_gate.tz_convert("UTC").isoformat(),
             "calibration_start": calibration_start.date().isoformat(),
             "training_days": train["date"].nunique(), "calibration_days": calibration["date"].nunique(),
             "excluded_training_days": int(dates[training_dates].nunique() - train["date"].nunique()),
             "excluded_calibration_days": int(dates[calibration_dates].nunique() - calibration["date"].nunique()),
             "latest_training_issue_utc": train["known_at"].max().isoformat(),
             "latest_calibration_issue_utc": calibration["known_at"].max().isoformat()}
    return train, calibration, audit


def intraday_fit_history(frame, market, decision, train_end, calibration_end):
    train_end, calibration_end = pd.Timestamp(train_end), pd.Timestamp(calibration_end)
    if train_end >= calibration_end:
        raise ValueError("Auction training must end before calibration ends")
    issued = report_times(frame["ida_issued_at"])
    own_gate = gate_times(frame["date"], market)
    available = frame["da_known"] & frame["ida_status"].eq("cleared")
    training = frame["date"].le(train_end)
    calibration = frame["date"].gt(train_end) & frame["date"].le(calibration_end)

    def select_period(period, end):
        cutoff = decision.auction_gate((end + pd.Timedelta(days=1)).date())
        candidates = available & period
        has_timestamp = issued.notna()
        after_gate = issued.ge(own_gate)
        included = candidates & after_gate & issued.lt(cutoff)
        records = frame.loc[included]
        summary = {
            "cutoff_utc": pd.Timestamp(cutoff).tz_convert("UTC").isoformat(),
            "used_periods": len(records),
            "used_days": int(records["date"].nunique()),
            "missing_issue_time_periods": int((candidates & ~has_timestamp).sum()),
            "before_auction_gate_periods": int((candidates & has_timestamp & ~after_gate).sum()),
            "at_or_after_fit_cutoff_periods": int((candidates & after_gate & issued.ge(cutoff)).sum()),
        }
        return records, summary

    train, train_stats = select_period(training, train_end)
    calibrated, calibration_stats = select_period(calibration, calibration_end)
    return train, calibrated, {"training": train_stats, "calibration": calibration_stats}
