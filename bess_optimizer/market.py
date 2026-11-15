"""Delivery periods for the Spanish bidding zone."""

from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from zoneinfo import ZoneInfo

MADRID = ZoneInfo("Europe/Madrid")
IDA_START = date(2024, 6, 14)
IDA_QUARTER_HOUR = date(2025, 3, 19)
DA_QUARTER_HOUR = date(2025, 10, 1)
CONTINUOUS_QUARTER_HOUR_ROUNDS = date(2026, 9, 23)


def continuous_gate(delivery: datetime) -> datetime:
    """Normal close of a mainland Spanish quarter-hour continuous contract."""
    if delivery.utcoffset() is None:
        raise ValueError("Continuous delivery must be an offset-aware quarter-hour")
    day = delivery.astimezone(MADRID).date()
    delivery_utc = delivery.astimezone(UTC)
    if delivery_utc.minute % 15 or delivery_utc.second or delivery_utc.microsecond:
        raise ValueError("Continuous delivery must start on a quarter-hour")
    round_start = (delivery_utc if day >= CONTINUOUS_QUARTER_HOUR_ROUNDS
                   else delivery_utc.replace(minute=0))
    return round_start - timedelta(hours=1)


class Market(StrEnum):
    DAY_AHEAD = "DA"
    IDA1 = "IDA1"
    IDA2 = "IDA2"
    IDA3 = "IDA3"

    @property
    def session(self) -> str:
        return "" if self is Market.DAY_AHEAD else f"0{self.value[-1]}"

    def duration(self, day: date) -> timedelta:
        first = DA_QUARTER_HOUR if self is Market.DAY_AHEAD else IDA_QUARTER_HOUR
        return timedelta(minutes=15 if day >= first else 60)

    def periods(self, day: date) -> tuple[datetime, ...]:
        start = datetime.combine(day, time.min, MADRID).astimezone(UTC)
        end = datetime.combine(day + timedelta(days=1), time.min, MADRID).astimezone(UTC)
        step = self.duration(day)
        return tuple(start + index * step for index in range((end - start) // step))

    def eligible_periods(self, day: date) -> dict[int, datetime]:
        return {
            i: stamp
            for i, stamp in enumerate(self.periods(day), start=1)
            if self is not Market.IDA3 or stamp.astimezone(MADRID).hour >= 12
        }

    def auction_gate(self, day: date) -> datetime:
        if self is Market.DAY_AHEAD:
            return datetime.combine(day - timedelta(days=1), time(12), MADRID)
        return self.intraday_gate(day)

    def intraday_gate(self, day: date) -> datetime:
        if self is Market.IDA3:
            return datetime.combine(day, time(10), MADRID)
        if self in (Market.IDA1, Market.IDA2):
            return datetime.combine(day - timedelta(days=1), time(15 if self is Market.IDA1 else 22), MADRID)
        raise ValueError("An intraday auction is required")
