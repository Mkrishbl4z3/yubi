"""Business-day calendar and date-adjustment rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import Iterable

from bondengine.errors import CalendarError


class BusinessDayConvention(str, Enum):
    """Supported business-day date-adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, value: str | BusinessDayConvention) -> BusinessDayConvention:
        """Parse a convention string (case/underscore/space insensitive)."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise CalendarError(f"Invalid business-day convention type: {type(value)!r}")
        normalized = value.strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return cls(normalized)
        except ValueError as exc:
            raise CalendarError(f"Unsupported business-day convention: {value!r}") from exc


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable, configurable business-day and holiday calendar."""

    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))
    name: str = "DEFAULT"

    def __post_init__(self) -> None:
        if not isinstance(self.holidays, frozenset):
            object.__setattr__(self, "holidays", frozenset(self.holidays))
        if not isinstance(self.weekend_days, frozenset):
            object.__setattr__(self, "weekend_days", frozenset(self.weekend_days))
        for d in self.holidays:
            if not isinstance(d, date):
                raise CalendarError(f"Holiday entry must be datetime.date, got {d!r}")
        for w in self.weekend_days:
            if not isinstance(w, int) or w < 0 or w > 6:
                raise CalendarError(f"Weekend weekday must be in 0..6, got {w!r}")
        if len(self.weekend_days) >= 7:
            raise CalendarError("Calendar cannot mark all 7 days of the week as weekends.")

    @classmethod
    def from_dates(
        cls,
        holidays: Iterable[date] = (),
        weekend_days: Iterable[int] = (5, 6),
        name: str = "CUSTOM",
    ) -> HolidayCalendar:
        """Construct an immutable HolidayCalendar from any iterable of dates."""
        return cls(
            holidays=frozenset(holidays),
            weekend_days=frozenset(weekend_days),
            name=name,
        )

    def is_weekend(self, d: date) -> bool:
        """Return True if date falls on a configured weekend day."""
        return d.weekday() in self.weekend_days

    def is_holiday(self, d: date) -> bool:
        """Return True if date is in the holiday set."""
        return d in self.holidays

    def is_business_day(self, d: date) -> bool:
        """Return True if date is neither a weekend nor a holiday."""
        return not self.is_weekend(d) and not self.is_holiday(d)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust a date according to the specified business-day convention."""
        if not isinstance(d, date):
            raise CalendarError(f"Expected datetime.date, got {d!r}")
        conv = BusinessDayConvention.parse(convention)
        if conv == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if conv == BusinessDayConvention.FOLLOWING:
            return self._step_to_business_day(d, step=1)
        if conv == BusinessDayConvention.PRECEDING:
            return self._step_to_business_day(d, step=-1)
        if conv == BusinessDayConvention.MODIFIED_FOLLOWING:
            candidate = self._step_to_business_day(d, step=1)
            if candidate.month != d.month:
                return self._step_to_business_day(d, step=-1)
            return candidate
        raise CalendarError(f"Unsupported business-day convention: {conv!r}")

    def _step_to_business_day(self, d: date, step: int) -> date:
        """Step forward (+1) or backward (-1) until a business day is reached."""
        delta = timedelta(days=step)
        cur = d
        # Guard against pathological calendars with infinite holiday runs.
        for _ in range(3660):
            if self.is_business_day(cur):
                return cur
            cur += delta
        raise CalendarError(f"No business day found within 10 years of {d.isoformat()}")
