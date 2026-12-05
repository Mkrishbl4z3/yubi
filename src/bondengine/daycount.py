"""Exact Decimal day-count fraction implementations per ISDA/ICMA standards."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from enum import Enum

from bondengine.errors import DayCountError

DECIMAL_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"

    @classmethod
    def parse(cls, value: str | DayCountConvention) -> DayCountConvention:
        """Parse a day-count convention string with common alias normalization."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise DayCountError(f"Invalid day-count type: {type(value)!r}")
        raw = value.strip().upper().replace("_", " ")
        aliases = {
            "30/360": cls.THIRTY_360_US,
            "30/360 US": cls.THIRTY_360_US,
            "30/360 BOND BASIS": cls.THIRTY_360_US,
            "BOND BASIS": cls.THIRTY_360_US,
            "THIRTY 360 US": cls.THIRTY_360_US,
            "30E/360": cls.THIRTY_E_360,
            "30E/360 EUROBOND": cls.THIRTY_E_360,
            "EUROBOND BASIS": cls.THIRTY_E_360,
            "THIRTY E 360": cls.THIRTY_E_360,
            "ACT/360": cls.ACT_360,
            "ACTUAL/360": cls.ACT_360,
            "ACT/365F": cls.ACT_365F,
            "ACT/365 FIXED": cls.ACT_365F,
            "ACTUAL/365F": cls.ACT_365F,
            "ACTUAL/365 FIXED": cls.ACT_365F,
            "ACT/ACT ISDA": cls.ACT_ACT_ISDA,
            "ACTUAL/ACTUAL ISDA": cls.ACT_ACT_ISDA,
            "ACT/ACT ICMA": cls.ACT_ACT_ICMA,
            "ACTUAL/ACTUAL ICMA": cls.ACT_ACT_ICMA,
        }
        if raw in aliases:
            return aliases[raw]
        raise DayCountError(f"Unsupported day-count convention: {value!r}")


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian calendar year is a leap year."""
    return std_calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Return the number of days in the given year and month."""
    return std_calendar.monthrange(year, month)[1]


def is_last_day_of_february(d: date) -> bool:
    """Return True if date is Feb 28 (non-leap) or Feb 29 (leap)."""
    return d.month == 2 and d.day == (29 if is_leap_year(d.year) else 28)


def add_months(anchor: date, months: int, eom: bool = False) -> date:
    """Shift a date by an integer number of months, preserving EOM if enabled."""
    total_months = anchor.year * 12 + (anchor.month - 1) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    max_day = days_in_month(target_year, target_month)
    if eom and anchor.day == days_in_month(anchor.year, anchor.month):
        target_day = max_day
    else:
        target_day = min(anchor.day, max_day)
    return date(target_year, target_month, target_day)


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    eom: bool = False,
) -> Decimal:
    """Compute exact Decimal year fraction between start and end dates."""
    if not isinstance(start, date) or not isinstance(end, date):
        raise DayCountError("start and end must be datetime.date instances.")
    if end < start:
        raise DayCountError(f"end date {end} precedes start date {start}.")

    conv = DayCountConvention.parse(convention)
    if start == end:
        return Decimal("0")

    with localcontext(DECIMAL_CONTEXT):
        if conv == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)
        if conv == DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)
        if conv == DayCountConvention.THIRTY_360_US:
            return _thirty_360_us(start, end)
        if conv == DayCountConvention.THIRTY_E_360:
            return _thirty_e_360(start, end)
        if conv == DayCountConvention.ACT_ACT_ISDA:
            return _act_act_isda(start, end)
        if conv == DayCountConvention.ACT_ACT_ICMA:
            return _act_act_icma(start, end, ref_start, ref_end, frequency, eom)
    raise DayCountError(f"Unhandled day-count convention: {conv!r}")


def _thirty_360_us(d1: date, d2: date) -> Decimal:
    """30/360 US (SIA/NASD Bond Basis) with leap-year Feb EOM and 31st-day rules."""
    day1 = d1.day
    day2 = d2.day
    feb_eom_1 = is_last_day_of_february(d1)
    feb_eom_2 = is_last_day_of_february(d2)

    if feb_eom_1 and feb_eom_2:
        day2 = 30
    if feb_eom_1:
        day1 = 30
    if day2 == 31 and day1 >= 30:
        day2 = 30
    if day1 == 31:
        day1 = 30

    days_360 = (
        360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
    )
    return Decimal(days_360) / Decimal(360)


def _thirty_e_360(d1: date, d2: date) -> Decimal:
    """30E/360 (Eurobond Basis): clamp 31st day to 30 independently."""
    day1 = 30 if d1.day == 31 else d1.day
    day2 = 30 if d2.day == 31 else d2.day
    days_360 = (
        360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)
    )
    return Decimal(days_360) / Decimal(360)


def _act_act_isda(d1: date, d2: date) -> Decimal:
    """ACT/ACT ISDA: split across calendar years using 365 or 366 per year."""
    if d1.year == d2.year:
        denom = 366 if is_leap_year(d1.year) else 365
        return Decimal((d2 - d1).days) / Decimal(denom)

    total = Decimal("0")
    end_first_year = date(d1.year + 1, 1, 1)
    denom1 = 366 if is_leap_year(d1.year) else 365
    total += Decimal((end_first_year - d1).days) / Decimal(denom1)

    # Intermediate full calendar years contribute exactly 1.0 each.
    total += Decimal(d2.year - d1.year - 1)

    start_last_year = date(d2.year, 1, 1)
    denom2 = 366 if is_leap_year(d2.year) else 365
    total += Decimal((d2 - start_last_year).days) / Decimal(denom2)
    return total


def _act_act_icma(
    d1: date,
    d2: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int | None,
    eom: bool,
) -> Decimal:
    """ACT/ACT ICMA: regular and short/long stub periods via notional periods."""
    if ref_start is None or ref_end is None or frequency is None:
        raise DayCountError(
            "ACT/ACT ICMA requires ref_start, ref_end, and frequency."
        )
    if frequency not in (1, 2, 4, 12):
        raise DayCountError(f"Unsupported ICMA frequency: {frequency}")
    if ref_end <= ref_start:
        raise DayCountError("ACT/ACT ICMA requires ref_end > ref_start.")

    freq_dec = Decimal(frequency)
    # Single notional reference period covers [d1, d2].
    if ref_start <= d1 and d2 <= ref_end:
        return Decimal((d2 - d1).days) / (freq_dec * Decimal((ref_end - ref_start).days))

    # Long stub: partition [d1, d2] by stepping notional periods of 12/f months.
    step_months = 12 // frequency
    # Build notional grid covering [d1, d2], anchored at ref_end when d2 == ref_end,
    # or at ref_start when d1 == ref_start.
    if d2 <= ref_end:
        periods = _notional_periods_backward(d1, ref_end, step_months, eom)
    else:
        periods = _notional_periods_forward(ref_start, d2, step_months, eom)

    total = Decimal("0")
    for p_start, p_end in periods:
        overlap_start = max(d1, p_start)
        overlap_end = min(d2, p_end)
        if overlap_end > overlap_start:
            overlap_days = Decimal((overlap_end - overlap_start).days)
            period_days = Decimal((p_end - p_start).days)
            total += overlap_days / (freq_dec * period_days)
    return total


def _notional_periods_backward(
    target_start: date, anchor_end: date, step_months: int, eom: bool
) -> list[tuple[date, date]]:
    """Build contiguous notional periods stepping backward from anchor_end."""
    periods: list[tuple[date, date]] = []
    cur_end = anchor_end
    k = 1
    while cur_end > target_start:
        cur_start = add_months(anchor_end, -k * step_months, eom=eom)
        periods.append((cur_start, cur_end))
        cur_end = cur_start
        k += 1
    periods.reverse()
    return periods


def _notional_periods_forward(
    anchor_start: date, target_end: date, step_months: int, eom: bool
) -> list[tuple[date, date]]:
    """Build contiguous notional periods stepping forward from anchor_start."""
    periods: list[tuple[date, date]] = []
    cur_start = anchor_start
    k = 1
    while cur_start < target_end:
        cur_end = add_months(anchor_start, k * step_months, eom=eom)
        periods.append((cur_start, cur_end))
        cur_start = cur_end
        k += 1
    return periods
