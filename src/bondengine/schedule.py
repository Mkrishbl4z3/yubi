"""Backward-from-maturity bond cash-flow schedule generator."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bondengine.daycount import (
    DECIMAL_CONTEXT,
    DayCountConvention,
    add_months,
    year_fraction,
)
from bondengine.errors import ScheduleError
from bondengine.models import BondTermSheet, CouponPeriod


def generate_schedule(bond: BondTermSheet) -> tuple[CouponPeriod, ...]:
    """Generate sorted coupon and redemption cash flows backward from maturity."""
    with localcontext(DECIMAL_CONTEXT):
        if bond.is_zero_coupon:
            return _generate_zero_coupon_schedule(bond)

        dates, first_is_stub, last_is_stub = _build_unadjusted_dates(bond)
        step_months = 12 // bond.frequency.value
        freq_dec = Decimal(bond.frequency.value)
        n_periods = len(dates) - 1
        periods: list[CouponPeriod] = []

        for idx in range(n_periods):
            d_start = dates[idx]
            d_end = dates[idx + 1]
            is_stub = (idx == 0 and first_is_stub) or (
                idx == n_periods - 1 and last_is_stub
            )
            ref_start, ref_end = _reference_period(
                d_start=d_start,
                d_end=d_end,
                is_first=(idx == 0),
                is_last=(idx == n_periods - 1),
                is_stub=is_stub,
                step_months=step_months,
                eom=bond.end_of_month,
            )
            dcf = year_fraction(
                d_start,
                d_end,
                bond.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=bond.frequency.value,
                eom=bond.end_of_month,
            )
            icma_dcf = year_fraction(
                d_start,
                d_end,
                DayCountConvention.ACT_ACT_ICMA,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=bond.frequency.value,
                eom=bond.end_of_month,
            )
            period_units = freq_dec * icma_dcf if is_stub else Decimal("1")
            coupon = (
                bond.face_value * bond.coupon_rate * dcf
                if is_stub
                else bond.face_value * bond.coupon_rate / freq_dec
            )
            redemption = (
                bond.effective_redemption if idx == n_periods - 1 else Decimal("0")
            )
            pay_date = bond.calendar.adjust(d_end, bond.business_day_convention)
            periods.append(
                CouponPeriod(
                    accrual_start=d_start,
                    accrual_end=d_end,
                    payment_date=pay_date,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    is_stub=is_stub,
                    day_count_fraction=dcf,
                    period_units=period_units,
                    coupon_amount=coupon,
                    redemption_amount=redemption,
                    total_cashflow=coupon + redemption,
                )
            )

        return tuple(periods)


def _generate_zero_coupon_schedule(bond: BondTermSheet) -> tuple[CouponPeriod, ...]:
    """Generate a single-flow schedule for a zero-coupon bond."""
    step_months = 12 // bond.frequency.value
    ref_start = add_months(bond.maturity_date, -step_months, eom=bond.end_of_month)
    ref_end = bond.maturity_date
    dcf = year_fraction(
        bond.issue_date,
        bond.maturity_date,
        bond.day_count,
        ref_start=ref_start,
        ref_end=ref_end,
        frequency=bond.frequency.value,
        eom=bond.end_of_month,
    )
    icma_dcf = year_fraction(
        bond.issue_date,
        bond.maturity_date,
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=ref_start,
        ref_end=ref_end,
        frequency=bond.frequency.value,
        eom=bond.end_of_month,
    )
    pay_date = bond.calendar.adjust(bond.maturity_date, bond.business_day_convention)
    redemption = bond.effective_redemption
    return (
        CouponPeriod(
            accrual_start=bond.issue_date,
            accrual_end=bond.maturity_date,
            payment_date=pay_date,
            ref_start=ref_start,
            ref_end=ref_end,
            is_stub=False,
            day_count_fraction=dcf,
            period_units=Decimal(bond.frequency.value) * icma_dcf,
            coupon_amount=Decimal("0"),
            redemption_amount=redemption,
            total_cashflow=redemption,
        ),
    )


def _build_unadjusted_dates(bond: BondTermSheet) -> tuple[list[date], bool, bool]:
    """Build strictly increasing unadjusted schedule boundary dates."""
    step = 12 // bond.frequency.value
    issue = bond.issue_date
    maturity = bond.maturity_date
    first_cpn = bond.first_coupon_date
    penult_cpn = bond.penultimate_coupon_date

    if penult_cpn is not None:
        return _build_with_penultimate(issue, maturity, first_cpn, penult_cpn, step, bond.end_of_month)
    if first_cpn is not None:
        return _build_with_first_coupon(issue, maturity, first_cpn, step, bond.end_of_month)

    dates_rev = [maturity]
    k = 1
    while True:
        prev_d = add_months(maturity, -k * step, eom=bond.end_of_month)
        if prev_d <= issue:
            first_is_stub = prev_d != issue
            dates_rev.append(issue)
            break
        dates_rev.append(prev_d)
        k += 1

    dates_rev.reverse()
    return dates_rev, first_is_stub, False


def _build_with_penultimate(
    issue: date,
    maturity: date,
    first_cpn: date | None,
    penult_cpn: date,
    step: int,
    eom: bool,
) -> tuple[list[date], bool, bool]:
    """Build schedule anchored backward from an explicit penultimate coupon date."""
    last_is_stub = add_months(penult_cpn, step, eom=eom) != maturity
    dates_rev = [maturity, penult_cpn]
    stop_target = first_cpn if first_cpn is not None else issue

    if first_cpn is not None and first_cpn == penult_cpn:
        first_is_stub = add_months(first_cpn, -step, eom=eom) != issue
        dates_rev.append(issue)
        dates_rev.reverse()
        return dates_rev, first_is_stub, last_is_stub

    k = 1
    while True:
        prev_d = add_months(penult_cpn, -k * step, eom=eom)
        if first_cpn is not None:
            if prev_d == first_cpn:
                dates_rev.append(first_cpn)
                break
            if prev_d < first_cpn:
                raise ScheduleError(
                    f"first_coupon_date {first_cpn} does not align with penultimate_coupon_date {penult_cpn}."
                )
        else:
            if prev_d <= issue:
                dates_rev.append(issue)
                first_is_stub = prev_d != issue
                dates_rev.reverse()
                return dates_rev, first_is_stub, last_is_stub
        dates_rev.append(prev_d)
        k += 1

    if stop_target != issue:
        first_is_stub = add_months(stop_target, -step, eom=eom) != issue
        dates_rev.append(issue)
    else:
        first_is_stub = False
    dates_rev.reverse()
    return dates_rev, first_is_stub, last_is_stub


def _build_with_first_coupon(
    issue: date,
    maturity: date,
    first_cpn: date,
    step: int,
    eom: bool,
) -> tuple[list[date], bool, bool]:
    """Build schedule with an explicit first coupon date (first and/or last stubs)."""
    first_is_stub = add_months(first_cpn, -step, eom=eom) != issue
    if first_cpn == maturity:
        return [issue, maturity], first_is_stub, False

    # Try aligning backward from maturity to first_cpn.
    dates_rev = [maturity]
    k = 1
    aligned = False
    while True:
        prev_d = add_months(maturity, -k * step, eom=eom)
        if prev_d == first_cpn:
            dates_rev.append(first_cpn)
            aligned = True
            break
        if prev_d < first_cpn:
            break
        dates_rev.append(prev_d)
        k += 1

    if aligned:
        dates_rev.append(issue)
        dates_rev.reverse()
        return dates_rev, first_is_stub, False

    # Otherwise, generate forward from first_cpn, leaving a last stub before maturity.
    dates = [issue, first_cpn]
    k = 1
    while True:
        next_d = add_months(first_cpn, k * step, eom=eom)
        if next_d >= maturity:
            last_is_stub = next_d != maturity
            dates.append(maturity)
            break
        dates.append(next_d)
        k += 1
    return dates, first_is_stub, last_is_stub


def _reference_period(
    d_start: date,
    d_end: date,
    is_first: bool,
    is_last: bool,
    is_stub: bool,
    step_months: int,
    eom: bool,
) -> tuple[date, date]:
    """Determine notional reference period [ref_start, ref_end] for a period."""
    if not is_stub:
        return d_start, d_end
    if is_first and not is_last:
        return add_months(d_end, -step_months, eom=eom), d_end
    if is_last and not is_first:
        return d_start, add_months(d_start, step_months, eom=eom)
    # Single-period stub bond: anchor backward from maturity.
    return add_months(d_end, -step_months, eom=eom), d_end
