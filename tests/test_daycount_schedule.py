"""Unit and textbook reference tests for calendar, daycount, and schedule modules."""

from datetime import date
from decimal import Decimal
import pytest

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCountConvention, add_months, year_fraction
from bondengine.errors import CalendarError, DayCountError, ScheduleError, ValidationError
from bondengine.models import BondTermSheet, Frequency
from bondengine.schedule import generate_schedule


class TestCalendar:
    def test_weekend_and_holiday_adjustments(self) -> None:
        cal = HolidayCalendar.from_dates([date(2025, 1, 1), date(2025, 3, 31)])
        # Saturday Jan 4, 2025 -> Following = Mon Jan 6, Preceding = Fri Jan 3
        sat = date(2025, 1, 4)
        assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2025, 1, 6)
        assert cal.adjust(sat, BusinessDayConvention.PRECEDING) == date(2025, 1, 3)

        # Month-end rollover: Mon Mar 31 is holiday -> Following is Apr 1 (new month),
        # so Modified Following rolls back to Fri Mar 28.
        mon_mar_31 = date(2025, 3, 31)
        assert cal.adjust(mon_mar_31, BusinessDayConvention.FOLLOWING) == date(2025, 4, 1)
        assert cal.adjust(mon_mar_31, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 3, 28)
        assert cal.adjust(mon_mar_31, BusinessDayConvention.PRECEDING) == date(2025, 3, 28)

    def test_invalid_calendar_inputs(self) -> None:
        with pytest.raises(CalendarError):
            BusinessDayConvention.parse("INVALID_CONV")
        with pytest.raises(CalendarError):
            HolidayCalendar(weekend_days=frozenset(range(7)))


class TestDayCountTextbookReferences:
    def test_thirty_360_us_rules(self) -> None:
        # Standard 31st-day rules
        assert year_fraction(date(2021, 1, 31), date(2021, 3, 31), "30/360 US") == Decimal("60") / Decimal("360")
        assert year_fraction(date(2021, 1, 15), date(2021, 1, 31), "30/360 US") == Decimal("16") / Decimal("360")
        assert year_fraction(date(2021, 1, 30), date(2021, 1, 31), "30/360 US") == Decimal("0")

        # Leap-year February EOM rules
        assert year_fraction(date(2020, 2, 29), date(2020, 3, 31), "30/360 US") == Decimal("30") / Decimal("360")
        assert year_fraction(date(2020, 2, 29), date(2021, 2, 28), "30/360 US") == Decimal("1")
        assert year_fraction(date(2021, 2, 28), date(2021, 3, 31), "30/360 US") == Decimal("30") / Decimal("360")

    def test_thirty_e_360_rules(self) -> None:
        # 30E/360 does NOT apply February EOM rules, only independent 31 -> 30.
        assert year_fraction(date(2020, 2, 29), date(2020, 3, 31), "30E/360") == Decimal("31") / Decimal("360")
        assert year_fraction(date(2021, 1, 31), date(2021, 3, 31), "30E/360") == Decimal("60") / Decimal("360")
        assert year_fraction(date(2021, 1, 15), date(2021, 1, 31), "30E/360") == Decimal("15") / Decimal("360")

    def test_act_360_and_act_365f(self) -> None:
        d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 2024 is leap year -> 182 days
        assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal("182") / Decimal("360")
        assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal("182") / Decimal("365")

    def test_act_act_isda_cross_leap_year(self) -> None:
        # 2023-12-01 to 2024-02-01: 31/365 in 2023 + 31/366 in 2024
        expected = Decimal("31") / Decimal("365") + Decimal("31") / Decimal("366")
        got = year_fraction(date(2023, 12, 1), date(2024, 2, 1), DayCountConvention.ACT_ACT_ISDA)
        assert abs(got - expected) < Decimal("1e-24")

        # Full multi-year span across leap and non-leap years
        got_multi = year_fraction(date(2023, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA)
        assert got_multi == Decimal("2")

    def test_act_act_icma_regular_and_long_stub(self) -> None:
        # Regular semi-annual period is always 0.5 regardless of 181 vs 184 days
        assert year_fraction(
            date(2025, 1, 15),
            date(2025, 7, 15),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2025, 1, 15),
            ref_end=date(2025, 7, 15),
            frequency=2,
        ) == Decimal("0.5")

        # Long first stub: 2025-01-15 to 2025-09-15 (semi-annual, notional 2024-09-15..2025-03-15..2025-09-15)
        # Period 1 (2024-09-15..2025-03-15 = 181d, overlap 59d) + Period 2 (184d, overlap 184d)
        expected = Decimal("59") / (Decimal("2") * Decimal("181")) + Decimal("0.5")
        got = year_fraction(
            date(2025, 1, 15),
            date(2025, 9, 15),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2025, 3, 15),
            ref_end=date(2025, 9, 15),
            frequency=2,
        )
        assert abs(got - expected) < Decimal("1e-24")

    def test_daycount_validation_errors(self) -> None:
        with pytest.raises(DayCountError):
            year_fraction(date(2025, 5, 1), date(2025, 1, 1), DayCountConvention.ACT_365F)
        with pytest.raises(DayCountError):
            year_fraction(date(2025, 1, 1), date(2025, 6, 1), DayCountConvention.ACT_ACT_ICMA)


class TestScheduleGenerator:
    def test_regular_backward_schedule_and_eom(self) -> None:
        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2026, 2, 28),
            day_count=DayCountConvention.THIRTY_360_US,
            end_of_month=True,
        )
        sched = generate_schedule(bond)
        assert len(sched) == 4
        assert [p.accrual_end for p in sched] == [
            date(2024, 8, 31),
            date(2025, 2, 28),
            date(2025, 8, 31),
            date(2026, 2, 28),
        ]
        assert all(not p.is_stub for p in sched)
        # Under 30/360 US, Aug 31 -> Feb 28 has 178/360 days (Feb 28 as d2 is not bumped to 30)
        assert abs(sum(p.day_count_fraction for p in sched) - Decimal("716") / Decimal("360")) < Decimal("1e-25")
        assert sched[-1].redemption_amount == Decimal("1000")

        # Under ACT/ACT ICMA, the same EOM schedule sums to exact 2.0 years
        bond_icma = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2026, 2, 28),
            day_count=DayCountConvention.ACT_ACT_ICMA,
            end_of_month=True,
        )
        assert sum(p.day_count_fraction for p in generate_schedule(bond_icma)) == Decimal("2")

    def test_short_and_long_stubs(self) -> None:
        # Short first stub (4 months before 2025-07-15)
        bond_short = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2025, 3, 15),
            maturity_date=date(2027, 7, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        s1 = generate_schedule(bond_short)
        assert s1[0].is_stub is True
        assert s1[0].accrual_end == date(2025, 7, 15)
        assert all(not p.is_stub for p in s1[1:])

        # Long first stub (8 months: 2025-01-15 to 2025-09-15)
        bond_long = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 9, 15),
            first_coupon_date=date(2025, 9, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        s2 = generate_schedule(bond_long)
        assert s2[0].is_stub is True
        assert s2[0].day_count_fraction > Decimal("0.5")

        # Short last stub via penultimate_coupon_date
        bond_last = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 10, 15),
            penultimate_coupon_date=date(2026, 7, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        s3 = generate_schedule(bond_last)
        assert s3[-1].is_stub is True
        assert s3[-1].accrual_start == date(2026, 7, 15)
        assert s3[-1].accrual_end == date(2026, 10, 15)

    def test_zero_coupon_and_invalid_term_sheet(self) -> None:
        zcb = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ANNUAL,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            day_count=DayCountConvention.ACT_365F,
        )
        sched = generate_schedule(zcb)
        assert len(sched) == 1
        assert sched[0].coupon_amount == Decimal("0")
        assert sched[0].total_cashflow == Decimal("1000")

        with pytest.raises(ValidationError):
            BondTermSheet(
                face_value=Decimal("-100"),
                coupon_rate=Decimal("0.05"),
                frequency=Frequency.SEMI_ANNUAL,
                issue_date=date(2025, 1, 1),
                maturity_date=date(2030, 1, 1),
                day_count=DayCountConvention.ACT_365F,
            )
        with pytest.raises(ScheduleError):
            generate_schedule(
                BondTermSheet(
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal("0.05"),
                    frequency=Frequency.SEMI_ANNUAL,
                    issue_date=date(2025, 1, 1),
                    maturity_date=date(2027, 1, 1),
                    first_coupon_date=date(2025, 5, 1),
                    penultimate_coupon_date=date(2026, 7, 1),
                    day_count=DayCountConvention.THIRTY_360_US,
                )
            )
        assert add_months(date(2025, 1, 31), 1, eom=False) == date(2025, 2, 28)
