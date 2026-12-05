"""Pricing, yield-solver, risk analytics, and edge-case tests."""

from datetime import date, timedelta
from decimal import Decimal
import pytest

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCountConvention
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.models import BondTermSheet, Frequency
from bondengine.pricing import accrued_interest, price_from_yield, yield_from_price
from bondengine.risk import compute_risk_metrics
from bondengine.schedule import generate_schedule


class TestPricingAndYieldSolver:
    @pytest.mark.parametrize("freq", [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY])
    @pytest.mark.parametrize("dcc", list(DayCountConvention))
    def test_par_on_coupon_date(self, freq: Frequency, dcc: DayCountConvention) -> None:
        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.055"),
            frequency=freq,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            day_count=dcc,
        )
        sched = generate_schedule(bond)
        cpn_date = sched[1].accrual_start
        res = price_from_yield(bond, bond.coupon_rate, cpn_date, sched)
        assert res.accrued_interest == Decimal("0")
        assert abs(res.clean_price - Decimal("1000")) < Decimal("1e-12")
        assert res.dirty_price == res.clean_price + res.accrued_interest

    @pytest.mark.parametrize(
        "ytm",
        [Decimal("-0.02"), Decimal("0"), Decimal("0.0001"), Decimal("0.055"), Decimal("0.25")],
    )
    def test_round_trip_and_monotonicity(self, ytm: Decimal) -> None:
        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2023, 3, 15),
            maturity_date=date(2030, 3, 15),
            day_count=DayCountConvention.THIRTY_360_US,
        )
        settle = date(2025, 6, 20)
        res = price_from_yield(bond, ytm, settle)
        solved_y = yield_from_price(bond, res.clean_price, settle, price_type="clean")
        res_round = price_from_yield(bond, solved_y, settle)
        assert abs(res_round.clean_price - res.clean_price) < Decimal("1e-8")
        assert res.dirty_price == res.clean_price + res.accrued_interest

        # Strictly decreasing in yield
        res_higher = price_from_yield(bond, ytm + Decimal("0.005"), settle)
        assert res_higher.dirty_price < res.dirty_price
        assert res_higher.clean_price < res.clean_price

    def test_ex_coupon_edge_and_accrued_bounds(self) -> None:
        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
            ex_coupon_days=7,
        )
        # Just before ex-coupon window: cum-coupon
        cum_res = price_from_yield(bond, Decimal("0.05"), date(2025, 7, 7))
        assert not cum_res.is_ex_coupon
        assert Decimal("0") < cum_res.accrued_interest <= Decimal("30")

        # Inside ex-coupon window: negative accrued interest, clean continuity
        ex_res = price_from_yield(bond, Decimal("0.05"), date(2025, 7, 10))
        assert ex_res.is_ex_coupon
        assert ex_res.accrued_interest < Decimal("0")
        assert abs(ex_res.dirty_price - (ex_res.clean_price + ex_res.accrued_interest)) < Decimal("1e-20")

        # Yield round-trip inside ex-coupon window
        y_solved = yield_from_price(bond, ex_res.clean_price, date(2025, 7, 10))
        assert abs(y_solved - Decimal("0.05")) < Decimal("1e-10")

    def test_short_long_maturities_and_zcb_round_trip(self) -> None:
        # Very short 7-day maturity
        short_bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.04"),
            frequency=Frequency.ANNUAL,
            issue_date=date(2025, 6, 1),
            maturity_date=date(2025, 6, 8),
            day_count=DayCountConvention.ACT_365F,
        )
        r_short = price_from_yield(short_bond, Decimal("0.05"), date(2025, 6, 3))
        y_short = yield_from_price(short_bond, r_short.clean_price, date(2025, 6, 3))
        assert abs(price_from_yield(short_bond, y_short, date(2025, 6, 3)).clean_price - r_short.clean_price) < Decimal("1e-8")

        # Very long 50-year maturity
        long_bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.045"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2075, 1, 15),
            day_count=DayCountConvention.THIRTY_360_US,
        )
        r_long = price_from_yield(long_bond, Decimal("0.055"), date(2025, 4, 10))
        y_long = yield_from_price(long_bond, r_long.clean_price, date(2025, 4, 10))
        assert abs(price_from_yield(long_bond, y_long, date(2025, 4, 10)).clean_price - r_long.clean_price) < Decimal("1e-8")

        # Zero-coupon bond
        zcb = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2035, 1, 15),
            day_count=DayCountConvention.ACT_365F,
        )
        r_zcb = price_from_yield(zcb, Decimal("0.06"), date(2026, 3, 1))
        assert r_zcb.accrued_interest == Decimal("0")
        y_zcb = yield_from_price(zcb, r_zcb.clean_price, date(2026, 3, 1))
        assert abs(y_zcb - Decimal("0.06")) < Decimal("1e-10")

    def test_holiday_adjusted_payment_and_invalid_inputs(self) -> None:
        cal = HolidayCalendar.from_dates([date(2026, 1, 15)])
        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ANNUAL,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.FOLLOWING,
            calendar=cal,
        )
        sched = generate_schedule(bond)
        assert sched[0].payment_date == date(2026, 1, 16)
        assert accrued_interest(bond, date(2026, 1, 15), sched) == Decimal("0")

        with pytest.raises(ValidationError):
            price_from_yield(bond, Decimal("0.05"), date(2027, 1, 15))
        with pytest.raises(ValidationError):
            price_from_yield(bond, Decimal("-1.0"), date(2025, 6, 1))
        with pytest.raises(ConvergenceError):
            yield_from_price(bond, Decimal("100000000"), date(2025, 6, 1), y_low=Decimal("-0.5"))
        with pytest.raises(ConvergenceError):
            yield_from_price(bond, Decimal("1e20"), date(2025, 6, 1))


class TestRiskAnalytics:
    def test_duration_convexity_and_finite_diff_dv01(self) -> None:
        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        settle = date(2025, 4, 15)
        y = Decimal("0.055")
        risk = compute_risk_metrics(bond, y, settle)

        assert risk.macaulay_duration > Decimal("0")
        assert abs(risk.modified_duration - risk.macaulay_duration / (Decimal("1") + y / Decimal("2"))) < Decimal("1e-20")
        assert risk.convexity > Decimal("0")

        # Verify DV01 against central finite difference
        bp = Decimal("0.0001")
        p_up = price_from_yield(bond, y + bp, settle).dirty_price
        p_dn = price_from_yield(bond, y - bp, settle).dirty_price
        fd_dv01 = (p_dn - p_up) / Decimal("2")
        assert abs(risk.dv01 - fd_dv01) < Decimal("1e-5")

        # Zero-coupon Macaulay duration equals remaining years
        zcb = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ANNUAL,
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
            day_count=DayCountConvention.THIRTY_360_US,
        )
        z_risk = compute_risk_metrics(zcb, Decimal("0.05"), date(2025, 1, 1))
        assert abs(z_risk.macaulay_duration - Decimal("5")) < Decimal("1e-20")
