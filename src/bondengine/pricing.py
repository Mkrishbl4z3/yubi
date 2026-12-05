"""Exact Decimal bond pricing and guaranteed hybrid Newton-Bisection yield solver."""

from __future__ import annotations

from datetime import date
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

from bondengine.daycount import DECIMAL_CONTEXT, year_fraction
from bondengine.errors import ConvergenceError, ValidationError
from bondengine.models import BondTermSheet, CouponPeriod, PricingResult
from bondengine.schedule import generate_schedule

HIGH_PREC_CONTEXT = Context(prec=38, rounding=ROUND_HALF_EVEN)
PRICE_QUANTUM = Decimal("1e-16")


def quantize_decimal(value: Decimal, quantum: Decimal = Decimal("0.00000001")) -> Decimal:
    """Round a Decimal value explicitly using ROUND_HALF_EVEN."""
    with localcontext(DECIMAL_CONTEXT):
        return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


def remaining_cashflows(
    bond: BondTermSheet,
    settlement_date: date,
    schedule: tuple[CouponPeriod, ...] | None = None,
) -> tuple[list[tuple[Decimal, Decimal]], Decimal, bool]:
    """Return remaining (period_units_from_settlement, cashflow) pairs, AI, and ex-coupon flag."""
    if not isinstance(settlement_date, date):
        raise ValidationError("settlement_date must be a datetime.date.")
    if settlement_date < bond.issue_date or settlement_date >= bond.maturity_date:
        raise ValidationError(
            f"settlement_date {settlement_date} must satisfy issue_date ({bond.issue_date}) "
            f"<= settlement_date < maturity_date ({bond.maturity_date})."
        )

    sched = schedule if schedule is not None else generate_schedule(bond)
    with localcontext(DECIMAL_CONTEXT):
        freq_dec = Decimal(bond.frequency.value)
        if bond.is_zero_coupon:
            period = sched[0]
            t_rem = year_fraction(
                settlement_date,
                bond.maturity_date,
                bond.day_count,
                ref_start=period.ref_start,
                ref_end=period.ref_end,
                frequency=bond.frequency.value,
                eom=bond.end_of_month,
            )
            return [(freq_dec * t_rem, period.total_cashflow)], Decimal("0"), False

        cur_idx = -1
        for idx, period in enumerate(sched):
            if period.accrual_start <= settlement_date < period.accrual_end:
                cur_idx = idx
                break
        if cur_idx < 0:
            raise ValidationError(
                f"settlement_date {settlement_date} did not fall inside any schedule period."
            )

        current = sched[cur_idx]
        if settlement_date == current.accrual_start or current.day_count_fraction == Decimal("0"):
            alpha = Decimal("0")
        else:
            accrued_dcf = year_fraction(
                current.accrual_start,
                settlement_date,
                bond.day_count,
                ref_start=current.ref_start,
                ref_end=current.ref_end,
                frequency=bond.frequency.value,
                eom=bond.end_of_month,
            )
            alpha = accrued_dcf / current.day_count_fraction
            if alpha < Decimal("0"):
                alpha = Decimal("0")
            elif alpha > Decimal("1"):
                alpha = Decimal("1")

        is_ex_coupon = (
            bond.ex_coupon_days > 0
            and settlement_date > current.accrual_start
            and (current.accrual_end - settlement_date).days <= bond.ex_coupon_days
        )

        if is_ex_coupon:
            accrued = -current.coupon_amount * (Decimal("1") - alpha)
            first_cf = current.redemption_amount
        else:
            accrued = current.coupon_amount * alpha
            first_cf = current.total_cashflow

        u_acc = (Decimal("1") - alpha) * current.period_units
        flows: list[tuple[Decimal, Decimal]] = []
        if first_cf > Decimal("0"):
            flows.append((u_acc, first_cf))

        for period in sched[cur_idx + 1 :]:
            u_acc += period.period_units
            flows.append((u_acc, period.total_cashflow))

        return flows, accrued, is_ex_coupon


def price_from_yield(
    bond: BondTermSheet,
    ytm: Decimal | float | str | int,
    settlement_date: date,
    schedule: tuple[CouponPeriod, ...] | None = None,
) -> PricingResult:
    """Compute exact Decimal clean/dirty price and accrued interest from annual YTM."""
    from bondengine.models import to_decimal

    y = to_decimal(ytm, "ytm")
    freq_dec = Decimal(bond.frequency.value)
    if Decimal("1") + y / freq_dec <= Decimal("0"):
        raise ValidationError(
            f"Yield {y} is at or below compounding pole -{freq_dec}."
        )

    flows, accrued, is_ex_coupon = remaining_cashflows(bond, settlement_date, schedule)
    with localcontext(HIGH_PREC_CONTEXT):
        dirty_raw = _dirty_from_flows(flows, freq_dec, y)
        accrued_q = accrued.quantize(PRICE_QUANTUM, rounding=ROUND_HALF_EVEN)
        clean_q = (dirty_raw - accrued_q).quantize(PRICE_QUANTUM, rounding=ROUND_HALF_EVEN)
        dirty_q = clean_q + accrued_q
        return PricingResult(
            clean_price=clean_q,
            dirty_price=dirty_q,
            accrued_interest=accrued_q,
            yield_rate=y,
            is_ex_coupon=is_ex_coupon,
        )


def accrued_interest(
    bond: BondTermSheet,
    settlement_date: date,
    schedule: tuple[CouponPeriod, ...] | None = None,
) -> Decimal:
    """Compute exact Decimal accrued interest at settlement_date."""
    _, accrued, _ = remaining_cashflows(bond, settlement_date, schedule)
    return accrued


def yield_from_price(
    bond: BondTermSheet,
    target_price: Decimal | float | str | int,
    settlement_date: date,
    price_type: str = "clean",
    y_low: Decimal | None = None,
    y_high: Decimal | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
    schedule: tuple[CouponPeriod, ...] | None = None,
) -> Decimal:
    """Solve annual YTM from clean or dirty price via safeguarded Newton-Bisection."""
    from bondengine.models import to_decimal

    if price_type not in ("clean", "dirty"):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")

    p_in = to_decimal(target_price, "target_price")
    flows, accrued, _ = remaining_cashflows(bond, settlement_date, schedule)
    with localcontext(DECIMAL_CONTEXT):
        target_dirty = p_in + accrued if price_type == "clean" else p_in
        if target_dirty <= Decimal("0"):
            raise ValidationError(f"Target dirty price must be positive, got {target_dirty}")
        if not flows:
            raise ValidationError("No future cash flows exist after settlement_date.")

        freq_dec = Decimal(bond.frequency.value)
        explicit_low = y_low is not None
        explicit_high = y_high is not None
        lo = to_decimal(y_low, "y_low") if explicit_low else (-freq_dec + Decimal("0.0001"))
        hi = to_decimal(y_high, "y_high") if explicit_high else Decimal("10.0")
        if Decimal("1") + lo / freq_dec <= Decimal("0"):
            raise ValidationError(f"Lower yield bound {lo} must exceed -{freq_dec}.")
        if hi <= lo:
            raise ValidationError(f"y_high ({hi}) must exceed y_low ({lo}).")

        f_lo = _dirty_from_flows(flows, freq_dec, lo) - target_dirty
        if f_lo < Decimal("0"):
            if not explicit_low:
                lo_tight = -freq_dec + Decimal("1e-7")
                if lo_tight < lo:
                    lo = lo_tight
                    f_lo = _dirty_from_flows(flows, freq_dec, lo) - target_dirty
            if f_lo < Decimal("0"):
                raise ConvergenceError(
                    f"Target dirty price {target_dirty} exceeds maximum bracket price at y={lo}."
                )

        f_hi = _dirty_from_flows(flows, freq_dec, hi) - target_dirty
        if not explicit_high:
            while f_hi > Decimal("0") and hi < Decimal("100"):
                hi *= Decimal("2")
                f_hi = _dirty_from_flows(flows, freq_dec, hi) - target_dirty
        if f_hi > Decimal("0"):
            raise ConvergenceError(
                f"Target dirty price {target_dirty} is below bracket price at y={hi}."
            )

        if abs(f_lo) <= tol:
            return lo
        if abs(f_hi) <= tol:
            return hi

        # Initial guess: coupon rate if well inside bracket, else midpoint.
        y = bond.coupon_rate if lo < bond.coupon_rate < hi else (lo + hi) / Decimal("2")

        for _ in range(max_iter):
            val, deriv = _dirty_and_derivative(flows, freq_dec, y)
            diff = val - target_dirty
            if abs(diff) <= tol:
                return y

            if diff > Decimal("0"):
                lo = y
            else:
                hi = y

            if abs(hi - lo) <= tol:
                return (lo + hi) / Decimal("2")

            y_next: Decimal | None = None
            if deriv != Decimal("0"):
                cand = y - diff / deriv
                if lo < cand < hi:
                    y_next = cand

            y = y_next if y_next is not None else (lo + hi) / Decimal("2")

        raise ConvergenceError(
            f"Yield solver failed to converge within {max_iter} iterations; bracket=[{lo}, {hi}]."
        )


def _dirty_from_flows(
    flows: list[tuple[Decimal, Decimal]],
    freq_dec: Decimal,
    y: Decimal,
) -> Decimal:
    """Evaluate dirty PV given (u_j, cf_j) pairs and yield y."""
    if y == Decimal("0"):
        return sum((cf for _, cf in flows), Decimal("0"))
    base = Decimal("1") + y / freq_dec
    total = Decimal("0")
    for u, cf in flows:
        total += cf * (base ** (-u))
    return total


def _dirty_and_derivative(
    flows: list[tuple[Decimal, Decimal]],
    freq_dec: Decimal,
    y: Decimal,
) -> tuple[Decimal, Decimal]:
    """Evaluate dirty PV and d(PV)/dy simultaneously."""
    if y == Decimal("0"):
        pv = sum((cf for _, cf in flows), Decimal("0"))
        deriv = -sum((u * cf for u, cf in flows), Decimal("0")) / freq_dec
        return pv, deriv

    base = Decimal("1") + y / freq_dec
    inv_base = Decimal("1") / base
    pv = Decimal("0")
    deriv = Decimal("0")
    for u, cf in flows:
        df = base ** (-u)
        term = cf * df
        pv += term
        deriv -= (u * term * inv_base) / freq_dec
    return pv, deriv
