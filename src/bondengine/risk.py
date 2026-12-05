"""Analytical fixed-income risk metrics: duration, convexity, and DV01."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext

from bondengine.daycount import DECIMAL_CONTEXT
from bondengine.errors import ValidationError
from bondengine.models import BondTermSheet, CouponPeriod, RiskMetrics, to_decimal
from bondengine.pricing import remaining_cashflows

BASIS_POINT = Decimal("0.0001")


def compute_risk_metrics(
    bond: BondTermSheet,
    ytm: Decimal | float | str | int,
    settlement_date: date,
    schedule: tuple[CouponPeriod, ...] | None = None,
) -> RiskMetrics:
    """Compute Macaulay duration, modified duration, convexity, and DV01."""
    y = to_decimal(ytm, "ytm")
    freq_dec = Decimal(bond.frequency.value)
    base = Decimal("1") + y / freq_dec
    if base <= Decimal("0"):
        raise ValidationError(f"Yield {y} is at or below compounding pole -{freq_dec}.")

    flows, _, _ = remaining_cashflows(bond, settlement_date, schedule)
    with localcontext(DECIMAL_CONTEXT):
        inv_f = Decimal("1") / freq_dec
        pv_total = Decimal("0")
        weighted_t = Decimal("0")
        weighted_t2 = Decimal("0")

        for u, cf in flows:
            t = u * inv_f
            pv = cf if y == Decimal("0") else cf * (base ** (-u))
            pv_total += pv
            weighted_t += t * pv
            weighted_t2 += t * (t + inv_f) * pv

        if pv_total <= Decimal("0"):
            raise ValidationError("Bond present value must be positive to compute duration.")

        macaulay = weighted_t / pv_total
        modified = macaulay / base
        convexity = weighted_t2 / (pv_total * base * base)
        dv01 = pv_total * modified * BASIS_POINT
        return RiskMetrics(
            macaulay_duration=macaulay,
            modified_duration=modified,
            convexity=convexity,
            dv01=dv01,
        )
