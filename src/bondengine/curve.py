"""Yield curve loading, linear interpolation, curve pricing, and Z-spread solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Iterable

import yaml

from bondengine.daycount import DECIMAL_CONTEXT, DayCountConvention, year_fraction
from bondengine.errors import ConvergenceError, CurveError, ValidationError
from bondengine.models import BondTermSheet, CouponPeriod, Frequency, PricingResult, to_decimal
from bondengine.pricing import remaining_cashflows
from bondengine.schedule import generate_schedule


@dataclass(frozen=True)
class CurvePoint:
    """Single tenor-rate knot on a yield curve."""

    tenor: Decimal
    rate: Decimal


@dataclass(frozen=True)
class YieldCurve:
    """Immutable linearly interpolated yield curve."""

    points: tuple[CurvePoint, ...]
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    compounding: str = "continuous"
    frequency: Frequency = Frequency.SEMI_ANNUAL
    reference_date: date | None = None

    def __post_init__(self) -> None:
        if not self.points:
            raise CurveError("YieldCurve requires at least one tenor-rate point.")
        cleaned: list[CurvePoint] = []
        prev_t: Decimal | None = None
        for pt in self.points:
            t = to_decimal(pt.tenor, "tenor")
            r = to_decimal(pt.rate, "rate")
            if t < Decimal("0"):
                raise CurveError(f"Curve tenor cannot be negative, got {t}")
            if prev_t is not None and t <= prev_t:
                raise CurveError("Curve tenors must be strictly increasing.")
            cleaned.append(CurvePoint(tenor=t, rate=r))
            prev_t = t

        comp = self.compounding.strip().lower()
        if comp not in ("continuous", "periodic"):
            raise CurveError(f"Unsupported curve compounding: {self.compounding!r}")

        object.__setattr__(self, "points", tuple(cleaned))
        object.__setattr__(self, "day_count", DayCountConvention.parse(self.day_count))
        object.__setattr__(self, "compounding", comp)
        object.__setattr__(self, "frequency", Frequency.parse(self.frequency))

    @classmethod
    def from_pairs(
        cls,
        pairs: Iterable[tuple[Decimal | float | str, Decimal | float | str]],
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
        compounding: str = "continuous",
        frequency: Frequency = Frequency.SEMI_ANNUAL,
        reference_date: date | None = None,
    ) -> YieldCurve:
        """Build a YieldCurve from an iterable of (tenor, rate) pairs."""
        pts = tuple(
            CurvePoint(tenor=to_decimal(t, "tenor"), rate=to_decimal(r, "rate"))
            for t, r in pairs
        )
        return cls(
            points=pts,
            day_count=day_count,
            compounding=compounding,
            frequency=frequency,
            reference_date=reference_date,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> YieldCurve:
        """Load a YieldCurve definition from a YAML file."""
        file_path = Path(path)
        if not file_path.exists():
            raise CurveError(f"Yield curve file not found: {file_path}")
        try:
            data = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CurveError(f"Failed to parse YAML yield curve {file_path}: {exc}") from exc

        if not isinstance(data, dict) or "points" not in data:
            raise CurveError("Yield curve YAML must contain a mapping with 'points'.")

        raw_points = data["points"]
        if not isinstance(raw_points, list) or not raw_points:
            raise CurveError("Yield curve 'points' must be a non-empty list.")

        pts: list[CurvePoint] = []
        for entry in raw_points:
            if not isinstance(entry, dict) or "tenor" not in entry or "rate" not in entry:
                raise CurveError(f"Malformed curve point: {entry!r}")
            pts.append(
                CurvePoint(
                    tenor=to_decimal(entry["tenor"], "tenor"),
                    rate=to_decimal(entry["rate"], "rate"),
                )
            )

        ref_date = data.get("reference_date")
        parsed_ref = date.fromisoformat(str(ref_date)) if ref_date is not None else None
        return cls(
            points=tuple(pts),
            day_count=DayCountConvention.parse(data.get("day_count", "ACT/365F")),
            compounding=str(data.get("compounding", "continuous")),
            frequency=Frequency.parse(data.get("frequency", 2)),
            reference_date=parsed_ref,
        )

    def rate(self, tenor: Decimal | float | int | str) -> Decimal:
        """Linearly interpolate curve rate at tenor (flat extrapolation at ends)."""
        t = to_decimal(tenor, "tenor")
        if t < Decimal("0"):
            raise CurveError(f"Tenor cannot be negative, got {t}")

        if t <= self.points[0].tenor:
            return self.points[0].rate
        if t >= self.points[-1].tenor:
            return self.points[-1].rate

        with localcontext(DECIMAL_CONTEXT):
            for idx in range(len(self.points) - 1):
                p0 = self.points[idx]
                p1 = self.points[idx + 1]
                if p0.tenor <= t <= p1.tenor:
                    weight = (t - p0.tenor) / (p1.tenor - p0.tenor)
                    return p0.rate + (p1.rate - p0.rate) * weight
        raise CurveError(f"Failed to interpolate tenor {t}")

    def discount_factor(
        self,
        tenor: Decimal | float | int | str,
        spread: Decimal | float | int | str = Decimal("0"),
    ) -> Decimal:
        """Return discount factor DF(t) for tenor with parallel spread."""
        t = to_decimal(tenor, "tenor")
        s = to_decimal(spread, "spread")
        if t == Decimal("0"):
            return Decimal("1")

        with localcontext(DECIMAL_CONTEXT):
            r = self.rate(t) + s
            if self.compounding == "continuous":
                return (-r * t).exp()
            f = Decimal(self.frequency.value)
            base = Decimal("1") + r / f
            if base <= Decimal("0"):
                raise CurveError(f"Curve rate + spread ({r}) is at or below -{f}.")
            return base ** (-f * t)


def _extract_curve_terms(
    bond: BondTermSheet,
    curve: YieldCurve,
    sched: tuple[CouponPeriod, ...],
    settlement_date: date,
    is_ex_coupon: bool,
) -> list[tuple[Decimal, Decimal, Decimal]]:
    """Extract (tenor, curve_rate, cashflow) tuples for future periods."""
    future_periods = [p for p in sched if p.accrual_end > settlement_date]
    cf_terms: list[tuple[Decimal, Decimal, Decimal]] = []
    for idx, period in enumerate(future_periods):
        cf = period.redemption_amount if (idx == 0 and is_ex_coupon) else period.total_cashflow
        if cf <= Decimal("0"):
            continue
        pay_date = max(settlement_date, period.payment_date)
        t = year_fraction(
            settlement_date,
            pay_date,
            curve.day_count,
            ref_start=period.ref_start,
            ref_end=period.ref_end,
            frequency=bond.frequency.value,
            eom=bond.end_of_month,
        )
        cf_terms.append((t, curve.rate(t), cf))
    return cf_terms


def price_on_curve(
    bond: BondTermSheet,
    curve: YieldCurve,
    settlement_date: date,
    spread: Decimal | float | int | str = Decimal("0"),
) -> PricingResult:
    """Discount each future cash flow off the yield curve plus optional parallel spread."""
    s = to_decimal(spread, "spread")
    sched = generate_schedule(bond)
    _, accrued, is_ex_coupon = remaining_cashflows(bond, settlement_date, sched)
    with localcontext(DECIMAL_CONTEXT):
        cf_terms = _extract_curve_terms(bond, curve, sched, settlement_date, is_ex_coupon)
        dirty = sum((cf * curve.discount_factor(t, spread=s) for t, _, cf in cf_terms), Decimal("0"))
        return PricingResult(
            clean_price=dirty - accrued,
            dirty_price=dirty,
            accrued_interest=accrued,
            yield_rate=s,
            is_ex_coupon=is_ex_coupon,
        )


def solve_spread_to_curve(
    bond: BondTermSheet,
    curve: YieldCurve,
    target_price: Decimal | float | str | int,
    settlement_date: date,
    price_type: str = "clean",
    s_low: Decimal = Decimal("-1.0"),
    s_high: Decimal = Decimal("5.0"),
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve constant parallel Z-spread over the yield curve for a target price."""
    if price_type not in ("clean", "dirty"):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")
    p_in = to_decimal(target_price, "target_price")
    sched = generate_schedule(bond)
    _, accrued, is_ex_coupon = remaining_cashflows(bond, settlement_date, sched)
    with localcontext(DECIMAL_CONTEXT):
        target_dirty = p_in + accrued if price_type == "clean" else p_in
        if target_dirty <= Decimal("0"):
            raise ValidationError(f"Target dirty price must be positive, got {target_dirty}")
        cf_terms = _extract_curve_terms(bond, curve, sched, settlement_date, is_ex_coupon)
        lo, hi = to_decimal(s_low, "s_low"), to_decimal(s_high, "s_high")
        if curve.compounding == "periodic":
            min_r = min(r for _, r, _ in cf_terms)
            lo = max(lo, -Decimal(curve.frequency.value) - min_r + Decimal("1e-4"))
        if hi <= lo:
            raise ValidationError("Invalid spread bounds.")
        f_lo = _curve_pv_and_deriv(cf_terms, curve, lo)[0] - target_dirty
        while f_lo < Decimal("0") and curve.compounding == "continuous" and lo > Decimal("-10"):
            lo -= Decimal("1")
            f_lo = _curve_pv_and_deriv(cf_terms, curve, lo)[0] - target_dirty
        if f_lo < Decimal("0"):
            raise ConvergenceError(f"Target dirty price {target_dirty} exceeds price at s={lo}.")
        f_hi = _curve_pv_and_deriv(cf_terms, curve, hi)[0] - target_dirty
        while f_hi > Decimal("0") and hi < Decimal("50"):
            hi *= Decimal("2")
            f_hi = _curve_pv_and_deriv(cf_terms, curve, hi)[0] - target_dirty
        if f_hi > Decimal("0"):
            raise ConvergenceError(f"Target dirty price {target_dirty} is below price at s={hi}.")
        s = Decimal("0") if lo < Decimal("0") < hi else (lo + hi) / Decimal("2")
        for _ in range(max_iter):
            pv, deriv = _curve_pv_and_deriv(cf_terms, curve, s)
            diff = pv - target_dirty
            if abs(diff) <= tol:
                return s
            if diff > Decimal("0"):
                lo = s
            else:
                hi = s
            if abs(hi - lo) <= tol:
                return (lo + hi) / Decimal("2")
            cand = s - diff / deriv if deriv != Decimal("0") else None
            s = cand if (cand is not None and lo < cand < hi) else (lo + hi) / Decimal("2")
        raise ConvergenceError(
            f"Spread solver failed to converge within {max_iter} iterations; bracket=[{lo}, {hi}]."
        )


def _curve_pv_and_deriv(
    cf_terms: list[tuple[Decimal, Decimal, Decimal]],
    curve: YieldCurve,
    spread: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute PV and d(PV)/ds for curve cash flows."""
    pv = Decimal("0")
    deriv = Decimal("0")
    if curve.compounding == "continuous":
        for t, r, cf in cf_terms:
            df = (-(r + spread) * t).exp()
            term = cf * df
            pv += term
            deriv -= t * term
        return pv, deriv

    f = Decimal(curve.frequency.value)
    for t, r, cf in cf_terms:
        base = Decimal("1") + (r + spread) / f
        df = base ** (-f * t)
        term = cf * df
        pv += term
        deriv -= t * term / base
    return pv, deriv
