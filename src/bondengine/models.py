"""Core immutable domain models for fixed-income instruments and analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import IntEnum
import math

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCountConvention
from bondengine.errors import ValidationError


class Frequency(IntEnum):
    """Coupon payment and compounding frequency per year."""

    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @classmethod
    def parse(cls, value: int | str | Frequency) -> Frequency:
        """Parse an integer or string representation into a Frequency."""
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            raise ValidationError(f"Boolean is not a valid frequency: {value!r}")
        if isinstance(value, int):
            try:
                return cls(value)
            except ValueError as exc:
                raise ValidationError(f"Unsupported coupon frequency: {value!r}") from exc
        if isinstance(value, str):
            raw = value.strip().upper().replace("-", "_").replace(" ", "_")
            mapping = {
                "1": cls.ANNUAL,
                "ANNUAL": cls.ANNUAL,
                "ANNUALLY": cls.ANNUAL,
                "YEARLY": cls.ANNUAL,
                "2": cls.SEMI_ANNUAL,
                "SEMI": cls.SEMI_ANNUAL,
                "SEMIANNUAL": cls.SEMI_ANNUAL,
                "SEMI_ANNUAL": cls.SEMI_ANNUAL,
                "4": cls.QUARTERLY,
                "QUARTERLY": cls.QUARTERLY,
                "12": cls.MONTHLY,
                "MONTHLY": cls.MONTHLY,
            }
            if raw in mapping:
                return mapping[raw]
        raise ValidationError(f"Unsupported coupon frequency: {value!r}")


def to_decimal(value: Decimal | int | str | float, field_name: str) -> Decimal:
    """Validate and convert numeric input to a finite Decimal."""
    if isinstance(value, bool) or value is None:
        raise ValidationError(f"{field_name} must be a finite number, got {value!r}")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValidationError(f"{field_name} must be finite, got {value!r}")
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{field_name} must be finite, got {value!r}")
        return Decimal(str(value))
    if isinstance(value, str):
        try:
            d = Decimal(value.strip())
        except Exception as exc:
            raise ValidationError(f"{field_name} is not a valid Decimal: {value!r}") from exc
        if not d.is_finite():
            raise ValidationError(f"{field_name} must be finite, got {value!r}")
        return d
    raise ValidationError(f"{field_name} has unsupported type: {type(value)!r}")


@dataclass(frozen=True)
class BondTermSheet:
    """Immutable fixed-rate or zero-coupon bond term sheet."""

    face_value: Decimal
    coupon_rate: Decimal
    frequency: Frequency
    issue_date: date
    maturity_date: date
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: HolidayCalendar = field(default_factory=HolidayCalendar)
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    end_of_month: bool = False
    redemption_value: Decimal | None = None
    ex_coupon_days: int = 0
    is_zero_coupon: bool = False

    def __post_init__(self) -> None:
        face = to_decimal(self.face_value, "face_value")
        coupon = to_decimal(self.coupon_rate, "coupon_rate")
        freq = Frequency.parse(self.frequency)
        dcc = DayCountConvention.parse(self.day_count)
        bdc = BusinessDayConvention.parse(self.business_day_convention)
        redemption = (
            face
            if self.redemption_value is None
            else to_decimal(self.redemption_value, "redemption_value")
        )

        if face <= Decimal("0"):
            raise ValidationError(f"face_value must be positive, got {face}")
        if coupon < Decimal("0"):
            raise ValidationError(f"coupon_rate cannot be negative, got {coupon}")
        if redemption <= Decimal("0"):
            raise ValidationError(f"redemption_value must be positive, got {redemption}")
        if not isinstance(self.issue_date, date) or not isinstance(self.maturity_date, date):
            raise ValidationError("issue_date and maturity_date must be datetime.date.")
        if self.maturity_date <= self.issue_date:
            raise ValidationError(
                f"maturity_date {self.maturity_date} must be after issue_date {self.issue_date}."
            )
        if not isinstance(self.calendar, HolidayCalendar):
            raise ValidationError("calendar must be a HolidayCalendar instance.")
        if isinstance(self.ex_coupon_days, bool) or not isinstance(self.ex_coupon_days, int):
            raise ValidationError("ex_coupon_days must be an integer.")
        if self.ex_coupon_days < 0:
            raise ValidationError(f"ex_coupon_days cannot be negative, got {self.ex_coupon_days}")

        if self.first_coupon_date is not None:
            if not isinstance(self.first_coupon_date, date):
                raise ValidationError("first_coupon_date must be datetime.date.")
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValidationError(
                    "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date."
                )

        if self.penultimate_coupon_date is not None:
            if not isinstance(self.penultimate_coupon_date, date):
                raise ValidationError("penultimate_coupon_date must be datetime.date.")
            if not (self.issue_date < self.penultimate_coupon_date < self.maturity_date):
                raise ValidationError(
                    "penultimate_coupon_date must satisfy issue_date < penultimate_coupon_date < maturity_date."
                )

        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValidationError(
                "first_coupon_date cannot be after penultimate_coupon_date."
            )

        zero_flag = bool(self.is_zero_coupon) or coupon == Decimal("0")
        if self.is_zero_coupon and coupon != Decimal("0"):
            raise ValidationError("Zero-coupon bond must have coupon_rate == 0.")

        object.__setattr__(self, "face_value", face)
        object.__setattr__(self, "coupon_rate", coupon)
        object.__setattr__(self, "frequency", freq)
        object.__setattr__(self, "day_count", dcc)
        object.__setattr__(self, "business_day_convention", bdc)
        object.__setattr__(self, "redemption_value", redemption)
        object.__setattr__(self, "is_zero_coupon", zero_flag)

    @property
    def effective_redemption(self) -> Decimal:
        """Return guaranteed non-None redemption value."""
        assert self.redemption_value is not None
        return self.redemption_value


@dataclass(frozen=True)
class CouponPeriod:
    """Single accrual and payment period in a bond cash-flow schedule."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    is_stub: bool
    day_count_fraction: Decimal
    period_units: Decimal
    coupon_amount: Decimal
    redemption_amount: Decimal
    total_cashflow: Decimal


@dataclass(frozen=True)
class PricingResult:
    """Bond pricing output at a given settlement date and yield."""

    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    yield_rate: Decimal
    is_ex_coupon: bool


@dataclass(frozen=True)
class RiskMetrics:
    """Analytical interest-rate risk metrics for a fixed-income bond."""

    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
