"""High-Precision Fixed-Income Bond Pricing Engine."""

__version__ = "0.1.0"

from bondengine.batch import (
    BatchPricingResult,
    BatchRegularInput,
    BatchScheduleInput,
    build_schedule_batch,
    price_bonds_numpy,
    price_regular_batch_numpy,
    price_schedule_batch_numpy,
)
from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.curve import CurvePoint, YieldCurve, price_on_curve, solve_spread_to_curve
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.elasticity import (
    ElasticityCalibration,
    calibrate_elasticity,
    optimal_issue_price,
    predict_demand,
)
from bondengine.errors import (
    BondEngineError,
    CalendarError,
    ConvergenceError,
    CurveError,
    DayCountError,
    ElasticityError,
    ScheduleError,
    ValidationError,
)
from bondengine.models import (
    BondTermSheet,
    CouponPeriod,
    Frequency,
    PricingResult,
    RiskMetrics,
)
from bondengine.pricing import (
    accrued_interest,
    price_from_yield,
    quantize_decimal,
    yield_from_price,
)
from bondengine.risk import compute_risk_metrics
from bondengine.schedule import generate_schedule

__all__ = [
    "BatchPricingResult",
    "BatchRegularInput",
    "BatchScheduleInput",
    "BondEngineError",
    "BondTermSheet",
    "BusinessDayConvention",
    "CalendarError",
    "ConvergenceError",
    "CouponPeriod",
    "CurveError",
    "CurvePoint",
    "DayCountConvention",
    "DayCountError",
    "ElasticityCalibration",
    "ElasticityError",
    "Frequency",
    "HolidayCalendar",
    "PricingResult",
    "RiskMetrics",
    "ScheduleError",
    "ValidationError",
    "YieldCurve",
    "accrued_interest",
    "build_schedule_batch",
    "calibrate_elasticity",
    "compute_risk_metrics",
    "generate_schedule",
    "optimal_issue_price",
    "predict_demand",
    "price_bonds_numpy",
    "price_from_yield",
    "price_on_curve",
    "price_regular_batch_numpy",
    "price_schedule_batch_numpy",
    "quantize_decimal",
    "solve_spread_to_curve",
    "year_fraction",
    "yield_from_price",
]
