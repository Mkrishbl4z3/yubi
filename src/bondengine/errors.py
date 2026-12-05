"""Typed exception hierarchy for the bond pricing engine."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class ValidationError(BondEngineError, ValueError):
    """Raised when bond term-sheet or pricing inputs fail validation."""


class CalendarError(BondEngineError, ValueError):
    """Raised on invalid calendar or business-day convention configuration."""


class DayCountError(BondEngineError, ValueError):
    """Raised on invalid day-count inputs or unsupported conventions."""


class ScheduleError(BondEngineError, ValueError):
    """Raised when a consistent cash-flow schedule cannot be constructed."""


class ConvergenceError(BondEngineError, RuntimeError):
    """Raised when a numerical root solver fails to bracket or converge."""


class CurveError(BondEngineError, ValueError):
    """Raised on malformed yield curves or invalid curve interpolation."""


class ElasticityError(BondEngineError, ValueError):
    """Raised on invalid demand observations or elasticity bounds."""
