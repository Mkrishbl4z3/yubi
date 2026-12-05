"""Constant-elasticity bond demand calibration and bounded revenue optimization."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Sequence

from bondengine.daycount import DECIMAL_CONTEXT
from bondengine.errors import ElasticityError
from bondengine.models import to_decimal


@dataclass(frozen=True)
class ElasticityCalibration:
    """Calibrated parameters for Q = A * P^(-e)."""

    elasticity: Decimal
    scale_a: Decimal
    r_squared: Decimal
    observations: int


def calibrate_elasticity(
    observations: Sequence[tuple[Decimal | float | int | str, Decimal | float | int | str]],
) -> ElasticityCalibration:
    """Calibrate Q = A * P^(-e) from (price, quantity) pairs via log-log OLS."""
    if len(observations) < 2:
        raise ElasticityError("At least 2 (price, quantity) observations are required.")

    with localcontext(DECIMAL_CONTEXT):
        xs: list[Decimal] = []
        ys: list[Decimal] = []
        for idx, pair in enumerate(observations):
            if len(pair) != 2:
                raise ElasticityError(f"Observation {idx} must be a (price, quantity) pair.")
            p = to_decimal(pair[0], f"price[{idx}]")
            q = to_decimal(pair[1], f"quantity[{idx}]")
            if p <= Decimal("0") or q <= Decimal("0"):
                raise ElasticityError(
                    f"Observation {idx} must have strictly positive price and quantity, got ({p}, {q})."
                )
            xs.append(p.ln())
            ys.append(q.ln())

        n = Decimal(len(xs))
        x_mean = sum(xs, Decimal("0")) / n
        y_mean = sum(ys, Decimal("0")) / n

        sxx = sum(((x - x_mean) ** 2 for x in xs), Decimal("0"))
        if sxx == Decimal("0"):
            raise ElasticityError("All observed prices are identical; slope is unidentifiable.")

        sxy = sum(((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)), Decimal("0"))
        syy = sum(((y - y_mean) ** 2 for y in ys), Decimal("0"))

        slope = sxy / sxx
        intercept = y_mean - slope * x_mean
        elasticity = -slope
        scale_a = intercept.exp()

        if syy == Decimal("0"):
            r_squared = Decimal("1")
        else:
            ss_res = sum(
                (((y - (intercept + slope * x)) ** 2) for x, y in zip(xs, ys)),
                Decimal("0"),
            )
            r_squared = Decimal("1") - (ss_res / syy)

        return ElasticityCalibration(
            elasticity=elasticity,
            scale_a=scale_a,
            r_squared=r_squared,
            observations=len(xs),
        )


def predict_demand(calibration: ElasticityCalibration, price: Decimal | float | int | str) -> Decimal:
    """Evaluate Q(P) = A * P^(-e) at a given positive issue price."""
    p = to_decimal(price, "price")
    if p <= Decimal("0"):
        raise ElasticityError(f"price must be strictly positive, got {p}")
    with localcontext(DECIMAL_CONTEXT):
        return calibration.scale_a * (p ** (-calibration.elasticity))


def optimal_issue_price(
    calibration: ElasticityCalibration,
    min_price: Decimal | float | int | str,
    max_price: Decimal | float | int | str,
) -> tuple[Decimal, Decimal]:
    """Compute revenue-maximizing issue price and revenue within [min_price, max_price].

    Under constant elasticity Q(P) = A * P^(-e), revenue R(P) = A * P^(1 - e) is monotonic:
    - If e < 1 (inelastic), R'(P) > 0, so revenue peaks at max_price.
    - If e > 1 (elastic), R'(P) < 0, so revenue peaks at min_price.
    - If e == 1 (unit elastic), revenue is constant across [min_price, max_price].
    """
    p_min = to_decimal(min_price, "min_price")
    p_max = to_decimal(max_price, "max_price")
    if p_min <= Decimal("0") or p_max <= Decimal("0"):
        raise ElasticityError("Price bounds must be strictly positive.")
    if p_min > p_max:
        raise ElasticityError(f"min_price ({p_min}) cannot exceed max_price ({p_max}).")

    with localcontext(DECIMAL_CONTEXT):
        rev_min = p_min * predict_demand(calibration, p_min)
        rev_max = p_max * predict_demand(calibration, p_max)
        if rev_max > rev_min:
            return p_max, rev_max
        return p_min, rev_min
