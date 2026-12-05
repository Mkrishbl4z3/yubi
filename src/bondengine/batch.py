"""Vectorized NumPy float64 batch bond pricing path with Decimal parity."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np

from bondengine.errors import ValidationError
from bondengine.models import BondTermSheet
from bondengine.pricing import remaining_cashflows


@dataclass(frozen=True)
class BatchRegularInput:
    """Struct-of-arrays input for vectorized regular/zero-coupon bond pricing."""

    face_values: np.ndarray
    coupon_rates: np.ndarray
    frequencies: np.ndarray
    redemptions: np.ndarray
    yields: np.ndarray
    remaining_periods: np.ndarray
    alphas: np.ndarray
    zero_coupon_units: np.ndarray
    is_zero_coupon: np.ndarray
    is_ex_coupon: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.face_values)
        arrays = (
            self.face_values,
            self.coupon_rates,
            self.frequencies,
            self.redemptions,
            self.yields,
            self.remaining_periods,
            self.alphas,
            self.zero_coupon_units,
            self.is_zero_coupon,
            self.is_ex_coupon,
        )
        if any(arr.ndim != 1 or len(arr) != n for arr in arrays):
            raise ValidationError("All BatchRegularInput arrays must be 1D of equal length.")


@dataclass(frozen=True)
class BatchScheduleInput:
    """Padded 2D cash-flow matrix representation for arbitrary bonds (including stubs)."""

    cf_matrix: np.ndarray
    u_matrix: np.ndarray
    frequencies: np.ndarray
    yields: np.ndarray
    accrued: np.ndarray


@dataclass(frozen=True)
class BatchPricingResult:
    """Vectorized float64 pricing output."""

    clean_prices: np.ndarray
    dirty_prices: np.ndarray
    accrued_interest: np.ndarray


def price_regular_batch_numpy(batch: BatchRegularInput) -> BatchPricingResult:
    """Price N regular or zero-coupon bonds simultaneously using vectorized float64 math."""
    f = batch.frequencies.astype(np.float64, copy=False)
    y = batch.yields.astype(np.float64, copy=False)
    face = batch.face_values.astype(np.float64, copy=False)
    c_rate = batch.coupon_rates.astype(np.float64, copy=False)
    redemption = batch.redemptions.astype(np.float64, copy=False)
    m = batch.remaining_periods.astype(np.float64, copy=False)
    alpha = batch.alphas.astype(np.float64, copy=False)
    z_flag = batch.is_zero_coupon
    ex_flag = batch.is_ex_coupon

    if np.any(face <= 0.0) or np.any(redemption <= 0.0) or np.any(c_rate < 0.0):
        raise ValidationError("Invalid face value, redemption, or coupon rate in batch.")
    if np.any((f != 1.0) & (f != 2.0) & (f != 4.0) & (f != 12.0)):
        raise ValidationError("Batch frequencies must be in {1, 2, 4, 12}.")

    r = y / f
    if np.any(1.0 + r <= 0.0):
        raise ValidationError("Batch contains yield at or below compounding pole -f.")

    log1p_r = np.log1p(r)
    w = 1.0 - alpha
    c_amt = face * c_rate / f

    # Numerically stable annuity factor sum_{k=1..m} (1+r)^(-k)
    small_r = np.abs(r) < 1e-12
    safe_r = np.where(small_r, 1.0, r)
    annuity = np.where(
        small_r,
        m - 0.5 * m * (m + 1.0) * r,
        -np.expm1(-m * log1p_r) / safe_r,
    )

    coupon_pv = np.exp(alpha * log1p_r) * c_amt * annuity
    coupon_pv = np.where(ex_flag, coupon_pv - c_amt * np.exp(-w * log1p_r), coupon_pv)
    redemp_pv = redemption * np.exp(-(w + m - 1.0) * log1p_r)
    regular_dirty = coupon_pv + redemp_pv

    zcb_dirty = redemption * np.exp(-batch.zero_coupon_units * log1p_r)
    dirty = np.where(z_flag, zcb_dirty, regular_dirty)

    accrued = np.where(
        z_flag,
        0.0,
        np.where(ex_flag, -c_amt * (1.0 - alpha), c_amt * alpha),
    )
    clean = dirty - accrued
    return BatchPricingResult(
        clean_prices=clean,
        dirty_prices=dirty,
        accrued_interest=accrued,
    )


def price_schedule_batch_numpy(batch: BatchScheduleInput) -> BatchPricingResult:
    """Price N arbitrary bonds (including stub schedules) via vectorized 2D matrix ops."""
    f = batch.frequencies.astype(np.float64, copy=False)
    y = batch.yields.astype(np.float64, copy=False)
    r = y / f
    if np.any(1.0 + r <= 0.0):
        raise ValidationError("Batch contains yield at or below compounding pole -f.")

    log1p_r = np.log1p(r)[:, None]
    discounts = np.exp(-batch.u_matrix * log1p_r)
    dirty = np.einsum("ij,ij->i", batch.cf_matrix, discounts)
    accrued = batch.accrued.astype(np.float64, copy=False)
    clean = dirty - accrued
    return BatchPricingResult(
        clean_prices=clean,
        dirty_prices=dirty,
        accrued_interest=accrued,
    )


def build_schedule_batch(
    bonds: Sequence[BondTermSheet],
    settlements: Sequence[date],
    yields: Sequence[Decimal | float | int | str],
) -> BatchScheduleInput:
    """Convert a sequence of BondTermSheets into padded NumPy arrays for batch pricing."""
    n = len(bonds)
    if len(settlements) != n or len(yields) != n:
        raise ValidationError("bonds, settlements, and yields must have identical length.")
    if n == 0:
        return BatchScheduleInput(
            cf_matrix=np.zeros((0, 0), dtype=np.float64),
            u_matrix=np.zeros((0, 0), dtype=np.float64),
            frequencies=np.zeros((0,), dtype=np.float64),
            yields=np.zeros((0,), dtype=np.float64),
            accrued=np.zeros((0,), dtype=np.float64),
        )

    extracted: list[list[tuple[float, float]]] = []
    accrued = np.empty(n, dtype=np.float64)
    freqs = np.empty(n, dtype=np.float64)
    y_arr = np.empty(n, dtype=np.float64)
    max_len = 0

    for idx, (bond, settle, y_val) in enumerate(zip(bonds, settlements, yields)):
        flows, ai, _ = remaining_cashflows(bond, settle)
        extracted.append([(float(u), float(cf)) for u, cf in flows])
        if len(flows) > max_len:
            max_len = len(flows)
        accrued[idx] = float(ai)
        freqs[idx] = float(bond.frequency.value)
        y_arr[idx] = float(y_val)

    cf_mat = np.zeros((n, max_len), dtype=np.float64)
    u_mat = np.zeros((n, max_len), dtype=np.float64)
    for idx, flow_list in enumerate(extracted):
        for col, (u_val, cf_val) in enumerate(flow_list):
            u_mat[idx, col] = u_val
            cf_mat[idx, col] = cf_val

    return BatchScheduleInput(
        cf_matrix=cf_mat,
        u_matrix=u_mat,
        frequencies=freqs,
        yields=y_arr,
        accrued=accrued,
    )


def price_bonds_numpy(
    bonds: Sequence[BondTermSheet],
    settlements: Sequence[date],
    yields: Sequence[Decimal | float | int | str],
) -> BatchPricingResult:
    """Convenience wrapper: convert BondTermSheets and price via NumPy."""
    batch = build_schedule_batch(bonds, settlements, yields)
    return price_schedule_batch_numpy(batch)
