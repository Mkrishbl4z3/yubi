"""pytest-benchmark suite for single-bond and 100k batch pricing."""

from datetime import date
from decimal import Decimal
import numpy as np

from bondengine.batch import BatchRegularInput, price_regular_batch_numpy
from bondengine.daycount import DayCountConvention
from bondengine.models import BondTermSheet, Frequency
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.schedule import generate_schedule


def _sample_bond() -> tuple[BondTermSheet, date, Decimal]:
    bond = BondTermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    return bond, date(2025, 4, 10), Decimal("0.055")


def test_benchmark_single_bond_price(benchmark) -> None:
    bond, settle, ytm = _sample_bond()
    sched = generate_schedule(bond)
    res = benchmark(price_from_yield, bond, ytm, settle, sched)
    assert res.clean_price > Decimal("0")


def test_benchmark_single_bond_yield_solve(benchmark) -> None:
    bond, settle, ytm = _sample_bond()
    sched = generate_schedule(bond)
    target = price_from_yield(bond, ytm, settle, sched).clean_price
    solved = benchmark(yield_from_price, bond, target, settle, "clean", None, Decimal("10.0"), Decimal("1e-12"), 100, sched)
    assert abs(solved - ytm) < Decimal("1e-10")


def test_benchmark_numpy_100k_batch(benchmark) -> None:
    n = 100_000
    rng = np.random.default_rng(42)
    batch = BatchRegularInput(
        face_values=np.full(n, 1000.0, dtype=np.float64),
        coupon_rates=rng.uniform(0.01, 0.08, size=n),
        frequencies=rng.choice(np.array([1.0, 2.0, 4.0, 12.0]), size=n),
        redemptions=np.full(n, 1000.0, dtype=np.float64),
        yields=rng.uniform(-0.01, 0.12, size=n),
        remaining_periods=rng.integers(2, 60, size=n),
        alphas=rng.uniform(0.0, 0.99, size=n),
        zero_coupon_units=np.ones(n, dtype=np.float64),
        is_zero_coupon=np.zeros(n, dtype=bool),
        is_ex_coupon=np.zeros(n, dtype=bool),
    )
    out = benchmark(price_regular_batch_numpy, batch)
    assert len(out.clean_prices) == n
