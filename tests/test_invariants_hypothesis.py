"""Property-based, out-of-sample 10k parity, schedule invariant, and concurrency tests."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, timedelta
from decimal import Decimal
import random

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from bondengine.batch import build_schedule_batch, price_schedule_batch_numpy
from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCountConvention, add_months, year_fraction
from bondengine.models import BondTermSheet, Frequency
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.schedule import generate_schedule


def _generate_seeded_dataset(
    n: int, seed: int
) -> tuple[list[BondTermSheet], list[date], list[Decimal]]:
    """Deterministic out-of-sample randomized bond generator."""
    rng = random.Random(seed)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    dccs = list(DayCountConvention)
    bdcs = list(BusinessDayConvention)
    cal = HolidayCalendar.from_dates([date(2025, 1, 1), date(2025, 12, 25), date(2026, 1, 1)])

    bonds: list[BondTermSheet] = []
    settlements: list[date] = []
    yields: list[Decimal] = []

    for i in range(n):
        freq = rng.choice(freqs)
        dcc = rng.choice(dccs)
        bdc = rng.choice(bdcs)
        face = Decimal(rng.choice(["100", "1000", "10000"]))
        redemption = face if rng.random() < 0.9 else face * Decimal("1.02")
        is_zcb = rng.random() < 0.1
        coupon = Decimal("0") if is_zcb else Decimal(str(round(rng.uniform(0.005, 0.10), 4)))
        issue = date(2022, 1, 1) + timedelta(days=rng.randint(0, 730))
        years = rng.randint(1, 12)
        maturity = add_months(issue, years * 12, eom=False)
        # Introduce occasional short first stubs
        if rng.random() < 0.2:
            maturity = maturity + timedelta(days=rng.randint(1, 20))
        if maturity <= issue:
            maturity = issue + timedelta(days=365)

        span_days = (maturity - issue).days
        settle = issue + timedelta(days=rng.randint(0, span_days - 1))
        ytm = Decimal(str(round(rng.uniform(-0.02, 0.15), 4)))
        ex_days = 7 if (not is_zcb and span_days > 400 and rng.random() < 0.1) else 0

        bonds.append(
            BondTermSheet(
                face_value=face,
                coupon_rate=coupon,
                frequency=freq,
                issue_date=issue,
                maturity_date=maturity,
                day_count=dcc,
                business_day_convention=bdc,
                calendar=cal,
                redemption_value=redemption,
                ex_coupon_days=ex_days,
            )
        )
        settlements.append(settle)
        yields.append(ytm)
    return bonds, settlements, yields


def _price_chunk(items: list[tuple[BondTermSheet, date, Decimal]]) -> list[tuple[Decimal, Decimal, Decimal]]:
    """Top-level worker function (pickle-safe for ProcessPoolExecutor)."""
    out: list[tuple[Decimal, Decimal, Decimal]] = []
    for bond, settle, ytm in items:
        res = price_from_yield(bond, ytm, settle)
        out.append((res.clean_price, res.dirty_price, res.accrued_interest))
    return out


class TestInvariantsAndParity:
    def test_10k_out_of_sample_schedule_and_decimal_numpy_parity(self) -> None:
        n = 10_000
        bonds, settlements, yields = _generate_seeded_dataset(n=n, seed=20261205)

        dec_clean = np.empty(n, dtype=np.float64)
        dec_dirty = np.empty(n, dtype=np.float64)
        dec_ai = np.empty(n, dtype=np.float64)

        for i, (bond, settle, ytm) in enumerate(zip(bonds, settlements, yields)):
            sched = generate_schedule(bond)
            # Schedule structural invariants (checked on first 1,000 for speed, pricing on all 10k)
            if i < 1_000:
                for k in range(len(sched)):
                    assert sched[k].coupon_amount >= Decimal("0")
                    assert sched[k].total_cashflow >= Decimal("0")
                    if k > 0:
                        assert sched[k].accrual_start == sched[k - 1].accrual_end
                        assert sched[k].payment_date >= sched[k - 1].payment_date
                assert sched[-1].redemption_amount == bond.effective_redemption
                # Convention sum check for additive conventions
                if bond.day_count in (DayCountConvention.ACT_360, DayCountConvention.ACT_365F, DayCountConvention.ACT_ACT_ISDA):
                    total_dcf = sum((p.day_count_fraction for p in sched), Decimal("0"))
                    direct_dcf = year_fraction(bond.issue_date, bond.maturity_date, bond.day_count)
                    assert abs(total_dcf - direct_dcf) < Decimal("1e-22")

            res = price_from_yield(bond, ytm, settle, sched)
            assert res.dirty_price == res.clean_price + res.accrued_interest
            if not res.is_ex_coupon:
                assert res.accrued_interest >= Decimal("0")
                max_cpn = max(p.coupon_amount for p in sched)
                assert res.accrued_interest <= max_cpn

            dec_clean[i] = float(res.clean_price)
            dec_dirty[i] = float(res.dirty_price)
            dec_ai[i] = float(res.accrued_interest)

        batch = build_schedule_batch(bonds, settlements, yields)
        np_res = price_schedule_batch_numpy(batch)

        faces = np.array([float(b.face_value) for b in bonds], dtype=np.float64)
        rel_clean_err = np.max(np.abs(np_res.clean_prices - dec_clean) / faces)
        rel_dirty_err = np.max(np.abs(np_res.dirty_prices - dec_dirty) / faces)
        rel_ai_err = np.max(np.abs(np_res.accrued_interest - dec_ai) / faces)

        assert rel_clean_err < 1e-10
        assert rel_dirty_err < 1e-10
        assert rel_ai_err < 1e-12

    def test_concurrency_bit_identical_10k_bonds(self) -> None:
        n = 10_000
        bonds, settlements, yields = _generate_seeded_dataset(n=n, seed=777)
        items = list(zip(bonds, settlements, yields))

        baseline = _price_chunk(items)

        chunk_size = 2_500
        chunks = [items[i : i + chunk_size] for i in range(0, n, chunk_size)]

        with ThreadPoolExecutor(max_workers=4) as t_pool:
            t_results = [row for part in t_pool.map(_price_chunk, chunks) for row in part]
        assert t_results == baseline

        with ProcessPoolExecutor(max_workers=4) as p_pool:
            p_results = [row for part in p_pool.map(_price_chunk, chunks) for row in part]
        assert p_results == baseline

    @given(
        face=st.sampled_from([Decimal("100"), Decimal("1000")]),
        coupon=st.decimals(min_value="0", max_value="0.12", places=4),
        freq=st.sampled_from(list(Frequency)),
        dcc=st.sampled_from(list(DayCountConvention)),
        years=st.integers(min_value=1, max_value=15),
        settle_offset=st.integers(min_value=0, max_value=360),
        y1=st.decimals(min_value="-0.02", max_value="0.15", places=4),
        dy=st.decimals(min_value="0.0005", max_value="0.05", places=4),
    )
    @settings(max_examples=75, deadline=None)
    def test_hypothesis_round_trip_monotonicity_and_parity(
        self,
        face: Decimal,
        coupon: Decimal,
        freq: Frequency,
        dcc: DayCountConvention,
        years: int,
        settle_offset: int,
        y1: Decimal,
        dy: Decimal,
    ) -> None:
        issue = date(2024, 1, 15)
        maturity = date(issue.year + years, 1, 15)
        settle = issue + timedelta(days=min(settle_offset, (maturity - issue).days - 1))

        bond = BondTermSheet(
            face_value=face,
            coupon_rate=coupon,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            day_count=dcc,
        )
        sched = generate_schedule(bond)
        r1 = price_from_yield(bond, y1, settle, sched)
        r2 = price_from_yield(bond, y1 + dy, settle, sched)

        # Invariant 1: dirty = clean + accrued
        assert r1.dirty_price == r1.clean_price + r1.accrued_interest
        # Invariant 2: monotonicity
        assert r2.dirty_price < r1.dirty_price
        # Invariant 3: round-trip within 1e-8
        solved_y = yield_from_price(bond, r1.clean_price, settle, price_type="clean", schedule=sched)
        r_back = price_from_yield(bond, solved_y, settle, sched)
        assert abs(r_back.clean_price - r1.clean_price) < Decimal("1e-8")
        # Invariant 4: Decimal vs NumPy parity
        np_res = price_schedule_batch_numpy(build_schedule_batch([bond], [settle], [y1]))
        assert abs(np_res.clean_prices[0] - float(r1.clean_price)) / float(face) < 1e-10
