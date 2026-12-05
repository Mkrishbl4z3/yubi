"""Automated latency and throughput benchmark runner for bondengine."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from importlib.metadata import version as pkg_version
import os
from pathlib import Path
import platform
import random
import statistics
import time

import hypothesis
import numpy as np
import pytest
import yaml

from bondengine.batch import BatchRegularInput, price_regular_batch_numpy
from bondengine.daycount import DayCountConvention
from bondengine.models import BondTermSheet, Frequency
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.schedule import generate_schedule


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear percentile on a pre-sorted list."""
    idx = (len(sorted_vals) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def run_benchmark_command(
    out_path: str | Path, seed: int = 42, batch_size: int = 100_000
) -> str:
    """Run latency & throughput benchmarks and write benchmarks/results.md."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    n_single = 500
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    dccs = list(DayCountConvention)
    sample_bonds: list[tuple[BondTermSheet, date, Decimal]] = []
    for _ in range(n_single):
        freq = rng.choice(freqs)
        dcc = rng.choice(dccs)
        years = rng.randint(2, 15)
        issue = date(2020, 1, 15) + timedelta(days=rng.randint(0, 365))
        maturity = date(issue.year + years, issue.month, min(issue.day, 28))
        settle = issue + timedelta(days=rng.randint(10, (maturity - issue).days - 30))
        coupon = Decimal(str(round(rng.uniform(0.01, 0.09), 4)))
        ytm = Decimal(str(round(rng.uniform(-0.01, 0.12), 4)))
        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=coupon,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            day_count=dcc,
        )
        sample_bonds.append((bond, settle, ytm))

    price_lat_us: list[float] = []
    solve_lat_us: list[float] = []
    for bond, settle, ytm in sample_bonds:
        sched = generate_schedule(bond)
        t0 = time.perf_counter_ns()
        res = price_from_yield(bond, ytm, settle, sched)
        t1 = time.perf_counter_ns()
        _ = yield_from_price(bond, res.clean_price, settle, price_type="clean", schedule=sched)
        t2 = time.perf_counter_ns()
        price_lat_us.append((t1 - t0) / 1_000.0)
        solve_lat_us.append((t2 - t1) / 1_000.0)

    price_lat_us.sort()
    solve_lat_us.sort()

    n_dec = 2_000
    t_dec_0 = time.perf_counter()
    for i in range(n_dec):
        bond, settle, ytm = sample_bonds[i % n_single]
        price_from_yield(bond, ytm, settle)
    t_dec_1 = time.perf_counter()
    dec_elapsed = t_dec_1 - t_dec_0
    dec_throughput = n_dec / dec_elapsed

    face_arr = np.full(batch_size, 1000.0, dtype=np.float64)
    cpn_arr = np_rng.uniform(0.0, 0.09, size=batch_size)
    freq_arr = np_rng.choice(np.array([1.0, 2.0, 4.0, 12.0], dtype=np.float64), size=batch_size)
    red_arr = np.full(batch_size, 1000.0, dtype=np.float64)
    y_arr = np_rng.uniform(-0.01, 0.12, size=batch_size)
    m_arr = np_rng.integers(2, 60, size=batch_size)
    alpha_arr = np_rng.uniform(0.0, 0.99, size=batch_size)
    z_arr = cpn_arr == 0.0
    batch_in = BatchRegularInput(
        face_values=face_arr,
        coupon_rates=cpn_arr,
        frequencies=freq_arr,
        redemptions=red_arr,
        yields=y_arr,
        remaining_periods=m_arr,
        alphas=alpha_arr,
        zero_coupon_units=m_arr.astype(np.float64) - alpha_arr,
        is_zero_coupon=z_arr,
        is_ex_coupon=np.zeros(batch_size, dtype=bool),
    )

    _ = price_regular_batch_numpy(batch_in)
    np_times: list[float] = []
    for _ in range(5):
        t_np_0 = time.perf_counter()
        _ = price_regular_batch_numpy(batch_in)
        t_np_1 = time.perf_counter()
        np_times.append(t_np_1 - t_np_0)
    np_elapsed = statistics.median(np_times)
    np_throughput = batch_size / np_elapsed
    speedup = np_throughput / dec_throughput

    cpu_label = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
    pbench_ver = pkg_version("pytest-benchmark")
    md = "\n".join(
        [
            "# Benchmark Results",
            "",
            "## Environment & Baseline Assumptions",
            f"- **Python**: `{platform.python_version()}` ({platform.machine()})",
            f"- **OS**: `{platform.system()} {platform.release()}`",
            f"- **CPU**: `{cpu_label}` ({os.cpu_count()} logical cores)",
            f"- **Libraries**: `numpy=={np.__version__}`, `pyyaml=={yaml.__version__}`, `pytest=={pytest.__version__}`, `hypothesis=={hypothesis.__version__}`, `pytest-benchmark=={pbench_ver}`",
            f"- **Random Seed**: `{seed}`",
            f"- **Dataset Sizes**: `{n_single}` single-bond latency samples; `{n_dec}` end-to-end Decimal throughput bonds; `{batch_size:,}` NumPy vectorized batch bonds (median of 5 runs after warm-up).",
            "- **Baseline Assumptions**: Single-bond latency uses pre-built `BondTermSheet` and `generate_schedule` passed into `price_from_yield`/`yield_from_price`; Decimal throughput includes per-bond schedule generation (`price_from_yield(bond, y, settle)`); NumPy batch throughput measures vectorized `price_regular_batch_numpy` over contiguous `float64` struct-of-arrays.",
            "",
            "## Single-Bond Latency (Decimal Reference Path)",
            "| Operation | p50 (us) | p95 (us) | p99 (us) |",
            "|---|---:|---:|---:|",
            f"| Price from Yield | {_percentile(price_lat_us, 0.50):.2f} | {_percentile(price_lat_us, 0.95):.2f} | {_percentile(price_lat_us, 0.99):.2f} |",
            f"| Yield from Price (Newton+Bisection) | {_percentile(solve_lat_us, 0.50):.2f} | {_percentile(solve_lat_us, 0.95):.2f} | {_percentile(solve_lat_us, 0.99):.2f} |",
            "",
            "## Batch Throughput: Decimal vs Vectorized NumPy",
            "| Path | Bonds | Elapsed (s) | Throughput (bonds/sec) | Speedup vs Decimal |",
            "|---|---:|---:|---:|---:|",
            f"| Decimal Reference Path | {n_dec:,} | {dec_elapsed:.4f} | {dec_throughput:,.1f} | 1.0x |",
            f"| NumPy Vectorized (`float64`) | {batch_size:,} | {np_elapsed:.6f} | {np_throughput:,.1f} | {speedup:,.1f}x |",
            "",
        ]
    )
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(md, encoding="utf-8")
    print(md)
    return md
