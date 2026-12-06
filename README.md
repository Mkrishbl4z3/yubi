# BondEngine — High-Precision Bond Pricing Engine

A deterministic, stateless fixed-income pricing, yield-solving, risk analytics, yield-curve Z-spread, and demand-elasticity engine built in Python with dual numeric paths (`Decimal` reference + vectorized `numpy.float64` batch).

> **Interface**: CLI-only (`python -m bondengine ...`). No GUI or web frontend is included.

## Features

- **Exact pricing** — `Decimal` (28/38-digit context) reference path for clean/dirty price and accrued interest
- **Yield solving** — safeguarded Newton–Bisection solver for yield-from-price (clean or dirty)
- **Risk analytics** — Macaulay/Modified duration, convexity, and DV01
- **Yield curves** — YAML curve loading, linear interpolation, curve discounting, and Z-spread solving
- **Schedule engine** — backward-from-maturity schedules with stub handling, EOM rules, and holiday/business-day adjustments
- **Day-count conventions** — `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`
- **Demand elasticity** — log-log OLS calibration (`Q = A * P^(-e)`) and bounded revenue-maximizing issue price
- **Batch pricing** — vectorized NumPy path for 100k+ bonds with parity checks against the Decimal reference
- **Deterministic & concurrency-safe** — pure/stateless functions, `localcontext` precision isolation, thread/process-safe

## Architecture & Execution Flow

```text
  data/bonds.csv + data/curve.yaml
                 |
                 v
        +-----------------+
        |   cli.py /      |
        |   models.py     |  (ValidationError on malformed inputs)
        +--------+--------+
                 |
                 v
   +-------------+-------------+
   |   schedule.py             |  Backward-from-maturity dates,
   |   + calendar.py           |  short/long stubs, EOM, holiday BDC
   |   + daycount.py           |  (30/360 US, 30E/360, ACT/360,
   +-------------+-------------+   ACT/365F, ACT/ACT ISDA & ICMA)
                 |
        +--------+--------+
        |                 |
        v                 v
+---------------+   +---------------+
| pricing.py    |   | batch.py      |  Vectorized float64 SoA /
| (Decimal 38d) |   | (NumPy batch) |  2D cash-flow matrix (100k+)
+-------+-------+   +---------------+
        |
        +---> risk.py (Macaulay, Modified, Convexity, DV01)
        +---> curve.py (Linear interpolation + Z-spread solver)
        +---> elasticity.py (Log-log OLS Q=A*P^(-e) + bounded opt)
        |
        v
  stdout table + results.csv + benchmarks/results.md
```

## Quick Start (Local)

```bash
# Install (editable) with dev dependencies
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Price sample bonds and discount off the sample yield curve (writes results.csv)
python -m bondengine price --bonds data/bonds.csv --curve data/curve.yaml

# Calibrate demand elasticity and compute bounded revenue-maximizing issue price
python -m bondengine elasticity --data data/demand.csv --min-price 98 --max-price 102

# Run the full test suite
pytest

# Regenerate the benchmark report
python -m bondengine benchmark --out benchmarks/results.md
```

## One-Command Container Run

Build the pinned `python:3.12.14-slim` image and run the CLI demo, full test suite, and benchmark report (`benchmarks/results.md`):

```bash
make run
```

To verify zero dependence on local state by exporting `HEAD` into a clean temporary directory and running `make run` there:

```bash
make verify-clean
```

## Repository Layout

```text
.
├── README.md
├── SUBMISSION.md
├── LICENSE
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock
├── data/
│   ├── bonds.csv
│   ├── curve.yaml
│   └── demand.csv
├── benchmarks/
│   └── results.md
├── src/bondengine/
│   ├── __init__.py
│   ├── __main__.py
│   ├── batch.py
│   ├── bench.py
│   ├── calendar.py
│   ├── cli.py
│   ├── curve.py
│   ├── daycount.py
│   ├── elasticity.py
│   ├── errors.py
│   ├── models.py
│   ├── pricing.py
│   ├── risk.py
│   ├── schedule.py
│   └── py.typed
└── tests/
    ├── test_benchmarks.py
    ├── test_curve_elasticity.py
    ├── test_daycount_schedule.py
    ├── test_invariants_hypothesis.py
    └── test_pricing_risk.py
```
