# High-Precision Bond Pricing Engine (`bondengine`)

A deterministic, stateless fixed-income pricing, yield-solving, risk analytics, yield-curve Z-spread, and demand-elasticity engine built in Python 3.12 with dual numeric paths (`Decimal` reference + vectorized `numpy.float64` batch).

> **User Interface Scope**: This repository intentionally provides a **CLI-only** interface (`python -m bondengine ...`). No GUI or web frontend is included.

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

## One-Command Container Run

Build the pinned `python:3.12.14-slim` image and run the CLI demo, full test suite, and benchmark report (`benchmarks/results.md`) in under 3 minutes:

```bash
make run
```

To verify zero dependence on local state by exporting `HEAD` into a clean temporary directory and running `make run` there:

```bash
make verify-clean
```

## Local CLI & Test Execution

```bash
# CLI pricing on sample bonds and yield curve (writes results.csv)
python -m bondengine price --bonds data/bonds.csv --curve data/curve.yaml

# Demand elasticity calibration & bounded revenue optimization
python -m bondengine elasticity --data data/demand.csv --min-price 98 --max-price 102

# Run full test suite (unit, textbook day-count, Hypothesis, 10k parity, concurrency, benchmark)
pytest

# Regenerate benchmark report
python -m bondengine benchmark --out benchmarks/results.md
```

## Repository Layout

```text
yubi-challenge-ROLLNO/
├── README.md
├── SUBMISSION.md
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
│   └── schedule.py
└── tests/
    ├── test_benchmarks.py
    ├── test_curve_elasticity.py
    ├── test_daycount_schedule.py
    ├── test_invariants_hypothesis.py
    └── test_pricing_risk.py
```
