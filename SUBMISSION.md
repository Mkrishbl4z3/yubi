Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Mugesh Krishna H
Institution & Roll Identifier: VIT | 23BCE0469
GitHub Repository Link: https://github.com/Mkrishbl4z3/yubi.git
Target Commit Hash: Submitted via main HEAD

## 1. Problem Definition
Fixed-income valuation requires deterministic pricing across market day-count conventions, irregular stub schedules, holiday adjustments, yield solving, rate sensitivities, curve discounting, and issuance demand optimization without sacrificing batch throughput. Pure floating-point introduces accounting drift, while scalar `Decimal` loops bottleneck at 100k+ bond scale.

## 2. Solution Approach with Usecase
An analyst supplies `data/bonds.csv` and `data/curve.yaml` and runs `python -m bondengine price --bonds data/bonds.csv --curve data/curve.yaml`. The engine:
1. Parses inputs into frozen `BondTermSheet` dataclasses, failing loudly via typed exceptions (`ValidationError`, `ScheduleError`, `ConvergenceError`).
2. Builds backward-from-maturity schedules (`schedule.py`) with calendar adjustments (`calendar.py`) and exact day counts (`daycount.py`).
3. Prices bonds, solves YTM (`pricing.py`), computes duration/convexity/DV01 (`risk.py`), and solves Z-spreads (`curve.py`).
4. Prints an ASCII table and writes `results.csv`. Separately, `elasticity.py` calibrates `Q = A * P^(-e)` via log-log OLS and finds bounded revenue-maximizing issue prices; `batch.py` prices 100k+ bonds via vectorized NumPy.

Trade-off: Dual paths (`Decimal` reference + `numpy.float64` batch) preserve exact accounting for single quotes while scaling batch valuation.

## 3. User Interface Design
The engine exposes a strictly CLI-only interface (`python -m bondengine {price,benchmark,elasticity}`). No GUI is applicable; tables print to stdout and write to `results.csv` or `benchmarks/results.md`.

## 4. System Architecture & Technical Approach
**Mathematical Formulation**:
For remaining cash flows $CF_i$ at period counts $u_i = f \cdot t_i$ and yield $y$ with frequency $f \in \{1,2,4,12\}$:
$$P_{\text{dirty}}(y) = \sum_{i=1}^{m} \frac{CF_i}{(1 + y/f)^{f \cdot t_i}}$$
With period elapsed fraction $\alpha = \frac{\text{dcf}(d_{\text{start}}, S)}{\text{dcf}(d_{\text{start}}, d_{\text{end}})}$, accrued interest is $AI = C \cdot \alpha$ (cum-coupon) or $-C(1-\alpha)$ (ex-coupon), and $P_{\text{clean}} = P_{\text{dirty}} - AI$. Risk sensitivities:
$$D_{\text{Mac}} = \frac{1}{P}\sum t_i PV_i, \quad D_{\text{Mod}} = \frac{D_{\text{Mac}}}{1+y/f}, \quad \text{Conv} = \frac{\sum t_i(t_i + 1/f)PV_i}{P(1+y/f)^2}, \quad \text{DV01} = P \cdot D_{\text{Mod}} \cdot 10^{-4}$$

**Data Structures & Algorithms**:
- Frozen dataclasses eliminate shared mutable state.
- `add_months(anchor, -k * step, eom)` computes dates from the anchor so day-31 EOM rules persist across February.
- `yield_from_price` and `solve_spread_to_curve` use safeguarded Newton-Raphson with strict `[lo, hi]` bracketing and automatic bisection fallback.
- `batch.py` uses contiguous `float64` struct-of-arrays (`BatchRegularInput`) and padded 2D cash-flow matrices (`BatchScheduleInput`), using `log1p`/`expm1` for stability near `y = 0`.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants**: `price(yield(price))` round-trips within `1e-8`; par pricing at `y == c` on coupon dates; strict monotonicity; exact `dirty == clean + accrued` (38-digit computation quantized to `1e-16`); `AI == 0` on coupon dates and `<= coupon`; sorted non-negative schedules ending in redemption; `Decimal` vs `NumPy` parity `< 1e-10` relative across 10k seeded bonds; `hypothesis` property checks.
- **Concurrency Guarantee**: All pricing functions are pure, stateless, and isolate `Decimal` precision via `localcontext(...)`. Pricing 10,000 randomized bonds across `ThreadPoolExecutor(4)` and `ProcessPoolExecutor(4)` is verified bit-identical to single-threaded execution.
- **Edge Cases**: Feb 29 leap years, 30/360 US Feb EOM and 31st-day clamping, short/long first and last stubs, zero-coupon, ex-coupon, negative/zero yields, 7-day/50-year maturities, and holiday shifts.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Windows 11, Python `3.12.14` (AMD64), Intel64 (24 logical cores), `numpy==2.5.5`, `pyyaml==6.0.4`, `pytest==9.2.0`, `hypothesis==6.170.28`, `pytest-benchmark==5.3.1`, seed `42` (end-to-end runtime `102.10s`).
- **Single-Bond Price (`Decimal`, 500 bonds)**: p50 `900.10 us`, p95 `6,821.20 us`, p99 `10,841.57 us`.
- **Single-Bond Yield Solve (`Decimal`, 500 bonds)**: p50 `5,713.25 us`, p95 `45,900.74 us`, p99 `72,470.45 us`.
- **Throughput**: Decimal (`2,000` bonds) = `651.8 bonds/sec` (`3.0683 s`); NumPy `float64` (`100,000` bonds) = `8,379,560.6 bonds/sec` (`0.011934 s`), a **12,855.3x** speedup.

## 7. Trade-Off Analysis & Scalability Limits
At **10x scale** (`1,000,000+` bonds or `100k` curve valuations):
1. **Bottleneck**: Python `BondTermSheet` + schedule loop instantiation caps scalar throughput at `~650 bonds/sec`, and dense `(1M, 120)` cash-flow matrices consume `~960 MB` RAM each.
2. **Remediation**: Store static terms in columnar Arrow/Parquet buffers and stream chunked `BatchRegularInput` or sparse CSR blocks (`50k` rows/chunk) across stateless `ProcessPoolExecutor` workers or C++/SIMD kernels.

## 8. AI Assistance Audit Log
- **Tools Used**: Antigravity AI coding assistant, Python 3.12 (`uv`), `pytest` / `hypothesis` / `pytest-benchmark`.
- **Observed AI Flaw & Resolution**: During 10,000-bond parity testing, `dirty_price == clean_price + accrued_interest` failed by 1 ULP at the 28th digit (`84.4371...95` vs `...94`) because `clean = dirty - accrued` rounded at `prec=28` with differing decimal places. Fixed by computing raw PV in a 38-digit `Context`, quantizing `accrued` and `clean` to `1e-16` (`ROUND_HALF_EVEN`), and setting `dirty = clean + accrued`. Additionally, `yield_from_price` initially expanded `y_low` past caller-supplied bounds; fixed by enforcing explicit `y_low`/`y_high` flags.
