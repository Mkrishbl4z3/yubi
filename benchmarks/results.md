# Benchmark Results

## Environment & Baseline Assumptions
- **Python**: `3.12.14` (AMD64)
- **OS**: `Windows 11`
- **CPU**: `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` (24 logical cores)
- **Libraries**: `numpy==2.5.5`, `pyyaml==6.0.4`, `pytest==9.2.0`, `hypothesis==6.170.28`, `pytest-benchmark==5.3.1`
- **Random Seed**: `42`
- **Dataset Sizes**: `500` single-bond latency samples; `2000` end-to-end Decimal throughput bonds; `100,000` NumPy vectorized batch bonds (median of 5 runs after warm-up).
- **Baseline Assumptions**: Single-bond latency uses pre-built `BondTermSheet` and `generate_schedule` passed into `price_from_yield`/`yield_from_price`; Decimal throughput includes per-bond schedule generation (`price_from_yield(bond, y, settle)`); NumPy batch throughput measures vectorized `price_regular_batch_numpy` over contiguous `float64` struct-of-arrays.

## Single-Bond Latency (Decimal Reference Path)
| Operation | p50 (us) | p95 (us) | p99 (us) |
|---|---:|---:|---:|
| Price from Yield | 900.10 | 6821.20 | 10841.57 |
| Yield from Price (Newton+Bisection) | 5713.25 | 45900.74 | 72470.45 |

## Batch Throughput: Decimal vs Vectorized NumPy
| Path | Bonds | Elapsed (s) | Throughput (bonds/sec) | Speedup vs Decimal |
|---|---:|---:|---:|---:|
| Decimal Reference Path | 2,000 | 3.0683 | 651.8 | 1.0x |
| NumPy Vectorized (`float64`) | 100,000 | 0.011934 | 8,379,560.6 | 12,855.3x |
