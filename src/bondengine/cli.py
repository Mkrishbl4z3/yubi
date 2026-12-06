"""Command-line interface for bondengine."""

from __future__ import annotations

import argparse
import csv
from datetime import date
from decimal import Decimal
from pathlib import Path
import sys
from typing import Sequence

from bondengine.bench import run_benchmark_command
from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.curve import YieldCurve, price_on_curve, solve_spread_to_curve
from bondengine.daycount import DayCountConvention
from bondengine.elasticity import calibrate_elasticity, optimal_issue_price
from bondengine.errors import BondEngineError, ValidationError
from bondengine.models import BondTermSheet, Frequency
from bondengine.pricing import price_from_yield, quantize_decimal, yield_from_price
from bondengine.risk import compute_risk_metrics
from bondengine.schedule import generate_schedule

try:
    from bondengine import __version__
except Exception:  # pragma: no cover
    __version__ = "0.0.0"


def load_bonds_csv(
    csv_path: str | Path,
) -> list[tuple[str, BondTermSheet, date, Decimal | None, Decimal | None]]:
    """Parse bond term sheets and settlement/quote inputs from a CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise ValidationError(f"Bonds CSV file not found: {path}")

    rows: list[tuple[str, BondTermSheet, date, Decimal | None, Decimal | None]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "bond_id",
            "face_value",
            "coupon_rate",
            "frequency",
            "issue_date",
            "maturity_date",
            "day_count",
            "settlement_date",
        }
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValidationError(f"Bonds CSV missing required columns: {sorted(required)}")

        for row in reader:
            holidays_raw = (row.get("holidays") or "").strip()
            holidays = [date.fromisoformat(h.strip()) for h in holidays_raw.split(";") if h.strip()]
            cal = HolidayCalendar.from_dates(holidays)

            first_cpn = (
                date.fromisoformat(row["first_coupon_date"].strip())
                if (row.get("first_coupon_date") or "").strip()
                else None
            )
            penult_cpn = (
                date.fromisoformat(row["penultimate_coupon_date"].strip())
                if (row.get("penultimate_coupon_date") or "").strip()
                else None
            )
            redemption = (
                Decimal(row["redemption_value"].strip())
                if (row.get("redemption_value") or "").strip()
                else None
            )
            eom = (row.get("end_of_month") or "false").strip().lower() in ("1", "true", "yes")
            ex_days = int(row["ex_coupon_days"].strip()) if (row.get("ex_coupon_days") or "").strip() else 0

            bond = BondTermSheet(
                face_value=Decimal(row["face_value"].strip()),
                coupon_rate=Decimal(row["coupon_rate"].strip()),
                frequency=Frequency.parse(row["frequency"].strip()),
                issue_date=date.fromisoformat(row["issue_date"].strip()),
                maturity_date=date.fromisoformat(row["maturity_date"].strip()),
                day_count=DayCountConvention.parse(row["day_count"].strip()),
                business_day_convention=BusinessDayConvention.parse(
                    row.get("business_day_convention") or "MODIFIED_FOLLOWING"
                ),
                calendar=cal,
                first_coupon_date=first_cpn,
                penultimate_coupon_date=penult_cpn,
                end_of_month=eom,
                redemption_value=redemption,
                ex_coupon_days=ex_days,
            )
            settle = date.fromisoformat(row["settlement_date"].strip())
            ytm = Decimal(row["yield"].strip()) if (row.get("yield") or "").strip() else None
            mkt_clean = (
                Decimal(row["market_clean_price"].strip())
                if (row.get("market_clean_price") or "").strip()
                else None
            )
            rows.append((row["bond_id"].strip(), bond, settle, ytm, mkt_clean))
    return rows


def run_price_command(
    bonds_path: str | Path, curve_path: str | Path | None, out_path: str | Path
) -> list[dict[str, str]]:
    """Price all bonds from CSV, compute risk & curve Z-spread, print table, and write CSV."""
    entries = load_bonds_csv(bonds_path)
    curve = YieldCurve.from_yaml(curve_path) if curve_path is not None else None

    results: list[dict[str, str]] = []
    for bond_id, bond, settle, ytm, mkt_clean in entries:
        sched = generate_schedule(bond)
        if ytm is not None:
            used_y = ytm
            res = price_from_yield(bond, used_y, settle, sched)
        elif mkt_clean is not None:
            used_y = yield_from_price(bond, mkt_clean, settle, price_type="clean", schedule=sched)
            res = price_from_yield(bond, used_y, settle, sched)
        elif curve is not None:
            curve_res = price_on_curve(bond, curve, settle)
            used_y = yield_from_price(
                bond, curve_res.clean_price, settle, price_type="clean", schedule=sched
            )
            res = price_from_yield(bond, used_y, settle, sched)
        else:
            raise ValidationError(f"Bond {bond_id} has neither yield, market_clean_price, nor curve.")

        risk = compute_risk_metrics(bond, used_y, settle, sched)
        curve_clean_str = ""
        z_spread_bps_str = ""
        if curve is not None:
            c_res = price_on_curve(bond, curve, settle)
            z_spread = solve_spread_to_curve(bond, curve, res.clean_price, settle, price_type="clean")
            curve_clean_str = f"{quantize_decimal(c_res.clean_price, Decimal('0.0001'))}"
            z_spread_bps_str = f"{quantize_decimal(z_spread * Decimal('10000'), Decimal('0.01'))}"

        results.append(
            {
                "bond_id": bond_id,
                "settlement_date": settle.isoformat(),
                "yield_pct": f"{quantize_decimal(used_y * Decimal('100'), Decimal('0.0001'))}",
                "clean_price": f"{quantize_decimal(res.clean_price, Decimal('0.0001'))}",
                "dirty_price": f"{quantize_decimal(res.dirty_price, Decimal('0.0001'))}",
                "accrued_interest": f"{quantize_decimal(res.accrued_interest, Decimal('0.0001'))}",
                "macaulay_dur": f"{quantize_decimal(risk.macaulay_duration, Decimal('0.0001'))}",
                "modified_dur": f"{quantize_decimal(risk.modified_duration, Decimal('0.0001'))}",
                "convexity": f"{quantize_decimal(risk.convexity, Decimal('0.0001'))}",
                "dv01": f"{quantize_decimal(risk.dv01, Decimal('0.0001'))}",
                "curve_clean_price": curve_clean_str,
                "z_spread_bps": z_spread_bps_str,
            }
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys()) if results else []
    with out_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
        writer.writerows(results)

    _print_table(results)
    print(f"\nWrote {len(results)} priced bonds to {out_file}")
    return results


def _print_table(rows: Sequence[dict[str, str]]) -> None:
    """Print an aligned ASCII table of pricing results to stdout."""
    if not rows:
        print("(no rows)")
        return
    headers = list(rows[0].keys())
    widths = {h: max(len(h), *(len(r[h]) for r in rows)) for h in headers}
    sep = "+-" + "-+-".join("-" * widths[h] for h in headers) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[h]) for h in headers) + " |"
    print(sep)
    print(header_line)
    print(sep)
    for row in rows:
        cells = [
            row[h].ljust(widths[h]) if h in ("bond_id", "settlement_date") else row[h].rjust(widths[h])
            for h in headers
        ]
        print("| " + " | ".join(cells) + " |")
    print(sep)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(prog="bondengine", description="High-Precision Bond Pricing Engine CLI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price bonds from CSV and optionally discount off a yield curve.")
    p_price.add_argument("--bonds", required=True, help="Path to bonds CSV file.")
    p_price.add_argument("--curve", required=False, default=None, help="Optional path to yield curve YAML file.")
    p_price.add_argument("--out", default="results.csv", help="Output CSV path (default: results.csv).")

    p_bench = sub.add_parser("benchmark", help="Run latency/throughput benchmarks and write markdown report.")
    p_bench.add_argument("--out", default="benchmarks/results.md", help="Output markdown path.")
    p_bench.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    p_bench.add_argument("--batch-size", type=int, default=100_000, help="NumPy batch size.")

    p_elast = sub.add_parser("elasticity", help="Calibrate constant-elasticity demand and optimal issue price.")
    p_elast.add_argument("--data", required=True, help="CSV file with price,quantity columns.")
    p_elast.add_argument("--min-price", required=True, type=float, help="Lower price bound.")
    p_elast.add_argument("--max-price", required=True, type=float, help="Upper price bound.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "price":
            run_price_command(args.bonds, args.curve, args.out)
            return 0
        if args.command == "benchmark":
            run_benchmark_command(args.out, seed=args.seed, batch_size=args.batch_size)
            return 0
        if args.command == "elasticity":
            obs: list[tuple[Decimal, Decimal]] = []
            with Path(args.data).open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    obs.append((Decimal(row["price"]), Decimal(row["quantity"])))
            cal = calibrate_elasticity(obs)
            opt_p, opt_rev = optimal_issue_price(cal, args.min_price, args.max_price)
            print(f"Elasticity e = {cal.elasticity:.6f}, A = {cal.scale_a:.4f}, R^2 = {cal.r_squared:.6f}")
            print(f"Optimal Price = {opt_p:.4f}, Max Revenue = {opt_rev:.4f}")
            return 0
    except BondEngineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1
