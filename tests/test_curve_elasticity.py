"""Tests for yield curve interpolation, Z-spread solving, and demand elasticity."""

from datetime import date
from decimal import Decimal
from pathlib import Path
import pytest

from bondengine.curve import YieldCurve, price_on_curve, solve_spread_to_curve
from bondengine.daycount import DayCountConvention
from bondengine.elasticity import calibrate_elasticity, optimal_issue_price, predict_demand
from bondengine.errors import CurveError, ElasticityError
from bondengine.models import BondTermSheet, Frequency


class TestYieldCurve:
    def test_yaml_load_interpolation_and_z_spread_round_trip(self) -> None:
        curve_path = Path(__file__).resolve().parents[1] / "data" / "curve.yaml"
        curve = YieldCurve.from_yaml(curve_path)

        # Exact knot and linear midpoint interpolation
        assert curve.rate(1.0) == Decimal("0.0440")
        assert abs(curve.rate(1.5) - Decimal("0.04425")) < Decimal("1e-12")
        # Flat extrapolation outside range
        assert curve.rate(0.1) == Decimal("0.0420")
        assert curve.rate(20.0) == Decimal("0.0490")

        bond = BondTermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2024, 6, 15),
            maturity_date=date(2029, 6, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        settle = date(2025, 6, 15)
        target_spread = Decimal("0.0075")
        priced = price_on_curve(bond, curve, settle, spread=target_spread)
        solved_spread = solve_spread_to_curve(bond, curve, priced.clean_price, settle)
        assert abs(solved_spread - target_spread) < Decimal("1e-10")

    def test_invalid_curve_raises(self) -> None:
        with pytest.raises(CurveError):
            YieldCurve.from_pairs([])
        with pytest.raises(CurveError):
            YieldCurve.from_pairs([(1.0, 0.04), (1.0, 0.05)])
        with pytest.raises(CurveError):
            YieldCurve.from_pairs([(-0.5, 0.04)])


class TestPriceElasticity:
    def test_exact_log_log_calibration_and_regimes(self) -> None:
        # Synthetic exact Q = 1_000_000 * P^(-1.5) (elastic: e > 1)
        a_true = Decimal("1000000")
        e_true = Decimal("1.5")
        prices = [Decimal("95"), Decimal("98"), Decimal("100"), Decimal("102"), Decimal("105")]
        obs = [(p, a_true * (p ** (-e_true))) for p in prices]

        cal = calibrate_elasticity(obs)
        assert abs(cal.elasticity - e_true) < Decimal("1e-12")
        assert abs(cal.scale_a - a_true) < Decimal("1e-6")
        assert abs(cal.r_squared - Decimal("1")) < Decimal("1e-12")

        # Elastic demand (e > 1): revenue R(P) = A*P^(1-e) decreases in P -> optimum at min_price
        opt_p, opt_rev = optimal_issue_price(cal, Decimal("96"), Decimal("104"))
        assert opt_p == Decimal("96")
        assert abs(opt_rev - Decimal("96") * predict_demand(cal, Decimal("96"))) < Decimal("1e-8")

        # Inelastic demand (e = 0.6 < 1): revenue increases in P -> optimum at max_price
        obs_inel = [(p, a_true * (p ** Decimal("-0.6"))) for p in prices]
        cal_inel = calibrate_elasticity(obs_inel)
        assert abs(cal_inel.elasticity - Decimal("0.6")) < Decimal("1e-12")
        opt_p_inel, _ = optimal_issue_price(cal_inel, Decimal("96"), Decimal("104"))
        assert opt_p_inel == Decimal("104")

    def test_invalid_elasticity_inputs(self) -> None:
        with pytest.raises(ElasticityError):
            calibrate_elasticity([(100, 1000)])
        with pytest.raises(ElasticityError):
            calibrate_elasticity([(100, 1000), (100, 900)])
        with pytest.raises(ElasticityError):
            calibrate_elasticity([(100, -10), (101, 500)])

        cal = calibrate_elasticity([(98, 1200), (102, 1000)])
        with pytest.raises(ElasticityError):
            optimal_issue_price(cal, 105, 95)
