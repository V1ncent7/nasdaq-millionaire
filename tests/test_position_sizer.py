"""Tests for the position sizer module."""
import pytest
from src.risk.position_sizer import kelly_criterion, compute_position_size


class TestKellyCriterion:

    def test_positive_edge(self):
        # win_rate=0.6, avg_win=0.10, avg_loss=0.05 → b=2, f*=(0.6*2-0.4)/2=0.4
        k = kelly_criterion(win_rate=0.60, avg_win=0.10, avg_loss=0.05)
        assert abs(k - 0.40) < 0.001

    def test_zero_edge_returns_zero(self):
        # win_rate=0.33, avg_win=0.05, avg_loss=0.10 → f* ≈ negative → clamped to 0
        k = kelly_criterion(win_rate=0.33, avg_win=0.05, avg_loss=0.10)
        assert k == 0.0

    def test_invalid_inputs_return_zero(self):
        assert kelly_criterion(win_rate=0.0, avg_win=0.05, avg_loss=0.05) == 0.0
        assert kelly_criterion(win_rate=0.6, avg_win=0.05, avg_loss=0.0) == 0.0

    def test_clamped_to_one(self):
        # Pathological inputs shouldn't return > 1
        k = kelly_criterion(win_rate=0.99, avg_win=1.0, avg_loss=0.01)
        assert k <= 1.0


class TestComputePositionSize:

    def test_basic_sizing(self):
        rec = compute_position_size(
            portfolio_nav=100_000,
            current_price=100.0,
            confidence=0.80,
            atr_pct=0.02,
            win_rate=0.55,
            avg_win_pct=0.05,
            avg_loss_pct=0.03,
        )
        assert rec.shares > 0
        assert 0 < rec.adjusted_fraction <= 0.10
        assert rec.dollar_value > 0

    def test_respects_max_position_cap(self):
        rec = compute_position_size(
            portfolio_nav=100_000,
            current_price=10.0,
            confidence=1.0,
            atr_pct=0.001,   # Very low volatility — vol-adj would suggest huge size
            max_position_pct=5.0,
        )
        assert rec.adjusted_fraction <= 0.05

    def test_high_volatility_reduces_size(self):
        small_size = compute_position_size(
            portfolio_nav=100_000, current_price=100.0,
            confidence=0.80, atr_pct=0.08,
        )
        big_vol_size = compute_position_size(
            portfolio_nav=100_000, current_price=100.0,
            confidence=0.80, atr_pct=0.02,
        )
        assert small_size.adjusted_fraction <= big_vol_size.adjusted_fraction

    def test_low_confidence_reduces_size(self):
        high_conf = compute_position_size(
            portfolio_nav=100_000, current_price=100.0,
            confidence=0.90, atr_pct=0.02,
        )
        low_conf = compute_position_size(
            portfolio_nav=100_000, current_price=100.0,
            confidence=0.40, atr_pct=0.02,
        )
        assert low_conf.adjusted_fraction < high_conf.adjusted_fraction

    def test_invalid_inputs_fallback(self):
        rec = compute_position_size(
            portfolio_nav=0, current_price=100.0,
            confidence=0.80, atr_pct=0.02,
        )
        assert rec.method == "fallback"

    def test_result_is_immutable(self):
        rec = compute_position_size(
            portfolio_nav=100_000, current_price=100.0,
            confidence=0.80, atr_pct=0.02,
        )
        with pytest.raises((AttributeError, TypeError)):
            rec.shares = 999  # type: ignore
