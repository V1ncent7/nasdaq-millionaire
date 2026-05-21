"""Tests for src/execution/cost_model.py — Kyle's Lambda transaction cost estimation."""
from __future__ import annotations

import pytest

from src.execution.cost_model import CostEstimate, estimate_backtest_cost, estimate_transaction_cost


class TestEstimateTransactionCost:
    """Test the core Kyle's Lambda cost estimator."""

    def test_liquid_large_cap(self):
        """AAPL-like: 50M ADV, $180 price, 1000 shares → low cost."""
        result = estimate_transaction_cost(
            symbol="AAPL",
            avg_volume=50_000_000,
            position_size_shares=1_000,
            current_price=180.0,
            atr_pct=0.015,
        )
        assert isinstance(result, CostEstimate)
        # Large-cap with tiny participation → should be close to floor (1 bps slippage)
        assert result.effective_tc_bps < 10.0
        assert result.slippage_pct > 0
        assert result.commission_pct > 0
        assert result.total_round_trip_pct == pytest.approx(
            2 * (result.commission_pct + result.slippage_pct), abs=1e-6
        )

    def test_illiquid_small_cap(self):
        """Small-cap: 200K ADV, $15 price, 5000 shares → high cost."""
        result = estimate_transaction_cost(
            symbol="SMCP",
            avg_volume=200_000,
            position_size_shares=5_000,
            current_price=15.0,
            atr_pct=0.04,
        )
        # High participation rate → much higher slippage
        assert result.effective_tc_bps > 10.0
        assert result.slippage_pct > 0.001  # More than 10 bps

    def test_zero_volume_fallback(self):
        """Zero ADV should produce conservative fallback."""
        result = estimate_transaction_cost(
            symbol="DEAD",
            avg_volume=0,
            position_size_shares=100,
            current_price=50.0,
        )
        assert result.effective_tc_bps >= 20.0  # Conservative default

    def test_zero_price_fallback(self):
        """Zero price should produce conservative fallback."""
        result = estimate_transaction_cost(
            symbol="ZERO",
            avg_volume=1_000_000,
            position_size_shares=100,
            current_price=0,
        )
        assert result.effective_tc_bps >= 20.0

    def test_no_atr_uses_default(self):
        """Missing ATR should use 2% default."""
        result = estimate_transaction_cost(
            symbol="TEST",
            avg_volume=10_000_000,
            position_size_shares=500,
            current_price=100.0,
            atr_pct=None,
        )
        assert result.effective_tc_bps > 0

    def test_slippage_floors_and_caps(self):
        """Slippage should be floored at 1 bps and capped at 100 bps."""
        # Very liquid → floor
        liquid = estimate_transaction_cost(
            symbol="LIQ", avg_volume=100_000_000,
            position_size_shares=10, current_price=200.0, atr_pct=0.005,
        )
        assert liquid.slippage_pct >= 0.0001  # 1 bps floor

        # Very illiquid → cap
        illiquid = estimate_transaction_cost(
            symbol="ILLIQ", avg_volume=1_000,
            position_size_shares=500, current_price=5.0, atr_pct=0.10,
        )
        assert illiquid.slippage_pct <= 0.01  # 100 bps cap

    def test_result_is_frozen(self):
        """CostEstimate should be immutable."""
        result = estimate_transaction_cost(
            symbol="TEST", avg_volume=1_000_000,
            position_size_shares=100, current_price=50.0,
        )
        with pytest.raises(AttributeError):
            result.slippage_pct = 999.0  # type: ignore


class TestEstimateBacktestCost:
    """Test the convenience backtest wrapper."""

    def test_returns_bps(self):
        """Should return a float in basis points."""
        bps = estimate_backtest_cost(
            avg_volume=10_000_000,
            current_price=150.0,
            atr_pct=0.02,
        )
        assert isinstance(bps, float)
        assert bps > 0

    def test_respects_allocation_size(self):
        """Larger allocation → more shares → higher cost."""
        small = estimate_backtest_cost(
            avg_volume=1_000_000, current_price=100.0,
            portfolio_allocation_pct=1.0,
        )
        large = estimate_backtest_cost(
            avg_volume=1_000_000, current_price=100.0,
            portfolio_allocation_pct=10.0,
        )
        assert large >= small
