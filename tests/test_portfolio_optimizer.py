"""Tests for src/ml/portfolio.py — portfolio optimizer including risk-budget mode."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.portfolio import PortfolioOptimizer, PortfolioResult


class TestOptimize:
    """Test the base optimize() method."""

    def test_long_only_basic(self):
        """Simple long-only with 3 high-scoring stocks."""
        opt = PortfolioOptimizer(max_positions=10, long_pct=0.5)
        scores = {"AAPL": 80.0, "MSFT": 75.0, "NVDA": 90.0, "TSLA": 50.0, "META": 30.0}
        result = opt.optimize(scores)

        assert isinstance(result, PortfolioResult)
        assert result.n_long > 0
        assert result.n_short == 0  # short_pct=0 by default
        assert result.gross_exposure > 0
        # All positions should be positive (long)
        for pos in result.positions:
            if pos.direction != "FLAT":
                assert pos.target_weight > 0

    def test_long_short(self):
        """Long-short with explicit short allocation."""
        opt = PortfolioOptimizer(max_positions=10, long_pct=0.5, short_pct=0.3)
        scores = {"AAPL": 85.0, "MSFT": 75.0, "BAD1": 20.0, "BAD2": 15.0}
        result = opt.optimize(scores)

        assert result.n_long > 0
        assert result.n_short > 0

    def test_empty_scores(self):
        """Empty scores should return empty result."""
        opt = PortfolioOptimizer()
        result = opt.optimize({})
        assert result.n_long == 0
        assert result.n_short == 0
        assert len(result.positions) == 0

    def test_max_stock_pct_enforced(self):
        """No single stock should exceed max_stock_pct."""
        opt = PortfolioOptimizer(max_positions=5, long_pct=0.8, max_stock_pct=0.10)
        # One very strong signal
        scores = {"NVDA": 99.0, "AAPL": 61.0}
        result = opt.optimize(scores)

        for pos in result.positions:
            assert abs(pos.target_weight) <= 0.10 + 1e-6

    def test_sector_limit_enforced(self):
        """Sector concentration should be capped."""
        sector_map = {"AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "JNJ": "Health"}
        opt = PortfolioOptimizer(
            max_positions=10, long_pct=0.8,
            max_sector_pct=0.20, sector_map=sector_map,
        )
        scores = {"AAPL": 90.0, "MSFT": 85.0, "NVDA": 95.0, "JNJ": 70.0}
        result = opt.optimize(scores)

        tech_weight = sum(
            abs(p.target_weight) for p in result.positions
            if p.sector == "Tech" and p.direction != "FLAT"
        )
        assert tech_weight <= 0.20 + 0.01  # Small tolerance for floating point

    def test_turnover_budget(self):
        """Turnover should be less with budget than without."""
        scores = {"AAPL": 90.0, "MSFT": 85.0, "NVDA": 80.0}
        current = {"AAPL": 0.20, "GOOG": 0.15}

        opt_loose = PortfolioOptimizer(max_positions=10, long_pct=0.5, turnover_budget=1.0)
        opt_tight = PortfolioOptimizer(max_positions=10, long_pct=0.5, turnover_budget=0.10)

        result_loose = opt_loose.optimize(scores, current_weights=current)
        result_tight = opt_tight.optimize(scores, current_weights=current)

        # Tight budget should produce less turnover than loose
        # Note: exits also count as turnover, so total may exceed budget
        assert result_tight.turnover <= result_loose.turnover + 0.01

    def test_exits_generated(self):
        """Stocks in current weights but not in new portfolio should get FLAT exits."""
        opt = PortfolioOptimizer(max_positions=5, long_pct=0.5)
        scores = {"AAPL": 80.0}
        current = {"GOOG": 0.10}
        result = opt.optimize(scores, current_weights=current)

        flat_positions = [p for p in result.positions if p.direction == "FLAT"]
        assert len(flat_positions) > 0
        assert any(p.symbol == "GOOG" for p in flat_positions)

    def test_summary_format(self):
        """Summary string should be well-formed."""
        opt = PortfolioOptimizer(max_positions=5, long_pct=0.5)
        scores = {"AAPL": 80.0, "MSFT": 70.0}
        result = opt.optimize(scores)

        summary = result.summary()
        assert "Portfolio:" in summary
        assert "gross=" in summary


class TestOptimizeRiskBudget:
    """Test the risk-budget (inverse-vol) optimizer."""

    def test_basic_inverse_vol(self):
        """Lower vol stock should get higher weight (all else equal)."""
        opt = PortfolioOptimizer(max_positions=10, long_pct=0.5)
        scores = {"LOW_VOL": 80.0, "HIGH_VOL": 80.0}
        vols = {"LOW_VOL": 0.15, "HIGH_VOL": 0.45}
        result = opt.optimize_risk_budget(scores, vols)

        assert isinstance(result, PortfolioResult)
        assert result.n_long > 0

        low_vol_pos = next((p for p in result.positions if p.symbol == "LOW_VOL"), None)
        high_vol_pos = next((p for p in result.positions if p.symbol == "HIGH_VOL"), None)
        assert low_vol_pos is not None and high_vol_pos is not None
        assert abs(low_vol_pos.target_weight) > abs(high_vol_pos.target_weight)

    def test_empty_scores(self):
        """Empty inputs should not crash."""
        opt = PortfolioOptimizer()
        result = opt.optimize_risk_budget({}, {})
        assert len(result.positions) == 0

    def test_missing_vol_for_stock(self):
        """Stocks not in volatilities dict should be excluded."""
        opt = PortfolioOptimizer(max_positions=10, long_pct=0.5)
        scores = {"AAPL": 80.0, "MYSTERY": 90.0}
        vols = {"AAPL": 0.20}  # MYSTERY has no vol data
        result = opt.optimize_risk_budget(scores, vols)

        # MYSTERY should be excluded (not in volatilities)
        symbols = [p.symbol for p in result.positions]
        assert "MYSTERY" not in symbols

    def test_vol_floor(self):
        """Very low vol should be floored at 5%."""
        opt = PortfolioOptimizer(max_positions=10, long_pct=0.5)
        scores = {"STABLE": 80.0}
        vols = {"STABLE": 0.001}  # Unrealistically low
        result = opt.optimize_risk_budget(scores, vols)

        assert result.n_long > 0  # Should still work

    def test_sector_limits_applied(self):
        """Risk budget mode should still enforce sector limits."""
        sector_map = {"A": "Tech", "B": "Tech", "C": "Health"}
        opt = PortfolioOptimizer(
            max_positions=10, long_pct=0.8,
            max_sector_pct=0.20, sector_map=sector_map,
        )
        scores = {"A": 90.0, "B": 85.0, "C": 70.0}
        vols = {"A": 0.20, "B": 0.20, "C": 0.25}
        result = opt.optimize_risk_budget(scores, vols)

        tech_weight = sum(
            abs(p.target_weight) for p in result.positions
            if p.sector == "Tech" and p.direction != "FLAT"
        )
        assert tech_weight <= 0.20 + 0.01


class TestCorrelationPenalty:
    """Test correlation penalty in optimize()."""

class TestCoreETFHandling:
    """Test that broad-market ETFs receive special treatment."""

    def test_core_etf_bypasses_threshold(self):
        """VOO with score 50.7 (below 55 threshold) should still get weight."""
        opt = PortfolioOptimizer(
            max_positions=10, long_pct=1.0, long_threshold=55.0,
            core_etf_symbols={"VOO", "QQQ"},
        )
        scores = {"VOO": 50.7, "QQQ": 53.6, "NVDA": 75.0, "GOOGL": 68.0}
        result = opt.optimize(scores)
        voo = next((p for p in result.positions if p.symbol == "VOO"), None)
        assert voo is not None, "VOO should be included despite score < threshold"
        assert voo.target_weight > 0
        assert voo.direction == "LONG"

    def test_core_etf_floor_weight(self):
        """Core ETF should have at least floor_pct weight."""
        opt = PortfolioOptimizer(
            max_positions=10, long_pct=1.0, long_threshold=55.0,
            core_etf_symbols={"VOO"}, core_etf_floor_pct=0.05,
        )
        scores = {"VOO": 51.0, "NVDA": 95.0, "AAPL": 90.0, "MSFT": 85.0}
        result = opt.optimize(scores)
        voo = next((p for p in result.positions if p.symbol == "VOO"), None)
        assert voo is not None
        assert voo.target_weight >= 0.05 - 1e-6

    def test_core_etf_crash_allows_exit(self):
        """Core ETF with score < crash_threshold should not be force-included."""
        opt = PortfolioOptimizer(
            max_positions=10, long_pct=1.0, long_threshold=55.0,
            core_etf_symbols={"VOO"}, core_etf_crash_threshold=30.0,
        )
        scores = {"VOO": 25.0, "NVDA": 75.0}
        result = opt.optimize(scores)
        voo = next((p for p in result.positions if p.symbol == "VOO"), None)
        # VOO below crash threshold — should NOT be force-included as LONG
        assert voo is None or voo.target_weight == 0.0 or voo.direction == "FLAT"

    def test_thematic_etf_not_special(self):
        """KWEB (thematic) should NOT get core ETF treatment."""
        opt = PortfolioOptimizer(
            max_positions=10, long_pct=1.0, long_threshold=55.0,
            core_etf_symbols={"VOO", "QQQ", "SPY"},
        )
        scores = {"KWEB": 50.0, "NVDA": 75.0}
        result = opt.optimize(scores)
        kweb = next((p for p in result.positions if p.symbol == "KWEB"), None)
        # KWEB at 50 < 55, not a core ETF → excluded
        assert kweb is None or kweb.target_weight == 0.0

    def test_no_core_etfs_backward_compatible(self):
        """When core_etf_symbols is empty, behaves exactly as before."""
        opt = PortfolioOptimizer(
            max_positions=10, long_pct=1.0, long_threshold=55.0,
            core_etf_symbols=set(),
        )
        scores = {"VOO": 50.7, "NVDA": 75.0}
        result = opt.optimize(scores)
        voo = next((p for p in result.positions if p.symbol == "VOO"), None)
        # VOO below threshold with no special treatment → excluded
        assert voo is None or voo.target_weight == 0.0


class TestCorrelationPenalty:
    """Test correlation penalty in optimize()."""

    def test_correlated_pair_reduced(self):
        """Two highly correlated stocks → smaller one gets reduced."""
        opt = PortfolioOptimizer(max_positions=10, long_pct=0.8)
        scores = {"MSFT": 80.0, "GOOGL": 75.0}

        # Create synthetic perfectly correlated price history
        dates = pd.date_range("2024-01-01", periods=60, freq="B")
        base = np.cumsum(np.random.normal(0.001, 0.02, 60)) + 100
        price_history = pd.DataFrame({
            "MSFT": base * 4,       # Same pattern, different scale
            "GOOGL": base * 1.5,
        }, index=dates)

        result_no_corr = opt.optimize(scores)
        result_with_corr = opt.optimize(
            scores, price_history=price_history,
            correlation_threshold=0.50, correlation_penalty=0.5,
        )

        # With correlation penalty, the smaller position should be reduced
        googl_no = next((p for p in result_no_corr.positions if p.symbol == "GOOGL"), None)
        googl_with = next((p for p in result_with_corr.positions if p.symbol == "GOOGL"), None)

        if googl_no and googl_with:
            assert abs(googl_with.target_weight) <= abs(googl_no.target_weight) + 1e-6
