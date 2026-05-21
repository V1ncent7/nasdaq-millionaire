"""Integration smoke tests — verify all modules wire together without external APIs.

These tests validate that:
1. All new module imports resolve
2. Data flows correctly between modules
3. The quant scoring → signal dynamics → cross-asset → exit manager chain works end-to-end
4. Stress test consumes model outputs correctly
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.data.models import (
    ExitRecommendation,
    FundamentalData,
    PriceData,
    SignalDynamics,
    StressTestResult,
    TechnicalIndicators,
)


# ── Shared fixtures ──────────────────────────────────────────────────────────

def _price(symbol: str = "AAPL", price: float = 150.0) -> PriceData:
    return PriceData(
        symbol=symbol, current_price=price, previous_close=price * 0.99,
        change_pct=1.01, high_52w=price * 1.3, low_52w=price * 0.6,
        volume=5_000_000, avg_volume=4_000_000, history_csv="",
    )


def _tech(symbol: str = "AAPL", price: float = 150.0) -> TechnicalIndicators:
    return TechnicalIndicators(
        symbol=symbol, current_price=price,
        rsi_14=45.0, macd=0.5, macd_signal=0.3, macd_histogram=0.2,
        bb_upper=price * 1.03, bb_middle=price, bb_lower=price * 0.97,
        sma_20=price * 0.99, sma_50=price * 0.97,
        ema_12=price * 1.0, ema_26=price * 0.99,
        atr_14=3.0, atr_pct=0.02,
    )


def _fund(symbol: str = "AAPL") -> FundamentalData:
    return FundamentalData(
        symbol=symbol, trailing_pe=25.0, forward_pe=22.0,
        revenue_growth=0.12, earnings_growth=0.18,
        profit_margins=0.25, return_on_equity=0.20,
        debt_to_equity=80.0, sector="Technology",
        analyst_target_mean=180.0, analyst_recommendation="buy",
        beta=1.1,
    )


def _history(n: int = 60, base: float = 150.0) -> pd.DataFrame:
    dates = pd.bdate_range(start="2024-01-02", periods=n)
    prices = np.linspace(base * 0.95, base, n)
    return pd.DataFrame({
        "Open": prices * 0.998,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Volume": np.full(n, 4_000_000),
    }, index=dates)


# ── Tests ────────────────────────────────────────────────────────────────────

class TestImportChain:
    """All new modules import without errors."""

    def test_signal_dynamics_import(self):
        from src.data.signal_dynamics import compute_signal_dynamics
        assert callable(compute_signal_dynamics)

    def test_cross_asset_import(self):
        from src.data.cross_asset import CrossAssetFetcher
        assert CrossAssetFetcher is not None

    def test_events_import(self):
        from src.data.events import EventRiskFetcher
        assert EventRiskFetcher is not None

    def test_exit_manager_import(self):
        from src.execution.exit_manager import PositionContext, compute_exit_recommendation
        assert callable(compute_exit_recommendation)

    def test_cost_model_import(self):
        from src.execution.cost_model import estimate_transaction_cost, estimate_backtest_cost
        assert callable(estimate_transaction_cost)

    def test_stress_test_import(self):
        from src.risk.stress_test import compute_stress_test
        assert callable(compute_stress_test)

    def test_drift_monitor_import(self):
        from src.ml.drift_monitor import DriftMonitor
        assert DriftMonitor is not None


class TestEndToEndDataFlow:
    """Verify data flows correctly through the quant → dynamics → stress pipeline."""

    def test_quant_score_to_signal_dynamics(self):
        """Quant scores feed into signal dynamics computation."""
        from src.data.quant_score import compute_quant_scores
        from src.data.signal_dynamics import compute_signal_dynamics

        scores = compute_quant_scores(_price(), _tech(), _fund())
        assert scores.overall_score > 0

        dynamics = compute_signal_dynamics(
            "AAPL", _history(), scores.overall_score, _tech(),
        )
        # May be None if history too short for lookback, but should not raise
        if dynamics is not None:
            assert isinstance(dynamics, SignalDynamics)
            assert 0 <= dynamics.dynamics_score <= 100

    def test_quant_score_with_dynamics_modifier(self):
        """Signal dynamics modifier adjusts overall quant score."""
        from src.data.quant_score import compute_quant_scores

        base = compute_quant_scores(_price(), _tech(), _fund())

        bullish_dyn = SignalDynamics(
            score_delta_5d=15.0, score_acceleration=5.0,
            consensus_count=9, rsi_delta_5d=10.0,
            macd_hist_slope=0.5, momentum_accelerating=True,
            regime_of_signal="breakout",
            threshold_freshness_days=1, dynamics_score=90.0,
        )
        boosted = compute_quant_scores(
            _price(), _tech(), _fund(), signal_dynamics=bullish_dyn,
        )
        assert boosted.overall_score >= base.overall_score

    def test_stress_test_uses_fundamentals(self):
        """Stress test consumes beta and debt_to_equity from fundamentals."""
        from src.risk.stress_test import compute_stress_test

        result = compute_stress_test(
            symbol="AAPL",
            current_price=150.0,
            sector="Technology",
            beta=1.1,
            debt_to_equity=80.0,
        )
        assert isinstance(result, StressTestResult)
        assert len(result.scenarios) >= 5
        assert result.worst_case_impact_pct < 0  # Should be negative (loss)
        assert 0 <= result.stress_score <= 100

    def test_exit_manager_uses_technicals(self):
        """Exit manager integrates ATR from technicals for trailing stop."""
        from src.execution.exit_manager import PositionContext, compute_exit_recommendation

        pos = PositionContext(
            symbol="AAPL",
            entry_price=140.0,
            entry_date=(date.today() - timedelta(days=15)).isoformat(),
            entry_atr_pct=0.025,
        )
        result = compute_exit_recommendation(
            pos, 150.0, _history(), _tech(),
        )
        assert result is not None
        assert isinstance(result, ExitRecommendation)
        assert result.trailing_stop_price > 0
        assert result.recommendation in ("HOLD", "TIGHTEN_STOP", "TAKE_PARTIAL", "EXIT")

    def test_cost_model_realistic_output(self):
        """Cost model produces realistic transaction cost estimates."""
        from src.execution.cost_model import estimate_transaction_cost

        cost = estimate_transaction_cost(
            symbol="AAPL",
            avg_volume=50_000_000,
            position_size_shares=1000,
            current_price=150.0,
            atr_pct=0.02,
        )
        # Round-trip cost for liquid large-cap should be < 20bps
        assert cost.total_round_trip_pct < 0.20
        assert cost.effective_tc_bps < 20
        assert cost.commission_pct >= 0
        assert cost.slippage_pct >= 0

    def test_full_chain_no_crash(self):
        """Run the entire scoring + dynamics + stress + exit chain without crashes."""
        from src.data.quant_score import compute_quant_scores
        from src.data.signal_dynamics import compute_signal_dynamics
        from src.execution.exit_manager import PositionContext, compute_exit_recommendation
        from src.risk.stress_test import compute_stress_test

        price = _price()
        tech = _tech()
        fund = _fund()
        history = _history()

        # Step 1: Quant scoring
        scores = compute_quant_scores(price, tech, fund)
        assert scores is not None

        # Step 2: Signal dynamics
        dynamics = compute_signal_dynamics("AAPL", history, scores.overall_score, tech)

        # Step 3: Re-score with dynamics
        if dynamics:
            scores = compute_quant_scores(price, tech, fund, signal_dynamics=dynamics)

        # Step 4: Stress test
        stress = compute_stress_test(
            symbol="AAPL", current_price=price.current_price,
            sector=fund.sector or "Technology",
            beta=fund.beta or 1.0, debt_to_equity=fund.debt_to_equity,
        )
        assert stress is not None

        # Step 5: Exit guidance
        pos = PositionContext(
            symbol="AAPL", entry_price=price.current_price,
            entry_date=date.today().isoformat(),
        )
        exit_rec = compute_exit_recommendation(pos, price.current_price, history, tech)
        assert exit_rec is not None
        assert exit_rec.recommendation == "HOLD"  # Just entered → HOLD
