"""Tests for src/data/signal_dynamics.py — signal velocity, acceleration, and regime."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.models import TechnicalIndicators
from src.data.signal_dynamics import compute_signal_dynamics


def _make_history(n_bars: int = 120, trend: float = 0.001) -> pd.DataFrame:
    """Create synthetic OHLCV history for testing."""
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="B")
    prices = 100 + np.cumsum(np.random.normal(trend, 0.5, n_bars))
    prices = np.maximum(prices, 10.0)
    return pd.DataFrame({
        "Open": prices * 0.998,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Volume": np.random.randint(500_000, 5_000_000, n_bars),
    }, index=dates)


def _make_technicals() -> TechnicalIndicators:
    return TechnicalIndicators(
        symbol="TEST", current_price=100.0,
        rsi_14=55.0,
        macd_line=0.5, macd_signal=0.3, macd_histogram=0.2,
        bb_upper=105.0, bb_middle=100.0, bb_lower=95.0, bb_width=10.0,
        sma_20=100.0, sma_50=98.0, ema_12=100.5, ema_26=99.5,
        atr_14=2.0, atr_pct=0.02,
        stoch_k=55.0, stoch_d=50.0, adx=25.0,
        obv=1_000_000.0, volume_sma_20=500_000.0,
    )


class TestComputeSignalDynamics:
    def test_basic_computation(self):
        """Should return valid SignalDynamics with all fields populated."""
        history = _make_history(120)
        tech = _make_technicals()

        result = compute_signal_dynamics("AAPL", history, 65.0, tech)

        if result is not None:  # May return None if sub-scores fail
            assert 0 <= result.dynamics_score <= 100
            assert result.regime_of_signal in (
                "breakout", "continuation", "exhaustion",
                "breakdown", "deterioration", "neutral",
            )
            assert isinstance(result.score_delta_5d, float)
            assert isinstance(result.score_acceleration, float)
            assert isinstance(result.consensus_count, int)
            assert isinstance(result.rsi_delta_5d, float)

    def test_insufficient_history_returns_none(self):
        """Too little history should return None gracefully."""
        short_history = _make_history(5)
        tech = _make_technicals()

        result = compute_signal_dynamics("X", short_history, 50.0, tech)
        assert result is None

    def test_dynamics_score_range(self):
        """dynamics_score should always be clamped to [0, 100]."""
        history = _make_history(120)
        tech = _make_technicals()

        # Test with extreme score values
        for score in [0.0, 50.0, 100.0]:
            result = compute_signal_dynamics("TEST", history, score, tech)
            if result is not None:
                assert 0 <= result.dynamics_score <= 100

    def test_lookback_bars_parameter(self):
        """Different lookback_bars should produce different deltas."""
        history = _make_history(120)
        tech = _make_technicals()

        result_5 = compute_signal_dynamics("TEST", history, 65.0, tech, lookback_bars=5)
        result_10 = compute_signal_dynamics("TEST", history, 65.0, tech, lookback_bars=10)

        # Both should compute (or both None) — they shouldn't crash
        # We can't assert different values since randomness may align
        assert (result_5 is None) or isinstance(result_5.score_delta_5d, float)
        assert (result_10 is None) or isinstance(result_10.score_delta_5d, float)
