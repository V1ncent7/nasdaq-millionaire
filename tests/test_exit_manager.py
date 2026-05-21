"""Tests for src/execution/exit_manager.py — ATR trailing stop, time stop, profit ladder."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.data.models import TechnicalIndicators
from src.execution.exit_manager import PositionContext, compute_exit_recommendation


def _make_history(n_bars: int = 30, base_price: float = 100.0, trend: float = 0.0) -> pd.DataFrame:
    """Create synthetic OHLCV history for testing."""
    start = pd.Timestamp("2024-01-02")  # Fixed start avoids weekend/holiday edge cases
    dates = pd.bdate_range(start=start, periods=n_bars)
    prices = base_price + np.cumsum(np.random.normal(trend, 1.0, n_bars))
    prices = np.maximum(prices, 1.0)  # Keep positive
    return pd.DataFrame({
        "Open": prices * 0.998,
        "High": prices * 1.01,
        "Low": prices * 0.99,
        "Close": prices,
        "Volume": np.random.randint(100_000, 5_000_000, n_bars),
    }, index=dates)


def _make_technicals(atr_14: float = 2.0, atr_pct: float = 0.02) -> TechnicalIndicators:
    """Minimal TechnicalIndicators for exit manager tests."""
    return TechnicalIndicators(
        symbol="TEST", current_price=100.0,
        rsi_14=50.0,
        macd_line=0.0, macd_signal=0.0, macd_histogram=0.0,
        bb_upper=105.0, bb_middle=100.0, bb_lower=95.0, bb_width=10.0,
        sma_20=100.0, sma_50=98.0, ema_12=100.0, ema_26=99.0,
        atr_14=atr_14, atr_pct=atr_pct,
        stoch_k=50.0, stoch_d=50.0, adx=25.0,
        obv=1_000_000.0, volume_sma_20=500_000.0,
    )


class TestPositionContext:
    def test_frozen(self):
        pos = PositionContext(symbol="AAPL", entry_price=150.0, entry_date="2025-01-01")
        with pytest.raises(AttributeError):
            pos.entry_price = 200.0  # type: ignore


class TestComputeExitRecommendation:
    def test_hold_at_entry(self):
        """Just entered → should HOLD."""
        pos = PositionContext(
            symbol="AAPL",
            entry_price=100.0,
            entry_date=date.today().isoformat(),
        )
        # Deterministic stable history: price stays near 100, high near 102
        dates = pd.bdate_range(start="2024-01-02", periods=30)
        prices = np.full(30, 100.0)
        history = pd.DataFrame({
            "Open": prices * 0.999,
            "High": prices * 1.02,  # Recent high ~102
            "Low": prices * 0.98,
            "Close": prices,
            "Volume": np.full(30, 1_000_000),
        }, index=dates)
        tech = _make_technicals(atr_14=0.5, atr_pct=0.005)  # Tiny ATR: stop at 102 - 1.0 = 101

        result = compute_exit_recommendation(pos, 101.5, history, tech)
        assert result is not None
        assert result.recommendation == "HOLD"
        assert result.hold_days == 0
        assert abs(result.unrealized_pnl_pct) < 0.05

    def test_trailing_stop_triggered(self):
        """Price drops below trailing stop → EXIT."""
        pos = PositionContext(
            symbol="AAPL",
            entry_price=100.0,
            entry_date=(date.today() - timedelta(days=10)).isoformat(),
        )
        # Deterministic history: recent high = 110, ATR 5 → stop = 110 - 10 = 100
        dates = pd.bdate_range(start="2024-01-02", periods=30)
        history = pd.DataFrame({
            "Open": np.full(30, 108.0),
            "High": np.full(30, 110.0),   # Recent high locked at 110
            "Low": np.full(30, 106.0),
            "Close": np.full(30, 108.0),
            "Volume": np.full(30, 1_000_000),
        }, index=dates)
        tech = _make_technicals(atr_14=5.0, atr_pct=0.05)

        # 2× ATR = 10 points below recent high of 110 → stop = 100
        # Price at 90 should clearly trigger
        result = compute_exit_recommendation(pos, 90.0, history, tech)
        assert result is not None
        assert result.recommendation == "EXIT"
        assert "trailing stop" in result.reasoning.lower() or "breached" in result.reasoning.lower()

    def test_time_stop_triggered(self):
        """Held too long with insufficient return → EXIT."""
        pos = PositionContext(
            symbol="MSFT",
            entry_price=100.0,
            entry_date=(date.today() - timedelta(days=70)).isoformat(),
            max_hold_days=60,
            min_return_for_hold=0.05,
        )
        # Deterministic history: price stable at 101, high 103, ATR=2 → stop=99
        # Current 101 > stop 99, no trailing stop trigger
        # 1% gain after 70 days < 5% threshold → time stop
        dates = pd.bdate_range(start="2024-01-02", periods=30)
        history = pd.DataFrame({
            "Open": np.full(30, 100.5),
            "High": np.full(30, 103.0),
            "Low": np.full(30, 99.0),
            "Close": np.full(30, 101.0),
            "Volume": np.full(30, 1_000_000),
        }, index=dates)
        tech = _make_technicals()

        result = compute_exit_recommendation(pos, 101.0, history, tech)
        assert result is not None
        assert result.recommendation == "EXIT"
        assert result.time_stop_triggered is True

    def test_profit_take_partial(self):
        """+12% gain → TIGHTEN_STOP (partial third level)."""
        pos = PositionContext(
            symbol="NVDA",
            entry_price=100.0,
            entry_date=(date.today() - timedelta(days=20)).isoformat(),
        )
        # Deterministic: price at 112, high at 113, ATR=1 → stop at 111
        dates = pd.bdate_range(start="2024-01-02", periods=30)
        history = pd.DataFrame({
            "Open": np.full(30, 111.5),
            "High": np.full(30, 113.0),
            "Low": np.full(30, 110.0),
            "Close": np.full(30, 112.0),
            "Volume": np.full(30, 1_000_000),
        }, index=dates)
        tech = _make_technicals(atr_14=1.0, atr_pct=0.009)

        result = compute_exit_recommendation(pos, 112.0, history, tech)
        assert result is not None
        assert result.profit_take_level == "PARTIAL_THIRD"
        assert result.recommendation in ("TIGHTEN_STOP", "TAKE_PARTIAL")

    def test_profit_take_full(self):
        """+25% gain → TAKE_PARTIAL (full profit level)."""
        pos = PositionContext(
            symbol="TSLA",
            entry_price=100.0,
            entry_date=(date.today() - timedelta(days=30)).isoformat(),
        )
        # Deterministic history: price stable at 125, high at 127, ATR=4 → stop=119
        # Current price 125 > stop 119, so trailing stop NOT triggered
        # Unrealized PnL = +25% >= 20% → FULL → TAKE_PARTIAL
        dates = pd.bdate_range(start="2024-01-02", periods=30)
        history = pd.DataFrame({
            "Open": np.full(30, 124.0),
            "High": np.full(30, 127.0),
            "Low": np.full(30, 123.0),
            "Close": np.full(30, 125.0),
            "Volume": np.full(30, 1_000_000),
        }, index=dates)
        tech = _make_technicals(atr_14=4.0)

        result = compute_exit_recommendation(pos, 125.0, history, tech)
        assert result is not None
        assert result.profit_take_level == "FULL"
        assert result.recommendation == "TAKE_PARTIAL"

    def test_iv_crush_exit(self):
        """Volatility collapsed to <60% of entry → TAKE_PARTIAL."""
        pos = PositionContext(
            symbol="AAPL",
            entry_price=100.0,
            entry_date=(date.today() - timedelta(days=15)).isoformat(),
            entry_atr_pct=0.05,  # 5% ATR at entry
        )
        # Deterministic history: price stable at 103, high 105, ATR=1.5 → stop=102
        # Current 103 > stop 102, no trailing stop trigger
        # PnL +3% < 10% profit threshold, so profit ladder = NONE
        # IV crush: 1.5% < 60% × 5% = 3% → triggered
        dates = pd.bdate_range(start="2024-01-02", periods=30)
        history = pd.DataFrame({
            "Open": np.full(30, 102.5),
            "High": np.full(30, 105.0),
            "Low": np.full(30, 101.0),
            "Close": np.full(30, 103.0),
            "Volume": np.full(30, 1_000_000),
        }, index=dates)
        tech = _make_technicals(atr_14=1.5, atr_pct=0.015)  # ATR% dropped to 1.5% (30% of entry)

        result = compute_exit_recommendation(pos, 103.0, history, tech)
        assert result is not None
        assert result.iv_crush_exit is True

    def test_none_on_insufficient_history(self):
        """Should return None when history is too short."""
        pos = PositionContext(symbol="X", entry_price=50.0, entry_date="2025-01-01")
        short_history = _make_history(3, base_price=50.0)
        tech = _make_technicals()

        result = compute_exit_recommendation(pos, 50.0, short_history, tech)
        assert result is None

    def test_none_on_zero_entry_price(self):
        """Should return None on invalid entry price."""
        pos = PositionContext(symbol="X", entry_price=0.0, entry_date="2025-01-01")
        history = _make_history(30)
        tech = _make_technicals()

        result = compute_exit_recommendation(pos, 50.0, history, tech)
        assert result is None

    def test_trailing_stop_always_positive(self):
        """Trailing stop price should never go below 0."""
        pos = PositionContext(symbol="PENNY", entry_price=2.0, entry_date="2025-01-01")
        # Deterministic: penny stock at $2, ATR=5 → stop = 3 - 10 = -7 → floored to 0
        dates = pd.bdate_range(start="2024-01-02", periods=30)
        history = pd.DataFrame({
            "Open": np.full(30, 1.9),
            "High": np.full(30, 3.0),
            "Low": np.full(30, 1.5),
            "Close": np.full(30, 2.0),
            "Volume": np.full(30, 500_000),
        }, index=dates)
        tech = _make_technicals(atr_14=5.0)  # ATR larger than price

        result = compute_exit_recommendation(pos, 2.0, history, tech)
        assert result is not None
        assert result.trailing_stop_price >= 0
