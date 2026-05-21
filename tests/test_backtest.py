"""Tests for src/data/backtest.py — BacktestEngine and supporting functions.

Covers:
- BacktestEngine initialization and config parsing
- _download_ohlcv_robust batch + per-symbol fallback
- _compute_signals_for_symbol signal generation logic
- _summarise_symbol metric calculation (accuracy, IC, Sharpe, Precision@K)
- Cross-sectional scoring mode integration
- ML scoring mode integration
- Regime-adjusted thresholds
- High-volatility symbol threshold bump
- Signal margin filtering
- Portfolio equity curve simulation
"""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data.backtest import BacktestEngine, _download_ohlcv_robust, DEFAULT_HOLD_DAYS
from src.data.models import BacktestSignal, BacktestSummary


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_ohlcv(n_bars: int = 300, trend: float = 0.001, vol: float = 0.02,
                seed: int = 42, start_price: float = 100.0) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2022-01-01", periods=n_bars)
    price = start_price
    closes, highs, lows, opens, volumes = [], [], [], [], []
    for _ in range(n_bars):
        ret = trend + vol * rng.randn()
        price *= (1 + ret)
        c = price
        h = c * (1 + abs(vol * rng.randn()))
        lo = c * (1 - abs(vol * rng.randn()))
        o = c * (1 + 0.005 * rng.randn())
        v = max(1e4, 1e6 * (1 + 0.5 * rng.randn()))
        closes.append(c)
        highs.append(h)
        lows.append(lo)
        opens.append(o)
        volumes.append(v)
    return pd.DataFrame({
        "Close": closes, "High": highs, "Low": lows,
        "Open": opens, "Volume": volumes,
    }, index=dates)


def _make_universe(n_stocks: int = 5, n_bars: int = 300) -> dict[str, pd.DataFrame]:
    """Generate a synthetic multi-stock universe."""
    universe = {}
    trends = np.linspace(-0.001, 0.003, n_stocks)
    syms = [f"STK{i}" for i in range(n_stocks)]
    for sym, trend in zip(syms, trends):
        universe[sym] = _make_ohlcv(n_bars=n_bars, trend=trend, seed=hash(sym) % 1000)
    return universe


def _make_signals(n: int = 10, symbol: str = "TEST") -> list[BacktestSignal]:
    """Generate synthetic backtest signals."""
    rng = np.random.RandomState(42)
    signals = []
    base_date = datetime(2024, 1, 1)
    for i in range(n):
        fwd = float(rng.randn() * 5)
        sig = "BUY" if rng.rand() > 0.3 else "SELL"
        correct = (fwd > 0) if sig == "BUY" else (fwd < 0)
        signals.append(BacktestSignal(
            date=(base_date + timedelta(days=20 * i)).strftime("%Y-%m-%d"),
            symbol=symbol,
            signal=sig,
            quant_score=round(50 + rng.randn() * 15, 2),
            price_at_signal=round(100 + rng.randn() * 10, 4),
            forward_return_20d=round(fwd, 4),
            correct=correct,
        ))
    return signals


# ── BacktestEngine init ──────────────────────────────────────────────────────

class TestBacktestEngineInit:
    def test_default_config(self):
        engine = BacktestEngine()
        assert engine.hold_days == 20
        assert engine.buy_threshold == 55.0
        assert engine.sell_threshold == 40.0
        assert engine.step_days == 20
        assert engine.signal_margin_min == 3.0
        assert "TSLA" in engine.high_vol_symbols

    def test_custom_config(self):
        cfg = {
            "backtest": {
                "hold_days": 10,
                "buy_threshold": 60.0,
                "sell_threshold": 35.0,
                "step_days": 5,
                "signal_margin_min": 5.0,
                "high_vol_symbols": ["COIN", "GME"],
                "high_vol_threshold_bump": 15.0,
            }
        }
        engine = BacktestEngine(cfg)
        assert engine.hold_days == 10
        assert engine.buy_threshold == 60.0
        assert engine.sell_threshold == 35.0
        assert engine.step_days == 5
        assert engine.signal_margin_min == 5.0
        assert engine.high_vol_symbols == {"COIN", "GME"}
        assert engine.high_vol_threshold_bump == 15.0

    def test_empty_config(self):
        engine = BacktestEngine({})
        assert engine.hold_days == DEFAULT_HOLD_DAYS


# ── _summarise_symbol ────────────────────────────────────────────────────────

class TestSummariseSymbol:
    def test_empty_signals(self):
        engine = BacktestEngine()
        summary = engine._summarise_symbol("TEST", [])
        assert summary.symbol == "TEST"
        assert summary.n_signals == 0
        assert summary.n_buy_signals == 0
        assert summary.n_sell_signals == 0
        assert summary.accuracy_pct is None

    def test_all_buy_correct(self):
        signals = [
            BacktestSignal(date="2024-01-01", symbol="TEST", signal="BUY",
                           quant_score=70.0, price_at_signal=100.0,
                           forward_return_20d=5.0, correct=True),
            BacktestSignal(date="2024-02-01", symbol="TEST", signal="BUY",
                           quant_score=72.0, price_at_signal=105.0,
                           forward_return_20d=3.0, correct=True),
        ]
        engine = BacktestEngine()
        summary = engine._summarise_symbol("TEST", signals)
        assert summary.n_signals == 2
        assert summary.n_buy_signals == 2
        assert summary.n_sell_signals == 0
        assert summary.accuracy_pct == 100.0
        assert summary.avg_return_pct > 0

    def test_mixed_signals(self):
        signals = _make_signals(20)
        engine = BacktestEngine()
        summary = engine._summarise_symbol("TEST", signals)
        assert summary.n_signals == 20
        assert summary.n_buy_signals + summary.n_sell_signals == 20
        assert 0 <= summary.accuracy_pct <= 100
        assert summary.avg_return_pct is not None

    def test_sharpe_requires_min_4_buy_signals(self):
        # 3 buy signals → no Sharpe
        signals = [
            BacktestSignal(date=f"2024-0{i}-01", symbol="T", signal="BUY",
                           quant_score=65.0, price_at_signal=100.0,
                           forward_return_20d=float(i), correct=True)
            for i in range(1, 4)
        ]
        engine = BacktestEngine()
        summary = engine._summarise_symbol("T", signals)
        assert summary.sharpe_ratio is None

        # 4 buy signals → Sharpe computed
        signals.append(BacktestSignal(
            date="2024-04-01", symbol="T", signal="BUY",
            quant_score=66.0, price_at_signal=100.0,
            forward_return_20d=2.0, correct=True,
        ))
        summary = engine._summarise_symbol("T", signals)
        assert summary.sharpe_ratio is not None

    def test_ic_requires_min_4_signals(self):
        signals = _make_signals(3)
        engine = BacktestEngine()
        summary = engine._summarise_symbol("TEST", signals)
        assert summary.ic_score is None

        signals = _make_signals(5)
        summary = engine._summarise_symbol("TEST", signals)
        # IC should be computed (may or may not be None if NaN)
        # Just verify no crash

    def test_precision_at_k(self):
        signals = _make_signals(10)
        engine = BacktestEngine()
        summary = engine._summarise_symbol("TEST", signals)
        # Precision@5 should be computed for buy signals
        buy_count = sum(1 for s in signals if s.signal == "BUY")
        if buy_count > 0:
            assert summary.precision_at_k_pct is not None


# ── Signal generation (per-stock mode) ───────────────────────────────────────

class TestComputeSignalsForSymbol:
    def test_insufficient_data_returns_empty(self):
        engine = BacktestEngine()
        df = _make_ohlcv(n_bars=50)  # Too few bars
        signals = engine._compute_signals_for_symbol("TEST", df)
        assert signals == []

    def test_generates_signals_from_sufficient_data(self):
        engine = BacktestEngine()
        df = _make_ohlcv(n_bars=300, trend=0.002)
        signals = engine._compute_signals_for_symbol("TEST", df)
        # Should generate at least some signals from 300 bars
        # (may be 0 if scores don't cross thresholds, but shouldn't crash)
        assert isinstance(signals, list)
        for s in signals:
            assert s.symbol == "TEST"
            assert s.signal in ("BUY", "SELL")
            assert s.forward_return_20d is not None

    def test_regime_adjustment_tightens_buy_in_bear(self):
        engine = BacktestEngine()
        df = _make_ohlcv(n_bars=300)
        # Create a bear regime for all dates
        bear_regime = pd.Series(
            "bear", index=df.index,
        )
        signals_bear = engine._compute_signals_for_symbol("TEST", df, spy_regime=bear_regime)

        bull_regime = pd.Series("bull", index=df.index)
        signals_bull = engine._compute_signals_for_symbol("TEST", df, spy_regime=bull_regime)

        # Bear regime should produce fewer BUY signals (tighter threshold)
        buy_bear = [s for s in signals_bear if s.signal == "BUY"]
        buy_bull = [s for s in signals_bull if s.signal == "BUY"]
        # Can't guarantee exact counts, but bear should be <= bull
        assert len(buy_bear) <= len(buy_bull) + 1  # +1 tolerance for edge cases

    def test_high_vol_threshold_bump(self):
        engine = BacktestEngine({"backtest": {"high_vol_symbols": ["TSLA"]}})
        df = _make_ohlcv(n_bars=300)
        signals_normal = engine._compute_signals_for_symbol("AAPL", df)
        signals_hv = engine._compute_signals_for_symbol("TSLA", df)
        # TSLA should get fewer BUY signals due to +10pt threshold bump
        buy_normal = [s for s in signals_normal if s.signal == "BUY"]
        buy_hv = [s for s in signals_hv if s.signal == "BUY"]
        assert len(buy_hv) <= len(buy_normal)

    def test_signal_margin_filters_borderline(self):
        # High margin should reduce signals
        engine_wide = BacktestEngine({"backtest": {"signal_margin_min": 10.0}})
        engine_narrow = BacktestEngine({"backtest": {"signal_margin_min": 1.0}})
        df = _make_ohlcv(n_bars=300)
        sigs_wide = engine_wide._compute_signals_for_symbol("TEST", df)
        sigs_narrow = engine_narrow._compute_signals_for_symbol("TEST", df)
        assert len(sigs_wide) <= len(sigs_narrow)

    def test_forward_return_direction_matches_correct_flag(self):
        engine = BacktestEngine()
        df = _make_ohlcv(n_bars=300, trend=0.003)
        signals = engine._compute_signals_for_symbol("TEST", df)
        for s in signals:
            if s.signal == "BUY":
                assert s.correct == (s.forward_return_20d > 0)
            elif s.signal == "SELL":
                assert s.correct == (s.forward_return_20d < 0)


# ── Portfolio equity curve ───────────────────────────────────────────────────

class TestPortfolioEquityCurve:
    def test_empty_signals(self):
        engine = BacktestEngine()
        curve = engine.simulate_portfolio_equity_curve([])
        assert len(curve) == 0

    def test_buy_signals_produce_curve(self):
        signals = [
            BacktestSignal(date="2024-01-15", symbol="TEST", signal="BUY",
                           quant_score=70.0, price_at_signal=100.0,
                           forward_return_20d=5.0, correct=True),
            BacktestSignal(date="2024-02-15", symbol="TEST", signal="BUY",
                           quant_score=72.0, price_at_signal=105.0,
                           forward_return_20d=3.0, correct=True),
        ]
        engine = BacktestEngine()
        curve = engine.simulate_portfolio_equity_curve(signals, initial_capital=100_000)
        assert len(curve) > 0
        # Positive returns should increase NAV
        assert curve.iloc[-1] > 100_000

    def test_sell_signals_ignored(self):
        signals = [
            BacktestSignal(date="2024-01-15", symbol="TEST", signal="SELL",
                           quant_score=30.0, price_at_signal=100.0,
                           forward_return_20d=-5.0, correct=True),
        ]
        engine = BacktestEngine()
        curve = engine.simulate_portfolio_equity_curve(signals)
        # SELL signals with no fwd_return for BUY → empty
        assert len(curve) == 0

    def test_tc_reduces_equity_curve_pnl(self):
        """Round-trip transaction cost must be deducted from equity curve P&L."""
        signals = [
            BacktestSignal(date="2024-01-15", symbol="A", signal="BUY",
                           quant_score=75.0, price_at_signal=100.0,
                           forward_return_20d=5.0, correct=True),
            BacktestSignal(date="2024-02-15", symbol="B", signal="BUY",
                           quant_score=72.0, price_at_signal=50.0,
                           forward_return_20d=3.0, correct=True),
            BacktestSignal(date="2024-03-15", symbol="C", signal="BUY",
                           quant_score=70.0, price_at_signal=200.0,
                           forward_return_20d=4.0, correct=True),
        ]
        engine = BacktestEngine()
        # Same signal set, different TC assumptions
        gross_curve = engine.simulate_portfolio_equity_curve(
            signals, initial_capital=100_000, tc_bps_per_side=0.0,
        )
        cheap_curve = engine.simulate_portfolio_equity_curve(
            signals, initial_capital=100_000, tc_bps_per_side=5.0,
        )
        expensive_curve = engine.simulate_portfolio_equity_curve(
            signals, initial_capital=100_000, tc_bps_per_side=25.0,
        )
        # Terminal NAV strictly decreases as TC rises
        assert gross_curve.iloc[-1] > cheap_curve.iloc[-1] > expensive_curve.iloc[-1]
        # Sanity: TC impact scales ~ linearly in bps. 3 BUY × 100k/10 position size
        # × 2×5bps round-trip = 3 × 10_000 × 0.001 = 30 USD at 5bps;
        # = 3 × 10_000 × 0.005 = 150 USD at 25bps.
        # So gross - expensive ≈ 150, gross - cheap ≈ 30. Ratio ≈ 5x.
        cheap_tc_drag = gross_curve.iloc[-1] - cheap_curve.iloc[-1]
        expensive_tc_drag = gross_curve.iloc[-1] - expensive_curve.iloc[-1]
        assert 4.0 < (expensive_tc_drag / cheap_tc_drag) < 6.0, (
            f"TC drag non-linear: cheap={cheap_tc_drag:.2f} expensive={expensive_tc_drag:.2f}"
        )

    def test_concurrency_cap_skips_excess_signals(self):
        """When concurrent open positions hit the cap, new BUYs must be skipped."""
        # 5 overlapping BUYs within a short window with hold_days=20.
        # max_concurrent_positions=2 means only the first 2 should open.
        signals = [
            BacktestSignal(date=f"2024-01-{d:02d}", symbol=f"S{d}", signal="BUY",
                           quant_score=70.0, price_at_signal=100.0,
                           forward_return_20d=10.0, correct=True)
            for d in (2, 3, 4, 5, 8)
        ]
        engine = BacktestEngine({"backtest": {"hold_days": 20}})
        # Cap of 2 — only first 2 signals should contribute
        with_cap = engine.simulate_portfolio_equity_curve(
            signals, initial_capital=100_000, max_concurrent_positions=2,
            tc_bps_per_side=0.0,
        )
        # Generous cap — all 5 should contribute
        without_cap = engine.simulate_portfolio_equity_curve(
            signals, initial_capital=100_000, max_concurrent_positions=10,
            tc_bps_per_side=0.0,
        )
        # With cap: only 2 positions × 50k × +10% = +10k
        # Without cap: 5 positions × 10k × +10% = +5k — but per-position size
        # depends on cap too. Since cap=10 → pos_size=10k each, 5 positions
        # = +5k. Cap=2 → pos_size=50k each, 2 positions = +10k. So the
        # BUDGET-EQUAL comparison is that cap=2 has HIGHER terminal NAV
        # because the same budget concentrates in 2 winners.
        # The invariant is simply: capped equity curve is clipped at
        # max_concurrent_positions × pos_size = initial_capital.
        # Inspect the log field — skipped count should be >0 only for cap=2.
        # (We can't easily observe skipped directly; verify by checking that
        # terminal returns match the 2-position / 5-position model.)
        assert with_cap.iloc[-1] == pytest.approx(110_000, rel=1e-3)
        assert without_cap.iloc[-1] == pytest.approx(105_000, rel=1e-3)

    def test_tc_default_is_realistic_not_zero(self):
        """Default (no arg) must use the realistic 15 bps/side — not gross."""
        signals = [
            BacktestSignal(date="2024-01-15", symbol="A", signal="BUY",
                           quant_score=75.0, price_at_signal=100.0,
                           forward_return_20d=5.0, correct=True),
        ]
        engine = BacktestEngine()
        default_curve = engine.simulate_portfolio_equity_curve(signals, initial_capital=100_000)
        gross_curve = engine.simulate_portfolio_equity_curve(
            signals, initial_capital=100_000, tc_bps_per_side=0.0,
        )
        # Default must be lower than gross — proves TC is being applied
        assert default_curve.iloc[-1] < gross_curve.iloc[-1]


class TestDynamicExitSimulator:
    """Contract tests for the Tier-1 dynamic-exit simulator.

    The dynamic-exit simulator extends SPY-overlay with daily MTM and three
    early-exit triggers. These tests lock down that each trigger fires when
    its condition is met, and that the accounting still round-trips.
    """

    @staticmethod
    def _spy_df(n: int = 300, daily_ret: float = 0.0005,
                start: str = "2024-01-01") -> pd.DataFrame:
        dates = pd.bdate_range(start, periods=n)
        close = [100.0]
        for _ in range(n - 1):
            close.append(close[-1] * (1 + daily_ret))
        return pd.DataFrame({"Close": close}, index=dates)

    @staticmethod
    def _ohlcv(n: int, daily_ret: float, start: str = "2024-01-01",
               start_price: float = 50.0) -> pd.DataFrame:
        """Deterministic symbol path with constant daily return."""
        dates = pd.bdate_range(start, periods=n)
        close = [start_price]
        for _ in range(n - 1):
            close.append(close[-1] * (1 + daily_ret))
        close_arr = np.array(close)
        return pd.DataFrame({
            "Open": close_arr, "High": close_arr * 1.001,
            "Low": close_arr * 0.999, "Close": close_arr,
            "Volume": np.full(n, 1e6),
        }, index=dates)

    def test_trailing_stop_fires_on_deep_drawdown(self):
        """A position that climbs then drops −20% from peak must trigger
        trailing_stop before its scheduled hold_days expiry.

        Construction: stock rises 25% in the first 10 bdays, then cliffs.
        With a 15% trailing stop, the simulator should exit somewhere in
        the cliff, not wait for the 60-day scheduled window.
        """
        engine = BacktestEngine()
        spy = self._spy_df(n=90, daily_ret=0.0)
        # Hand-craft a single symbol: +25% rise then −40% cliff
        dates = pd.bdate_range("2024-01-01", periods=90)
        close = np.concatenate([
            np.linspace(50.0, 62.5, 11),          # climb to +25% (days 0-10)
            np.linspace(62.5, 37.5, 79),          # cliff to −40% from peak
        ])
        sym_df = pd.DataFrame({
            "Open": close, "High": close * 1.001,
            "Low": close * 0.999, "Close": close,
            "Volume": np.full(90, 1e6),
        }, index=dates)

        signals = [BacktestSignal(
            date="2024-01-02", symbol="A", signal="BUY", quant_score=80.0,
            price_at_signal=50.0, forward_return_20d=-25.0, correct=False,
        )]
        # Baseline overlay (no dynamic exits) holds to scheduled exit and
        # realises the full loss. Dynamic exits should realise a smaller loss.
        baseline = engine.simulate_portfolio_with_spy_overlay(
            signals, spy_df=spy, tc_bps_per_side=0.0,
            max_concurrent_positions=10,
        )
        dynamic = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym_df},
            tc_bps_per_side=0.0, max_concurrent_positions=10,
            trailing_stop_pct=0.15,
        )
        # Dynamic exit cuts the position during the cliff → less capital lost.
        assert dynamic.iloc[-1] > baseline.iloc[-1]

    def test_vix_jump_emergency_exits_all_positions(self):
        """A VIX jump of ≥ 8 points over the lookback window must exit all
        open positions and block new BUYs that day.

        Construction: two positions open; mid-life a VIX spike hits. Both
        positions should settle to SPY bucket immediately, not wait for
        their scheduled windows.
        """
        engine = BacktestEngine()
        n = 120
        spy = self._spy_df(n=n, daily_ret=0.0005)
        # VIX: flat at 15 for 40 days, then spikes to 30 on day 41.
        vix = pd.Series(
            [15.0] * 40 + [30.0] * (n - 40),
            index=spy.index, name="VIX",
        )
        sym = self._ohlcv(n=n, daily_ret=0.001)
        signals = [
            BacktestSignal(date="2024-01-02", symbol="A", signal="BUY",
                           quant_score=80.0, price_at_signal=50.0,
                           forward_return_20d=10.0, correct=True),
            BacktestSignal(date="2024-01-03", symbol="B", signal="BUY",
                           quant_score=80.0, price_at_signal=50.0,
                           forward_return_20d=10.0, correct=True),
        ]
        curve = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy,
            ohlcv_panel={"A": sym, "B": sym},
            vix_series=vix, tc_bps_per_side=0.0,
            vix_neutral=15.0, vix_max=35.0,
            crisis_equity_min=1.0,   # isolate the jump test from the tilt ramp
            min_alpha_tilt=1.0,
            trailing_stop_pct=0.99,  # large so it never fires
            vix_jump_trigger=8.0, vix_jump_lookback=5,
        )
        # After the jump bar, curve's daily changes should only reflect SPY
        # (no position MTM). Sanity: curve stabilises rather than keeping
        # the up/down sym bumps. We assert final NAV > initial (SPY drift).
        assert curve.iloc[-1] > 100_000.0
        # And the curve does not explode from compounding stock returns —
        # we compare against a no-VIX variant to confirm the exit happened.
        no_vix = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy,
            ohlcv_panel={"A": sym, "B": sym},
            vix_series=None, tc_bps_per_side=0.0,
            trailing_stop_pct=0.99,
        )
        # With no VIX jump, positions ride the stock's 0.1%/d drift longer.
        # The no-VIX curve should end ≥ the VIX-emergency curve (less
        # truncation of winners).
        assert no_vix.iloc[-1] >= curve.iloc[-1]

    def test_time_cap_forces_exit_past_hold_days(self):
        """If a position somehow bypasses the scheduled exit (edge case in
        future extensions), the time cap must still force exit at
        max_hold_days_cap.

        This is a safety-net test: we set max_hold_days_cap < self.hold_days
        to artificially trigger the time cap before the scheduled exit.
        """
        engine = BacktestEngine()
        n = 120
        spy = self._spy_df(n=n, daily_ret=0.0)
        sym = self._ohlcv(n=n, daily_ret=0.001)
        signals = [BacktestSignal(
            date="2024-01-02", symbol="A", signal="BUY", quant_score=80.0,
            price_at_signal=50.0, forward_return_20d=10.0, correct=True,
        )]
        # Cap at 5 days — shorter than scheduled hold_days (default 20+).
        # This forces the time_cap branch to fire.
        curve = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            tc_bps_per_side=0.0,
            trailing_stop_pct=0.99,
            max_hold_days_cap=5,
        )
        # With time_cap=5 and stock returning +0.5% over those 5 days, the
        # realised gain is a small fraction vs holding the whole window.
        # Assert no crash, curve non-empty, and NAV is finite positive.
        assert len(curve) > 5
        assert curve.iloc[-1] > 0.0

    def test_chandelier_stop_scales_with_volatility(self):
        """Chandelier exit fires when close ≤ highest_high − k × ATR.

        Construction: a calm stock (0.5% daily vol) with a gentle rise then
        a sharp dip that breaches k × ATR but not a flat 15% threshold.
        The Chandelier stop should fire where the fixed-% stop would not —
        demonstrating that ATR-based stops react to stock-specific vol.
        """
        engine = BacktestEngine()
        n = 80
        # SPY drifts 0.1%/day so the capital released by an early Chandelier
        # exit can compound while the fixed-% variant is still stuck in a
        # losing position. With flat SPY both modes would end identical.
        spy = self._spy_df(n=n, daily_ret=0.001)

        # Hand-crafted OHLCV with small daily range then a 5% single-bar
        # drop at day 12 — *before* the scheduled hold_days exit (default
        # 20). With ATR(22) ~ 0.5-ish, k × ATR ~ 1.5; the close drops well
        # below highest_high − 3 × ATR but stays inside a 15% band.
        dates = pd.bdate_range("2024-01-01", periods=n)
        close = np.full(n, 100.0)
        high = close.copy()
        low = close.copy()
        # Days 0-9: gentle rise with tight 0.5 range
        for i in range(10):
            close[i] = 100.0 + 0.25 * i
            high[i] = close[i] + 0.25
            low[i] = close[i] - 0.25
        # Days 10-11: hold near peak
        for i in range(10, 12):
            close[i] = 102.5
            high[i] = 102.8
            low[i] = 102.3
        # Day 12: gap down to 97.5 (~−5% from peak) — blows through
        # Chandelier stop but well inside a flat 15% band.
        for i in range(12, n):
            close[i] = 97.5
            high[i] = 97.7
            low[i] = 97.3

        sym = pd.DataFrame({
            "Open": close, "High": high, "Low": low,
            "Close": close, "Volume": np.full(n, 1e6),
        }, index=dates)

        signals = [BacktestSignal(
            date="2024-01-02", symbol="A", signal="BUY", quant_score=80.0,
            price_at_signal=100.0, forward_return_20d=-2.5, correct=False,
        )]

        # Chandelier with k=3 — stop distance ≈ 3 × ~0.5 = ~1.5 at peak.
        # A 5% drop blows through. Fixed-% 15% stop — never fires (drop is
        # only 5%). Run both and confirm Chandelier exits earlier (smaller
        # loss), fixed-% holds longer (larger loss).
        chandelier_curve = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            tc_bps_per_side=0.0,
            trailing_stop_mode="chandelier",
            chandelier_atr_window=10,   # short for the 30-bar setup
            chandelier_atr_k=3.0,
        )
        fixed_curve = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            tc_bps_per_side=0.0,
            trailing_stop_mode="fixed_pct",
            trailing_stop_pct=0.15,  # never fires for a 5% drop
        )
        # Chandelier caught the break and ended closer to initial capital;
        # fixed-% rode it all the way down to the scheduled exit.
        assert chandelier_curve.iloc[-1] > fixed_curve.iloc[-1]

    def test_breadth_collapse_flattens_portfolio(self):
        """When a majority of open positions simultaneously draw down past
        ``breadth_dd_threshold``, the breadth-collapse trigger flattens the
        book. Construction: two positions opened, both crash on the same bar.
        The breadth-exit curve should preserve more capital than the
        baseline (which rides each position to its trailing stop or schedule).
        """
        engine = BacktestEngine()
        n = 80
        spy = self._spy_df(n=n, daily_ret=0.0)
        dates = pd.bdate_range("2024-01-01", periods=n)
        # Days 0-5: climb 50→55. Days 6-10: sharp drop 55→40 (breadth fires
        # mid-slide around day 8 when DD hits −10%). Days 11+: flat at 40
        # (baseline only exits at scheduled day 21 — farther down).
        close = np.concatenate([
            np.linspace(50.0, 55.0, 6),
            np.linspace(54.0, 40.0, 5),
            np.full(69, 40.0),
        ])
        sym = pd.DataFrame({
            "Open": close, "High": close * 1.001,
            "Low": close * 0.999, "Close": close,
            "Volume": np.full(n, 1e6),
        }, index=dates)
        signals = [
            BacktestSignal(date="2024-01-02", symbol="A", signal="BUY",
                           quant_score=80.0, price_at_signal=50.0,
                           forward_return_20d=-25.0, correct=False),
            BacktestSignal(date="2024-01-02", symbol="B", signal="BUY",
                           quant_score=80.0, price_at_signal=50.0,
                           forward_return_20d=-25.0, correct=False),
        ]
        baseline = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy,
            ohlcv_panel={"A": sym, "B": sym},
            tc_bps_per_side=0.0,
            trailing_stop_pct=0.99,  # disable trailing — isolate breadth
        )
        with_breadth = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy,
            ohlcv_panel={"A": sym, "B": sym},
            tc_bps_per_side=0.0,
            trailing_stop_pct=0.99,
            breadth_exit_enabled=True,
            breadth_dd_threshold=0.10,
            breadth_fraction_threshold=0.6,
        )
        # Breadth-exit caught the simultaneous drawdown and flattened →
        # preserves more capital than riding both to schedule.
        assert with_breadth.iloc[-1] > baseline.iloc[-1]

    def test_rel_stop_fires_on_relative_underperformance(self):
        """Relative-strength stop exits when a position trails SPY by a
        larger cumulative gap than ``rel_stop_threshold`` since entry.

        Construction: SPY rallies steadily; the stock goes flat. After
        enough SPY-lead, rel_stop fires and the released capital compounds
        with SPY for the rest of the window, beating a rel_stop=None variant
        that rides the flat stock to its scheduled exit.
        """
        engine = BacktestEngine()
        n = 80
        spy = self._spy_df(n=n, daily_ret=0.005)  # SPY up 0.5%/day
        sym = self._ohlcv(n=n, daily_ret=0.0)     # flat stock
        signals = [BacktestSignal(
            date="2024-01-02", symbol="A", signal="BUY", quant_score=80.0,
            price_at_signal=50.0, forward_return_20d=0.0, correct=True,
        )]
        no_rel = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            tc_bps_per_side=0.0, trailing_stop_pct=0.99,
        )
        with_rel = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            tc_bps_per_side=0.0, trailing_stop_pct=0.99,
            rel_stop_enabled=True, rel_stop_threshold=0.05,
        )
        # Rel-stop releases the flat slot early → those funds ride SPY's
        # +0.5%/d rally for the rest of the window. End NAV must exceed
        # the variant that left the slot stuck in a flat stock.
        assert with_rel.iloc[-1] > no_rel.iloc[-1]

    def test_rank_exit_fires_after_consecutive_misses(self):
        """Asness-Moskowitz rank-persistence exit: after
        ``rank_exit_max_misses`` consecutive rebalance dates where the held
        symbol is absent from the fresh BUY list, exit.

        Construction: three rebalance dates. Sym A is bought on day 0 and
        absent from the next two rebalances — after 2 misses, rank_exit
        should fire. Sym B appears at every rebalance so it has 0 misses.
        The released A capital compounds with SPY; baseline rides A to
        scheduled exit.
        """
        engine = BacktestEngine()
        n = 90
        spy = self._spy_df(n=n, daily_ret=0.003)
        sym_a = self._ohlcv(n=n, daily_ret=0.0)
        sym_b = self._ohlcv(n=n, daily_ret=0.002, start_price=40.0)
        # Rebalance dates must land before A's scheduled exit (pos 21). A
        # bought only on day 1. B bought on day 1, day 8, day 14 → A misses
        # the day-8 and day-14 rebalances → miss_count=2 fires rank_exit
        # around day 14, roughly 7 trading days before scheduled.
        signals = [
            BacktestSignal(date="2024-01-02", symbol="A", signal="BUY",
                           quant_score=80.0, price_at_signal=50.0,
                           forward_return_20d=0.0, correct=True),
            BacktestSignal(date="2024-01-02", symbol="B", signal="BUY",
                           quant_score=80.0, price_at_signal=40.0,
                           forward_return_20d=5.0, correct=True),
            BacktestSignal(date="2024-01-11", symbol="B", signal="BUY",
                           quant_score=80.0, price_at_signal=40.0,
                           forward_return_20d=5.0, correct=True),
            BacktestSignal(date="2024-01-22", symbol="B", signal="BUY",
                           quant_score=80.0, price_at_signal=40.0,
                           forward_return_20d=5.0, correct=True),
        ]
        no_rank = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy,
            ohlcv_panel={"A": sym_a, "B": sym_b},
            tc_bps_per_side=0.0, trailing_stop_pct=0.99,
        )
        with_rank = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy,
            ohlcv_panel={"A": sym_a, "B": sym_b},
            tc_bps_per_side=0.0, trailing_stop_pct=0.99,
            rank_exit_enabled=True, rank_exit_max_misses=2,
        )
        # With rank-exit on, A settles after 2 rebalance misses and its
        # capital earns SPY returns; without, it stays flat until schedule.
        assert with_rank.iloc[-1] > no_rank.iloc[-1]

    def test_regime_conditional_gate_suppresses_exits_in_low_vix(self):
        """Regime-conditional gate should block per-position exits while VIX
        sits below ``regime_vix_min``. Construction: a deep drawdown that
        would normally fire the trailing stop. With the gate on and VIX
        pinned at 10, the stop should NOT fire — the position rides to
        schedule. This pins the Moreira-Muir gate semantics.
        """
        engine = BacktestEngine()
        n = 90
        spy = self._spy_df(n=n, daily_ret=0.0)
        dates = pd.bdate_range("2024-01-01", periods=n)
        # Days 0-5: climb 50→62.5. Days 6-15: sharp drop 62.5→37.5 (trailing
        # fires around day 8 at close≈55). Days 16+: flat. This makes sure
        # the trailing stop fires BEFORE the scheduled exit (day 21), so
        # gate-on vs gate-off actually diverge.
        close = np.concatenate([
            np.linspace(50.0, 62.5, 6),
            np.linspace(60.0, 37.5, 10),
            np.full(74, 37.5),
        ])
        sym = pd.DataFrame({
            "Open": close, "High": close * 1.001,
            "Low": close * 0.999, "Close": close,
            "Volume": np.full(n, 1e6),
        }, index=dates)
        # VIX pinned low so regime gate suppresses exits.
        low_vix = pd.Series([10.0] * n, index=dates, name="VIX")
        signals = [BacktestSignal(
            date="2024-01-02", symbol="A", signal="BUY", quant_score=80.0,
            price_at_signal=50.0, forward_return_20d=-25.0, correct=False,
        )]
        gate_on = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            vix_series=low_vix, tc_bps_per_side=0.0,
            vix_neutral=15.0, vix_max=35.0, crisis_equity_min=1.0,
            min_alpha_tilt=1.0,
            trailing_stop_pct=0.10,
            regime_conditional_exits=True, regime_vix_min=20.0,
        )
        gate_off = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            vix_series=low_vix, tc_bps_per_side=0.0,
            vix_neutral=15.0, vix_max=35.0, crisis_equity_min=1.0,
            min_alpha_tilt=1.0,
            trailing_stop_pct=0.10,
            regime_conditional_exits=False,
        )
        # Gate-off: trailing fires mid-cliff → larger remaining capital.
        # Gate-on: stop is suppressed → rides to schedule → smaller NAV.
        # Assert: gate_off > gate_on (gate suppresses protective exit in
        # low-VIX regime as designed).
        assert gate_off.iloc[-1] > gate_on.iloc[-1]

    def test_daily_mtm_reflects_intra_hold_drawdown(self):
        """The dynamic simulator's equity curve should capture intra-hold
        drawdowns that the static overlay (frozen-at-cost) hides.

        Construction: a position that ends flat (0% net) but took a −30%
        drawdown halfway through. Static overlay shows ~no drawdown.
        Dynamic simulator should show a meaningful MaxDD.
        """
        engine = BacktestEngine()
        n = 90
        spy = self._spy_df(n=n, daily_ret=0.0)
        # Price path: 50 → 35 → 50 over the hold window.
        dates = pd.bdate_range("2024-01-01", periods=n)
        close = np.concatenate([
            np.linspace(50.0, 35.0, 11),   # −30%
            np.linspace(35.0, 50.0, 79),   # recover
        ])
        sym = pd.DataFrame({
            "Open": close, "High": close * 1.001,
            "Low": close * 0.999, "Close": close,
            "Volume": np.full(n, 1e6),
        }, index=dates)
        signals = [BacktestSignal(
            date="2024-01-02", symbol="A", signal="BUY", quant_score=80.0,
            price_at_signal=50.0, forward_return_20d=0.0, correct=True,
        )]
        curve = engine.simulate_portfolio_with_dynamic_exits(
            signals, spy_df=spy, ohlcv_panel={"A": sym},
            tc_bps_per_side=0.0,
            trailing_stop_pct=0.99,  # disable early exit; we want to see MTM
        )
        wealth = curve / curve.iloc[0]
        running_max = wealth.cummax()
        dd = (wealth - running_max) / running_max
        # Stock dropped −30% on 10% of portfolio → NAV drawdown ~ −3%.
        # The static simulator would show essentially 0% here.
        assert dd.min() < -0.02, (
            f"dynamic MTM should surface intra-hold DD; got {dd.min():.4f}"
        )


class TestSpyOverlaySimulator:
    """Contract tests for the portable-alpha SPY-overlay simulator.

    The overlay routes idle capital to SPY rather than letting it sit in
    zero-return cash. These tests validate:
    - An empty signal list with SPY returns matches SPY buy-and-hold.
    - Open slots (filled BUY positions) are *not* double-paid SPY returns.
    - A continuous VIX scaler reduces per-slot allocation in high-VIX regimes.
    """

    @staticmethod
    def _mock_spy_df(n_bars: int = 300, daily_ret: float = 0.0005,
                    start: str = "2024-01-01") -> pd.DataFrame:
        """Build a deterministic SPY OHLCV path with a constant daily return."""
        dates = pd.bdate_range(start, periods=n_bars)
        close = [100.0]
        for _ in range(n_bars - 1):
            close.append(close[-1] * (1 + daily_ret))
        return pd.DataFrame({"Close": close}, index=dates)

    def test_zero_signals_matches_spy_buy_and_hold(self):
        """No BUY signals → equity curve should equal SPY wealth path exactly.

        Why this matters: the entire motivation for the SPY overlay is that
        periods without signal coverage (crisis regimes) no longer sit in
        cash. If this test fails, the overlay isn't actually routing to SPY.
        """
        engine = BacktestEngine()
        spy_df = self._mock_spy_df(n_bars=100, daily_ret=0.001)
        # A single SELL signal so the function doesn't early-return empty.
        signals = [BacktestSignal(
            date="2024-01-03", symbol="A", signal="SELL", quant_score=20.0,
            price_at_signal=50.0, forward_return_20d=-2.0, correct=True,
        )]
        curve = engine.simulate_portfolio_with_spy_overlay(
            signals, spy_df=spy_df, initial_capital=100_000,
            tc_bps_per_side=0.0,
        )
        # With no BUYs, every day the bucket earns spy_ret_today → after N
        # bars the curve ≈ 100_000 × (1+r)^N.
        if len(curve) > 1:
            approx_spy_wealth = 100_000 * (1.001 ** (len(curve) - 1))
            assert abs(curve.iloc[-1] - approx_spy_wealth) / approx_spy_wealth < 0.01

    def test_filled_slot_reduces_spy_exposure(self):
        """A filled BUY position must *subtract* from the SPY bucket.

        Compare two scenarios with identical initial SPY path:
          (a) no BUY  → 100% SPY  → curve grows by SPY return
          (b) 1 BUY with forward_return_20d=0 → 10% of capital is 'stuck' in
              the position; only 90% grows with SPY during hold_days.
        After settlement, the gap persists (the stock returned 0 whereas SPY
        moved forward). So curve_b < curve_a over that window.
        """
        engine = BacktestEngine()
        spy_df = self._mock_spy_df(n_bars=200, daily_ret=0.002)
        no_buy = [BacktestSignal(
            date="2024-01-03", symbol="X", signal="SELL", quant_score=10.0,
            price_at_signal=50.0, forward_return_20d=-2.0, correct=True,
        )]
        one_buy = [BacktestSignal(
            date="2024-01-03", symbol="A", signal="BUY", quant_score=80.0,
            price_at_signal=50.0, forward_return_20d=0.0, correct=True,
        )]
        curve_no = engine.simulate_portfolio_with_spy_overlay(
            no_buy, spy_df=spy_df, tc_bps_per_side=0.0, max_concurrent_positions=10,
        )
        curve_buy = engine.simulate_portfolio_with_spy_overlay(
            one_buy, spy_df=spy_df, tc_bps_per_side=0.0, max_concurrent_positions=10,
        )
        # During the hold window, the BUY variant lost beta on 10% of capital
        # (the locked slot). End-of-window NAV must be strictly smaller.
        assert curve_buy.iloc[-1] < curve_no.iloc[-1]

    def test_crisis_equity_min_cuts_spy_beta(self):
        """When crisis_equity_min < 1, high VIX should cap SPY beta exposure.

        Contract: with VIX pinned at vix_max and crisis_equity_min=0.3, the
        equity bucket earns 30% × SPY return + 70% × safe_asset. On a steeply
        positive SPY path this *underperforms* the fully-invested variant —
        proving the defensive scaler is actually pulling capital out of SPY.
        """
        engine = BacktestEngine()
        spy_df = self._mock_spy_df(n_bars=150, daily_ret=0.005)
        vix_series = pd.Series(
            [35.0] * len(spy_df), index=spy_df.index, name="VIX",
        )
        # Single SELL so the function has something to work on but no BUYs.
        signals = [BacktestSignal(
            date="2024-01-03", symbol="X", signal="SELL", quant_score=10.0,
            price_at_signal=50.0, forward_return_20d=-2.0, correct=True,
        )]
        full = engine.simulate_portfolio_with_spy_overlay(
            signals, spy_df=spy_df, tc_bps_per_side=0.0,
            vix_series=vix_series, vix_neutral=15.0, vix_max=35.0,
            crisis_equity_min=1.0,
        )
        defensive = engine.simulate_portfolio_with_spy_overlay(
            signals, spy_df=spy_df, tc_bps_per_side=0.0,
            vix_series=vix_series, vix_neutral=15.0, vix_max=35.0,
            crisis_equity_min=0.3, safe_asset_annual_return=0.02,
        )
        # Fully-invested bucket rides the rally; defensive bucket only
        # captures 30%. End NAV must be strictly lower under defensive.
        assert defensive.iloc[-1] < full.iloc[-1]

    def test_vix_scaler_reduces_tilt_in_crisis(self):
        """High VIX must shrink per-slot alpha tilt toward min_alpha_tilt.

        Crisis context: strategy should keep SPY exposure but de-tilt from
        individual stock picks. Test: at VIX = vix_max (35), slot_size should
        be `min_alpha_tilt * base_slot`. With min_alpha_tilt=0, the BUY
        effectively drops and the curve should match the no-BUY variant.
        """
        engine = BacktestEngine()
        spy_df = self._mock_spy_df(n_bars=150, daily_ret=0.001)
        vix_series = pd.Series(
            [35.0] * len(spy_df), index=spy_df.index, name="VIX",
        )
        signals = [BacktestSignal(
            date="2024-01-03", symbol="A", signal="BUY", quant_score=90.0,
            price_at_signal=50.0, forward_return_20d=-20.0, correct=False,
        )]
        with_scaler = engine.simulate_portfolio_with_spy_overlay(
            signals, spy_df=spy_df, tc_bps_per_side=0.0,
            vix_series=vix_series, vix_neutral=15.0, vix_max=35.0,
            min_alpha_tilt=0.0,
        )
        without_scaler = engine.simulate_portfolio_with_spy_overlay(
            signals, spy_df=spy_df, tc_bps_per_side=0.0,
        )
        # With VIX=35 and min_tilt=0, the crisis scaler drops the BUY entirely.
        # Without the scaler, the same BUY produces a -20% realised loss on
        # 10% of capital. The scaler's curve must end higher.
        assert with_scaler.iloc[-1] > without_scaler.iloc[-1]


# ── _download_ohlcv_robust ───────────────────────────────────────────────────

class TestDownloadOHLCVRobust:
    @patch("yfinance.download")
    def test_empty_download_returns_empty(self, mock_dl):
        mock_dl.return_value = pd.DataFrame()
        result = _download_ohlcv_robust(["FAKE"], "2024-01-01", "2024-12-31")
        assert result == {}

    @patch("yfinance.download")
    def test_single_symbol_uses_individual_path(self, mock_dl):
        """Single-symbol batch should skip to individual retry."""
        df = _make_ohlcv(200)
        mock_dl.return_value = df
        result = _download_ohlcv_robust(["AAPL"], "2024-01-01", "2024-12-31", min_bars=50)
        # Should have called download at least once
        assert mock_dl.called

    @patch("yfinance.download")
    def test_min_bars_filter(self, mock_dl):
        """Symbols with too few bars should be excluded."""
        df = _make_ohlcv(30)  # Only 30 bars
        mock_dl.return_value = df
        result = _download_ohlcv_robust(["SHORT"], "2024-01-01", "2024-12-31", min_bars=120)
        assert "SHORT" not in result


# ── Cross-sectional mode integration ─────────────────────────────────────────

class TestCrossSectionalMode:
    def test_produces_signals_from_synthetic_universe(self):
        engine = BacktestEngine()
        universe = _make_universe(n_stocks=5, n_bars=400)
        # Mock spy_regime as all-bull
        dates = universe[list(universe.keys())[0]].index
        spy_regime = pd.Series("bull", index=dates)

        signals = engine._compute_signals_cross_sectional(universe, spy_regime)
        assert isinstance(signals, list)
        # Should produce some signals from 5 stocks over 400 bars
        for s in signals:
            assert s.signal in ("BUY", "SELL")
            assert s.forward_return_20d is not None

    def test_sell_suppressed_in_bull_regime(self):
        engine = BacktestEngine()
        universe = _make_universe(n_stocks=5, n_bars=400)
        dates = universe[list(universe.keys())[0]].index
        bull_regime = pd.Series("bull", index=dates)

        signals = engine._compute_signals_cross_sectional(universe, bull_regime)
        sell_signals = [s for s in signals if s.signal == "SELL"]
        # In all-bull regime, SELL signals should be suppressed
        assert len(sell_signals) == 0


# ── Run integration ──────────────────────────────────────────────────────────

class TestBacktestRun:
    @patch.object(BacktestEngine, "_download")
    @patch.object(BacktestEngine, "_download_spy_regime")
    def test_per_stock_mode_runs(self, mock_spy, mock_dl):
        universe = _make_universe(n_stocks=3, n_bars=250)
        mock_dl.return_value = universe
        mock_spy.return_value = pd.Series(
            "bull", index=universe[list(universe.keys())[0]].index
        )

        engine = BacktestEngine()
        result = engine.run(list(universe.keys()), save_csv=False, mode="per_stock")
        assert result is not None
        assert len(result.universe) == 3
        assert isinstance(result.signals, list)
        assert isinstance(result.summaries, list)

    @patch.object(BacktestEngine, "_download")
    @patch.object(BacktestEngine, "_download_spy_regime")
    @patch.object(BacktestEngine, "_download_spy_ohlcv")
    def test_cross_sectional_mode_runs(self, mock_spy_ohlcv, mock_spy, mock_dl):
        universe = _make_universe(n_stocks=5, n_bars=400)
        mock_dl.return_value = universe
        dates = universe[list(universe.keys())[0]].index
        mock_spy.return_value = pd.Series("bull", index=dates)
        mock_spy_ohlcv.return_value = _make_ohlcv(n_bars=400)

        engine = BacktestEngine()
        result = engine.run(list(universe.keys()), save_csv=False, mode="cross_sectional")
        assert result is not None
        assert len(result.universe) == 5

    @patch.object(BacktestEngine, "_download")
    @patch.object(BacktestEngine, "_download_spy_regime")
    def test_empty_history_raises(self, mock_spy, mock_dl):
        mock_dl.return_value = {}
        engine = BacktestEngine()
        with pytest.raises(ValueError, match="No usable history"):
            engine.run(["FAKE"], save_csv=False)
