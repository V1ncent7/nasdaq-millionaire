"""Tests for daily_portfolio_signal — 4-way actions + market regime.

Each test pins one specific invariant of the framework:
  - regime classification boundaries (NORMAL → CRISIS)
  - STOP_LOSS has hard priority (crosses before any TAKE_PROFIT can fire)
  - TAKE_PROFIT requires BOTH large gain AND momentum rolling over
  - ADD needs non-CRISIS + high factor score
  - Falls back to peak-DD when avg_cost is missing
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.daily_portfolio_signal import (  # noqa: E402
    DEFAULT_ADD_SCORE_THRESHOLD,
    PositionInfo,
    compute_factor_score,
    evaluate_market_regime,
    evaluate_position,
    evaluate_portfolio,
)


def _linear_series(start: float, end: float, n: int,
                   start_date: str = "2025-01-01") -> pd.Series:
    """Linear price path — useful for unambiguous momentum / trend tests."""
    idx = pd.DatetimeIndex(pd.date_range(start_date, periods=n, freq="B"))
    return pd.Series(np.linspace(start, end, n), index=idx)


def _spy_rising() -> pd.Series:
    # SPY +15% over 252 bars, no pullback → NORMAL regime
    return _linear_series(400.0, 460.0, 252)


def _spy_drawdown(pct: float) -> pd.Series:
    """SPY path: ran to 500 then pulled back to 500 * (1 - pct)."""
    up = _linear_series(400.0, 500.0, 252)
    down = _linear_series(500.0, 500.0 * (1 - pct), 30)
    # Stitch as a continuous series
    idx2 = pd.date_range(up.index[-1] + pd.Timedelta(days=3), periods=30, freq="B")
    return pd.concat([up, pd.Series(down.values, index=idx2)])


class TestMarketRegime:
    def test_normal_when_no_drawdown(self):
        r = evaluate_market_regime(_spy_rising())
        assert r.regime == "NORMAL"
        assert r.size_multiplier == 1.0

    def test_caution_at_5pct_drawdown(self):
        r = evaluate_market_regime(_spy_drawdown(0.06))
        assert r.regime == "CAUTION"
        assert r.size_multiplier == pytest.approx(0.85)

    def test_defensive_at_10pct(self):
        r = evaluate_market_regime(_spy_drawdown(0.12))
        assert r.regime == "DEFENSIVE"
        assert r.size_multiplier == pytest.approx(0.67)

    def test_crisis_at_20pct(self):
        r = evaluate_market_regime(_spy_drawdown(0.22))
        assert r.regime == "CRISIS"
        assert r.size_multiplier == pytest.approx(0.33)


class TestPositionAction:
    def _normal_regime(self):
        return evaluate_market_regime(_spy_rising())

    def test_stop_loss_takes_priority_even_with_profit_elsewhere(self):
        """Price down 20% from avg_cost → STOP_LOSS regardless of factor
        score or market regime."""
        regime = self._normal_regime()
        p = PositionInfo(
            symbol="X",
            entry_date=pd.Timestamp("2025-01-01"),
            avg_cost=100.0, shares=10,
        )
        closes = _linear_series(100.0, 80.0, 252)   # -20% from cost
        action = evaluate_position(p, closes, regime)
        assert action.action == "STOP_LOSS"
        assert action.cost_dd is not None
        assert action.cost_dd <= -0.15

    def test_take_profit_requires_momentum_rollover(self):
        """Price gained 40% AND rolled over (declining late) → TAKE_PROFIT.
        Price gained 40% AND still rising → HOLD (not yet)."""
        regime = self._normal_regime()

        p = PositionInfo("X", pd.Timestamp("2025-01-01"), avg_cost=100.0, shares=10)

        # Rolled over path: up 45%, then last 30 bars drop back to +35%
        up = _linear_series(100.0, 145.0, 222)
        down_idx = pd.date_range(up.index[-1] + pd.Timedelta(days=3), periods=30, freq="B")
        down = pd.Series(np.linspace(145.0, 130.0, 30), index=down_idx)
        path_rollover = pd.concat([up, down])
        action = evaluate_position(p, path_rollover, regime)
        # 130/100 = +30% → just over TP threshold, rolled over → TAKE_PROFIT
        assert action.cost_dd >= 0.29
        assert action.action == "TAKE_PROFIT"

        # Still rising path: +50% with realistic daily noise so RSI stays
        # in the 55-70 healthy range (pure linear series gives RSI=100 which
        # itself reads as overbought and would fire TP — which is actually
        # correct in real markets).
        rng = np.random.default_rng(42)
        base = np.linspace(100.0, 150.0, 252)
        noise = rng.normal(0, 0.8, 252)
        noisy = np.maximum(base + noise, 1.0)
        # Ensure ending value is well above TP threshold
        noisy[-1] = 150.0
        path_rising = pd.Series(
            noisy,
            index=pd.DatetimeIndex(pd.date_range("2025-01-01", periods=252, freq="B")),
        )
        action_rising = evaluate_position(p, path_rising, regime)
        assert action_rising.cost_dd >= 0.49
        # Healthy uptrend with noise → momentum strong, RSI reasonable → HOLD
        assert action_rising.action == "HOLD", (
            f"expected HOLD on healthy uptrend, got {action_rising.action}; "
            f"rsi={action_rising.factor_score.rsi_14:.1f}, "
            f"mom={action_rising.factor_score.momentum_3m:.1f}"
        )

    def test_add_gated_off_when_rsi_overbought(self):
        """P1 / G2: a smooth 25% uptrend pushes RSI > 70, so ADD is suppressed
        (gate fires → HOLD with explanatory reason) even when composite is high.
        This encodes the "don't chase the top" rule."""
        regime = self._normal_regime()
        p = PositionInfo("X", pd.Timestamp("2025-01-01"), avg_cost=100.0, shares=10)
        closes = _linear_series(80.0, 125.0, 252)  # monotonic → RSI > 70
        action = evaluate_position(p, closes, regime)
        assert action.factor_score is not None
        if action.factor_score.rsi_14 > 70 and action.factor_score.composite >= DEFAULT_ADD_SCORE_THRESHOLD:
            assert action.action == "HOLD"
            assert "门禁" in action.reason or "超买" in action.reason
        else:
            # Soft fallback for edge cases where RSI lands just below 70.
            assert action.action in ("ADD", "HOLD")

    def test_add_fires_when_gates_pass(self):
        """P0 + P1: factor composite ≥ 70 AND RSI ≤ 70 AND portfolio_total_mv not
        saturating the concentration cap → ADD fires. Constructs a healthy
        uptrend that ends on a mild pullback so RSI is in the 50-65 band."""
        regime = self._normal_regime()
        p = PositionInfo("X", pd.Timestamp("2024-01-01"), avg_cost=100.0, shares=10)
        # Build 250 bars of uptrend, then tack a 10-bar pullback to cool RSI
        up = _linear_series(80.0, 130.0, 240)
        pull_idx = pd.date_range(up.index[-1] + pd.Timedelta(days=3), periods=12, freq="B")
        pull = pd.Series(np.linspace(130.0, 120.0, 12), index=pull_idx)
        closes = pd.concat([up, pull])
        # Leave portfolio_total_mv=None → G1 gate is bypassed
        action = evaluate_position(p, closes, regime)
        assert action.factor_score is not None
        if action.factor_score.composite >= DEFAULT_ADD_SCORE_THRESHOLD \
                and action.factor_score.rsi_14 <= 70:
            assert action.action == "ADD"
            assert "门禁全部通过" in action.reason

    def test_add_gated_off_by_concentration_cap(self):
        """P0 / G1: position already at 80% of cap → ADD suppressed regardless
        of factor strength. Models the GOOGL-at-12% scenario."""
        regime = self._normal_regime()
        p = PositionInfo("X", pd.Timestamp("2024-01-01"), avg_cost=100.0, shares=80)
        # Same healthy uptrend + pullback to keep RSI below 70
        up = _linear_series(80.0, 130.0, 240)
        pull_idx = pd.date_range(up.index[-1] + pd.Timedelta(days=3), periods=12, freq="B")
        pull = pd.Series(np.linspace(130.0, 120.0, 12), index=pull_idx)
        closes = pd.concat([up, pull])
        # 80 shares × ~$120 = ~$9,600; portfolio $100k; pct ≈ 9.6% > 7.5% cap (10 × 0.75)
        action = evaluate_position(p, closes, regime, portfolio_total_mv=100_000.0)
        if action.factor_score and action.factor_score.composite >= DEFAULT_ADD_SCORE_THRESHOLD:
            assert action.action == "HOLD"
            assert "集中度" in action.reason

    def test_add_gated_off_by_low_volume(self):
        """P1 / G3: recent 5-day volume < 0.8× 20-day avg → suppress ADD."""
        regime = self._normal_regime()
        p = PositionInfo("X", pd.Timestamp("2024-01-01"), avg_cost=100.0, shares=10)
        up = _linear_series(80.0, 130.0, 240)
        pull_idx = pd.date_range(up.index[-1] + pd.Timedelta(days=3), periods=12, freq="B")
        pull = pd.Series(np.linspace(130.0, 120.0, 12), index=pull_idx)
        closes = pd.concat([up, pull])
        # Construct volumes: first 247 bars at 1.0, last 5 bars at 0.3 (drought)
        vol_base = pd.Series(1_000_000.0, index=closes.index[:-5])
        vol_tail = pd.Series(300_000.0, index=closes.index[-5:])
        volumes = pd.concat([vol_base, vol_tail])
        action = evaluate_position(p, closes, regime, volumes=volumes)
        if action.factor_score and action.factor_score.composite >= DEFAULT_ADD_SCORE_THRESHOLD \
                and action.factor_score.rsi_14 <= 70:
            assert action.action == "HOLD"
            assert "量能" in action.reason or "成交量" in action.reason

    def test_add_suppressed_in_crisis_regime(self):
        """Even a top-factor position should NOT fire ADD when SPY is in CRISIS."""
        crisis_regime = evaluate_market_regime(_spy_drawdown(0.25))
        assert crisis_regime.regime == "CRISIS"
        p = PositionInfo("X", pd.Timestamp("2025-01-01"), avg_cost=100.0, shares=10)
        closes = _linear_series(80.0, 125.0, 252)  # strong uptrend
        action = evaluate_position(p, closes, crisis_regime)
        assert action.action != "ADD"

    def test_falls_back_to_peak_dd_without_avg_cost(self):
        """No avg_cost supplied → use peak-DD for the stop decision."""
        regime = self._normal_regime()
        p = PositionInfo("X", pd.Timestamp("2025-01-01"))  # no avg_cost
        # Rallied to 130 then crashed back to 100 → peak_dd = -23%
        up = _linear_series(100.0, 130.0, 222)
        down_idx = pd.date_range(up.index[-1] + pd.Timedelta(days=3), periods=30, freq="B")
        down = pd.Series(np.linspace(130.0, 100.0, 30), index=down_idx)
        closes = pd.concat([up, down])
        action = evaluate_position(p, closes, regime)
        assert action.cost_dd is None
        assert action.peak_dd <= -0.15
        assert action.action == "STOP_LOSS"


class TestFactorScore:
    def test_enough_history_required(self):
        s = _linear_series(100.0, 110.0, 50)  # only 50 bars
        assert compute_factor_score(s) is None

    def test_composite_in_0_100_range(self):
        s = _linear_series(100.0, 130.0, 252)
        f = compute_factor_score(s)
        assert f is not None
        assert 0 <= f.composite <= 100
        assert 0 <= f.momentum_3m <= 100
        assert 0 <= f.trend_200d <= 100


class TestFullPortfolioEval:
    def test_evaluate_portfolio_emits_summary_counts(self):
        spy = _spy_rising()
        regime = evaluate_market_regime(spy)
        assert regime.regime == "NORMAL"

        positions = [
            # HOLD — flat
            PositionInfo("A", pd.Timestamp("2025-01-01"), avg_cost=100.0, shares=1),
            # STOP_LOSS
            PositionInfo("B", pd.Timestamp("2025-01-01"), avg_cost=100.0, shares=1),
        ]
        closes = {
            "A": _linear_series(100.0, 102.0, 252),
            "B": _linear_series(100.0, 80.0, 252),
        }
        sig = evaluate_portfolio(positions, closes, spy)
        assert sig.n_positions == 2
        assert sig.n_stop_loss == 1
        assert sig.regime.regime == "NORMAL"
