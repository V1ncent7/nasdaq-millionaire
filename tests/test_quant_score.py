"""Tests for src/data/quant_score.py — sub-scores, composites, decay, thresholds."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.data.models import FundamentalData, PriceData, TechnicalIndicators
from src.data.quant_score import (
    QuantScores,
    ScoringThresholds,
    _clamp,
    _score_rsi,
    _score_macd,
    apply_signal_decay,
    compute_quant_scores,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_price(price: float = 100.0) -> PriceData:
    return PriceData(
        symbol="TEST", current_price=price, previous_close=price * 0.99,
        change_pct=1.0, high_52w=price * 1.2, low_52w=price * 0.7,
        volume=1_000_000, avg_volume=800_000, history_csv="",
    )


def _make_tech(
    rsi: float = 50.0, macd: float = 0.0, signal: float = 0.0, hist: float = 0.0,
    sma20: float = 100.0, sma50: float = 98.0, bb_upper: float = 105.0,
    bb_lower: float = 95.0, bb_middle: float = 100.0,
) -> TechnicalIndicators:
    return TechnicalIndicators(
        symbol="TEST", current_price=100.0,
        rsi_14=rsi,
        macd=macd, macd_signal=signal, macd_histogram=hist,
        bb_upper=bb_upper, bb_middle=bb_middle, bb_lower=bb_lower,
        sma_20=sma20, sma_50=sma50, ema_12=100.0, ema_26=99.0,
        atr_14=2.0, atr_pct=0.02,
    )


def _make_fund(
    pe: float = 20.0, forward_pe: float = 18.0,
    revenue_growth: float = 0.10, earnings_growth: float = 0.15,
    profit_margins: float = 0.20, roe: float = 0.18,
    debt_to_equity: float = 50.0,
) -> FundamentalData:
    return FundamentalData(
        symbol="TEST", trailing_pe=pe, forward_pe=forward_pe,
        revenue_growth=revenue_growth, earnings_growth=earnings_growth,
        profit_margins=profit_margins, return_on_equity=roe,
        debt_to_equity=debt_to_equity,
        analyst_target_mean=120.0, analyst_recommendation="buy",
        beta=1.0,
    )


# ── Tests ────────────────────────────────────────────────────────────────────

class TestClamp:
    def test_within(self):
        assert _clamp(50.0) == 50.0

    def test_floor(self):
        assert _clamp(-5.0) == 0.0

    def test_ceiling(self):
        assert _clamp(110.0) == 100.0


class TestScoreRSI:
    def test_oversold_bullish(self):
        score = _score_rsi(20.0)
        assert score > 70, f"Oversold RSI=20 should be bullish, got {score}"

    def test_overbought_bearish(self):
        score = _score_rsi(80.0)
        assert score < 30, f"Overbought RSI=80 should be bearish, got {score}"

    def test_neutral_mid(self):
        score = _score_rsi(50.0)
        assert 45 <= score <= 55, f"Neutral RSI=50 should be near 50, got {score}"

    def test_none_returns_50(self):
        assert _score_rsi(None) == 50.0

    def test_custom_thresholds(self):
        thr = ScoringThresholds({"rsi_oversold": 25, "rsi_overbought": 75})
        # RSI=25 is exactly at oversold → should be bullish
        score = _score_rsi(25.0, thr)
        assert score >= 70


class TestScoreMACD:
    def test_bullish_crossover(self):
        score = _score_macd(1.5, 0.5, 1.0)
        assert score > 60

    def test_bearish_crossover(self):
        score = _score_macd(-1.5, -0.5, -1.0)
        assert score < 40

    def test_none_neutral(self):
        assert _score_macd(None, None, None) == 50.0


class TestSignalDecay:
    def test_no_decay_at_zero_age(self):
        assert apply_signal_decay(80.0, 0.0, 7) == 80.0

    def test_half_decay_at_half_life(self):
        result = apply_signal_decay(80.0, 7.0, 7)
        # Should be 50 + (80-50)*0.5 = 65
        assert abs(result - 65.0) < 0.5

    def test_full_decay_to_neutral(self):
        result = apply_signal_decay(80.0, 100.0, 7)
        # After many half-lives, should be very close to 50
        assert abs(result - 50.0) < 1.0

    def test_bearish_signal_decays_toward_50(self):
        result = apply_signal_decay(20.0, 7.0, 7)
        # 50 + (20-50)*0.5 = 50 - 15 = 35
        assert abs(result - 35.0) < 0.5


class TestComputeQuantScores:
    def test_basic_computation(self):
        scores = compute_quant_scores(
            _make_price(), _make_tech(), _make_fund(),
        )
        assert 0 <= scores.overall_score <= 100
        assert 0 <= scores.technical_composite <= 100
        assert 0 <= scores.fundamental_composite <= 100

    def test_bullish_inputs(self):
        """Oversold RSI, bullish MACD, cheap valuation → high score."""
        scores = compute_quant_scores(
            _make_price(100.0),
            _make_tech(rsi=25.0, macd=2.0, signal=0.5, hist=1.5),
            _make_fund(pe=12.0, forward_pe=10.0, revenue_growth=0.25,
                       earnings_growth=0.30, profit_margins=0.30, roe=0.25),
        )
        assert scores.overall_score > 60, f"Bullish inputs should score >60, got {scores.overall_score}"

    def test_bearish_inputs(self):
        """Overbought RSI, bearish MACD, expensive valuation → low score."""
        scores = compute_quant_scores(
            _make_price(100.0),
            _make_tech(rsi=80.0, macd=-2.0, signal=-0.5, hist=-1.5),
            _make_fund(pe=60.0, forward_pe=55.0, revenue_growth=-0.05,
                       earnings_growth=-0.10, profit_margins=0.05, roe=0.05,
                       debt_to_equity=200.0),
        )
        assert scores.overall_score < 45, f"Bearish inputs should score <45, got {scores.overall_score}"

    def test_custom_thresholds_affect_rsi_subscore(self):
        """Changing RSI thresholds should change the raw RSI sub-score."""
        # RSI=25 with oversold=30 (default) → clearly oversold → high score
        default = _score_rsi(25.0, ScoringThresholds())
        # RSI=25 with oversold=20 → in transition zone → lower score
        tight = _score_rsi(25.0, ScoringThresholds({"rsi_oversold": 20}))
        assert default > tight, f"Default ({default}) should > tight ({tight}) for RSI=25"

    def test_data_confidence_all_present(self):
        scores = compute_quant_scores(
            _make_price(), _make_tech(), _make_fund(),
        )
        assert scores.technical_confidence > 0.5
        assert scores.fundamental_confidence > 0.5

    def test_summary_string(self):
        scores = compute_quant_scores(
            _make_price(), _make_tech(), _make_fund(),
        )
        s = scores.summary()
        assert "Overall" in s
        assert "Tech breakdown" in s
        assert "Fund breakdown" in s

    def test_signal_dynamics_modifier(self):
        """Providing signal_dynamics should adjust overall score."""
        from src.data.models import SignalDynamics
        base = compute_quant_scores(
            _make_price(), _make_tech(), _make_fund(),
        )
        bullish_dyn = SignalDynamics(
            score_delta_5d=10.0, score_acceleration=5.0,
            consensus_count=8, rsi_delta_5d=15.0,
            macd_hist_slope=0.5, momentum_accelerating=True,
            regime_of_signal="breakout",
            threshold_freshness_days=1, dynamics_score=85.0,
        )
        boosted = compute_quant_scores(
            _make_price(), _make_tech(), _make_fund(),
            signal_dynamics=bullish_dyn,
        )
        # Bullish dynamics (score 85, so modifier = (85-50)*0.05 = +1.75) should nudge up
        assert boosted.overall_score >= base.overall_score

    def test_decayed_score(self):
        scores = compute_quant_scores(
            _make_price(), _make_tech(), _make_fund(),
        )
        # Artificially age the score
        scores.computed_at = datetime.utcnow() - timedelta(days=14)
        decayed = scores.decayed_overall_score(half_life_days=7)
        # After 2 half-lives, score should be closer to 50
        assert abs(decayed - 50) < abs(scores.overall_score - 50)
