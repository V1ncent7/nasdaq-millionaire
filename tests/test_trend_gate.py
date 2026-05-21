"""Tests for the 200-SMA trend gate in quant_score.py."""
import pytest
from src.data.quant_score import check_trend_gate


class TestTrendGate:

    def test_passes_when_price_above_rising_sma(self):
        passes, reason = check_trend_gate(110.0, sma_200=100.0, sma_200_prev=99.0)
        assert passes is True
        assert "confirmed" in reason.lower()

    def test_blocked_when_price_below_sma(self):
        passes, reason = check_trend_gate(95.0, sma_200=100.0, sma_200_prev=99.0)
        assert passes is False
        assert "BLOCKED" in reason

    def test_passes_when_sma_200_unavailable(self):
        passes, reason = check_trend_gate(95.0, sma_200=None)
        assert passes is True
        assert "unavailable" in reason.lower()

    def test_passes_when_above_but_slope_flat(self):
        # Price above SMA-200, but slope declining — still passes with caution note
        passes, reason = check_trend_gate(105.0, sma_200=100.0, sma_200_prev=101.0)
        assert passes is True
        assert "caution" in reason.lower()

    def test_blocked_when_price_below_declining_sma(self):
        passes, reason = check_trend_gate(88.0, sma_200=92.0, sma_200_prev=95.0)
        assert passes is False

    def test_passes_when_no_prev_sma(self):
        # No prev value — slope assumed non-negative
        passes, reason = check_trend_gate(105.0, sma_200=100.0, sma_200_prev=None)
        assert passes is True

    def test_exactly_at_sma_is_blocked(self):
        # Price == SMA: not strictly above → blocked
        passes, _ = check_trend_gate(100.0, sma_200=100.0, sma_200_prev=99.0)
        assert passes is False
