"""Tests for the earnings blackout check in signal_router.py."""
import pytest
from src.data.models import Signal
from src.execution.signal_router import check_earnings_blackout


class TestEarningsBlackout:

    def test_buy_blocked_within_window(self):
        allowed, reason = check_earnings_blackout(Signal.BUY, days_until_earnings=3)
        assert allowed is False
        assert "BLACKOUT" in reason

    def test_strong_buy_blocked_within_window(self):
        allowed, reason = check_earnings_blackout(Signal.STRONG_BUY, days_until_earnings=1)
        assert allowed is False

    def test_buy_allowed_outside_window(self):
        allowed, reason = check_earnings_blackout(Signal.BUY, days_until_earnings=10)
        assert allowed is True

    def test_sell_always_allowed(self):
        allowed, _ = check_earnings_blackout(Signal.SELL, days_until_earnings=1)
        assert allowed is True

    def test_hold_always_allowed(self):
        allowed, _ = check_earnings_blackout(Signal.HOLD, days_until_earnings=2)
        assert allowed is True

    def test_no_earnings_date_allows_buy(self):
        allowed, reason = check_earnings_blackout(Signal.BUY, days_until_earnings=None)
        assert allowed is True
        assert "unknown" in reason.lower()

    def test_exactly_at_boundary_is_blocked(self):
        # 5 days until earnings with default window of 5 → blocked
        allowed, _ = check_earnings_blackout(Signal.BUY, days_until_earnings=5, blackout_days=5)
        assert allowed is False

    def test_one_day_past_boundary_is_allowed(self):
        allowed, _ = check_earnings_blackout(Signal.BUY, days_until_earnings=6, blackout_days=5)
        assert allowed is True

    def test_custom_blackout_window(self):
        allowed, _ = check_earnings_blackout(Signal.BUY, days_until_earnings=3, blackout_days=2)
        assert allowed is True  # 3 > 2 → outside custom window

    def test_zero_days_until_earnings_is_allowed(self):
        # Same day earnings: days_until=0 is NOT in (0, blackout_days] range
        allowed, _ = check_earnings_blackout(Signal.BUY, days_until_earnings=0)
        assert allowed is True
