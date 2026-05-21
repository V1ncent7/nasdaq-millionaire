"""Tests for src/data/events.py — event risk scoring, macro calendar, earnings gaps."""
from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import patch

import pytest

from src.data.events import EventRiskFetcher, _clamp, _is_within_n_days
from src.data.models import EarningsInfo, OptionsSnapshot


class TestClamp:
    def test_normal(self):
        assert _clamp(50.0) == 50.0

    def test_floor(self):
        assert _clamp(-10.0) == 0.0

    def test_ceiling(self):
        assert _clamp(120.0) == 100.0


class TestIsWithinNDays:
    def test_today_is_within(self):
        assert _is_within_n_days(date.today(), 5) is True

    def test_tomorrow_is_within(self):
        assert _is_within_n_days(date.today() + timedelta(days=1), 5) is True

    def test_yesterday_not_within(self):
        assert _is_within_n_days(date.today() - timedelta(days=1), 5) is False

    def test_far_future_not_within(self):
        assert _is_within_n_days(date.today() + timedelta(days=30), 5) is False


class TestEventRiskFetcher:
    @patch("src.data.events._fetch_earnings_gap_history", return_value=[])
    def test_no_events_score_100(self, mock_gaps):
        """No earnings, no macro events near → score should be ~100."""
        fetcher = EventRiskFetcher(macro_alert_days=0)  # 0 days = nothing is "within"
        result = fetcher.fetch("TEST")
        assert result is not None
        # Score may not be exactly 100 due to FOMC/CPI dates being within 0 days
        assert result.event_risk_score >= 85.0

    @patch("src.data.events._fetch_earnings_gap_history", return_value=[8.0, 6.0, 12.0])
    def test_earnings_proximity_penalty(self, mock_gaps):
        """Earnings in 2 days → heavy penalty."""
        earnings = EarningsInfo(symbol="TEST", days_until_earnings=2, is_warning=False)
        fetcher = EventRiskFetcher(macro_alert_days=0)
        result = fetcher.fetch("TEST", earnings=earnings)
        assert result is not None
        # -30 (within 3d) + -8 (avg gap 8.67 > 5) + -5 (max 12 > 15? No: < 15)
        # So score = 100 - 30 - 8 = 62
        assert result.event_risk_score < 70
        assert result.days_until_earnings == 2

    @patch("src.data.events._fetch_earnings_gap_history", return_value=[20.0, 15.0])
    def test_large_historical_gaps(self, mock_gaps):
        """Large avg gap (>10%) → extra penalty."""
        fetcher = EventRiskFetcher(macro_alert_days=0)
        result = fetcher.fetch("TEST")
        assert result is not None
        assert result.avg_earnings_gap_pct == 17.5
        assert result.max_earnings_gap_pct == 20.0
        # -15 (avg > 10) + -5 (max > 15) = score 80
        assert result.event_risk_score <= 80

    @patch("src.data.events._fetch_earnings_gap_history", return_value=[])
    def test_implied_move_from_options(self, mock_gaps):
        """When options data is provided with ATM IV, implied move should be computed."""
        earnings = EarningsInfo(symbol="TEST", days_until_earnings=10, is_warning=False)
        options = OptionsSnapshot(
            symbol="TEST",
            atm_iv=0.40,
            iv_percentile_proxy=1.2,
        )
        fetcher = EventRiskFetcher(macro_alert_days=0)
        result = fetcher.fetch("TEST", options=options, earnings=earnings)
        assert result is not None
        assert result.implied_move_pct is not None
        assert result.implied_move_pct > 0
        assert result.realized_vs_implied == 1.2

    @patch("src.data.events._fetch_earnings_gap_history", return_value=[])
    def test_none_on_complete_failure(self, mock_gaps):
        """Fetcher should return EventRisk (not None) even with minimal data."""
        fetcher = EventRiskFetcher()
        result = fetcher.fetch("TEST")
        # Should still return a valid EventRisk (no crash)
        assert result is not None

    @patch("src.data.events._fetch_earnings_gap_history", return_value=[])
    @patch("src.data.events._FOMC_DATES", [date.today() + timedelta(days=2)])
    def test_fomc_flag(self, mock_gaps):
        """FOMC within alert window → flag set."""
        fetcher = EventRiskFetcher(macro_alert_days=5)
        result = fetcher.fetch("TEST")
        assert result is not None
        assert result.fomc_within_5d is True
        assert result.event_risk_score <= 90  # -10 for FOMC
