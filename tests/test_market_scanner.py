"""Tests for market_scanner — overlap detection + candidate ranking."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.daily_portfolio_signal import evaluate_market_regime  # noqa: E402
from scripts.market_scanner import (  # noqa: E402
    find_overlaps,
    scan_watchlist,
)


def _linear_series(start: float, end: float, n: int) -> pd.Series:
    idx = pd.DatetimeIndex(pd.date_range("2025-01-01", periods=n, freq="B"))
    return pd.Series(np.linspace(start, end, n), index=idx)


def _rising_spy() -> pd.Series:
    return _linear_series(400.0, 460.0, 252)


def _crisis_spy() -> pd.Series:
    up = _linear_series(400.0, 500.0, 252)
    down_idx = pd.date_range(up.index[-1] + pd.Timedelta(days=3), periods=30, freq="B")
    down = pd.Series(np.linspace(500.0, 380.0, 30), index=down_idx)
    return pd.concat([up, down])


EXPOSURE_GROUPS = {
    "US_LARGE": ["VOO", "VTI", "SPY"],
    "US_TECH": ["QQQ", "XLK"],
    "MEGA_TECH": ["AAPL", "MSFT", "GOOGL", "META"],
}


class TestOverlapDetection:
    def test_overlap_with_same_group_member(self):
        held = {"VOO"}
        overlaps, groups = find_overlaps("VTI", held, EXPOSURE_GROUPS)
        assert overlaps == ["VOO"]
        assert groups == ["US_LARGE"]

    def test_no_overlap_across_groups(self):
        held = {"VOO"}
        overlaps, groups = find_overlaps("AAPL", held, EXPOSURE_GROUPS)
        assert overlaps == []
        assert groups == []

    def test_multiple_group_overlap(self):
        held = {"QQQ", "VOO"}
        # VTI overlaps with VOO in US_LARGE
        overlaps, groups = find_overlaps("VTI", held, EXPOSURE_GROUPS)
        assert "VOO" in overlaps
        assert groups == ["US_LARGE"]


class TestScannerCore:
    def test_crisis_regime_returns_empty_list(self):
        """No BUY recommendations during a crisis."""
        regime = evaluate_market_regime(_crisis_spy())
        assert regime.regime == "CRISIS"
        closes = {"AAPL": _linear_series(100.0, 150.0, 252)}
        candidates = scan_watchlist(
            closes=closes, regime=regime, held_symbols=set(),
            watchlist_symbols=["AAPL"], exposure_groups={},
        )
        assert candidates == []

    def test_held_symbols_filtered_by_default(self):
        regime = evaluate_market_regime(_rising_spy())
        closes = {
            "AAPL": _linear_series(100.0, 150.0, 252),
            "MSFT": _linear_series(100.0, 150.0, 252),
        }
        candidates = scan_watchlist(
            closes=closes, regime=regime, held_symbols={"AAPL"},
            watchlist_symbols=["AAPL", "MSFT"],
            exposure_groups={}, top_n=5,
        )
        # AAPL is held → filtered; MSFT remains
        assert [c.symbol for c in candidates] == ["MSFT"]

    def test_overlap_penalty_reduces_rank(self):
        """With penalty active, overlap candidate scores less than fresh ones."""
        regime = evaluate_market_regime(_rising_spy())
        closes = {
            "VTI": _linear_series(100.0, 160.0, 252),   # strong rally
            "AAPL": _linear_series(100.0, 160.0, 252),  # identical strength
        }
        # user holds VOO → VTI overlaps in US_LARGE
        candidates = scan_watchlist(
            closes=closes, regime=regime, held_symbols={"VOO"},
            watchlist_symbols=["VTI", "AAPL"],
            exposure_groups=EXPOSURE_GROUPS,
            top_n=5,
        )
        # Both qualify, but AAPL (no overlap) outranks VTI (overlaps VOO)
        assert [c.symbol for c in candidates] == ["AAPL", "VTI"]
        vti = next(c for c in candidates if c.symbol == "VTI")
        aapl = next(c for c in candidates if c.symbol == "AAPL")
        # VTI has overlap flag populated; AAPL does not
        assert "VOO" in vti.overlap_with
        assert aapl.overlap_with == []
        # Raw scores should be identical, final score of VTI penalised
        assert vti.raw_score == aapl.raw_score
        assert vti.score < aapl.score
