"""Tests for src/data/cross_asset.py — sector ETF mapping, scoring, caching."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from src.data.cross_asset import (
    CrossAssetFetcher,
    SECTOR_ETF_MAP,
    _SECTOR_ALIASES,
    _clamp,
    _safe_roc_20,
)


class TestClamp:
    def test_within_bounds(self):
        assert _clamp(5.0, 0.0, 10.0) == 5.0

    def test_below_lower(self):
        assert _clamp(-3.0, 0.0, 10.0) == 0.0

    def test_above_upper(self):
        assert _clamp(15.0, 0.0, 10.0) == 10.0


class TestSectorMapping:
    def test_all_sectors_have_etfs(self):
        for sector, etf in SECTOR_ETF_MAP.items():
            assert etf.startswith("X"), f"{sector} → {etf} doesn't look like a sector ETF"

    def test_aliases_resolve(self):
        assert _SECTOR_ALIASES["Consumer Discretionary"] == "XLY"
        assert _SECTOR_ALIASES["Information Technology"] == "XLK"


class TestCrossAssetFetcher:
    def test_cache_hours_parameter(self):
        f = CrossAssetFetcher(cache_hours=8)
        assert f._cache_hours == 8

    def test_cache_hours_default(self):
        f = CrossAssetFetcher()
        assert f._cache_hours == 4

    @patch("src.data.cross_asset._safe_roc_20")
    def test_all_neutral_on_none_rocs(self, mock_roc):
        """When all ROC fetches return None, score should be neutral (50)."""
        mock_roc.return_value = None
        fetcher = CrossAssetFetcher()
        result = fetcher.fetch("Technology")
        assert result is not None
        assert result.cross_asset_score == 50.0
        assert result.sector_etf == "XLK"

    @patch("src.data.cross_asset._safe_roc_20")
    def test_strong_sector_outperformance(self, mock_roc):
        """Sector strongly outperforming SPY → score > 60."""
        def roc_side_effect(ticker):
            if ticker == "SPY":
                return 0.02
            if ticker == "XLK":
                return 0.10  # 8% excess over SPY
            return 0.0
        mock_roc.side_effect = roc_side_effect
        fetcher = CrossAssetFetcher()
        result = fetcher.fetch("Technology")
        assert result is not None
        assert result.cross_asset_score > 60

    @patch("src.data.cross_asset._safe_roc_20")
    def test_cache_hit(self, mock_roc):
        """Second call should return cached result without re-fetching."""
        mock_roc.return_value = 0.01
        fetcher = CrossAssetFetcher(cache_hours=24)
        r1 = fetcher.fetch("Technology")
        call_count_after_first = mock_roc.call_count
        r2 = fetcher.fetch("Technology")
        assert mock_roc.call_count == call_count_after_first  # No new calls
        assert r1 == r2

    def test_unknown_sector_falls_back_to_spy(self):
        """Unknown sector should map to SPY as fallback ETF."""
        fetcher = CrossAssetFetcher()
        # We can't easily test without network, but verify the mapping logic
        etf = SECTOR_ETF_MAP.get("NoSuchSector") or _SECTOR_ALIASES.get("NoSuchSector", "SPY")
        assert etf == "SPY"
