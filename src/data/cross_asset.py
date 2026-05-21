"""Cross-Asset Intelligence — DXY, sector ETF RS, credit spread, Cu/Au ratio.

Provides macro-level tailwind/headwind scoring from cross-asset price action.
All data sourced from yfinance. Cached daily.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

import yfinance as yf

from src.data.models import CrossAssetContext

logger = logging.getLogger(__name__)

# Sector → ETF mapping (yfinance sector names)
SECTOR_ETF_MAP: dict[str, str] = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Communication Services": "XLC",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
}

# Fallback for common yfinance sector name variants
_SECTOR_ALIASES: dict[str, str] = {
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Information Technology": "XLK",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Materials": "XLB",
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _safe_roc_20(ticker: str) -> Optional[float]:
    """Compute 20-day rate of change for a ticker. Returns None on failure."""
    try:
        df = yf.download(ticker, period="2mo", progress=False, auto_adjust=True)
        if df is None or len(df) < 21:
            return None
        # Handle MultiIndex columns from yfinance
        close = df["Close"]
        if hasattr(close, "columns"):
            close = close.iloc[:, 0]
        c_now = float(close.iloc[-1])
        c_20 = float(close.iloc[-21])
        if c_20 <= 0:
            return None
        return (c_now / c_20) - 1.0
    except Exception as exc:
        logger.debug("Failed to compute ROC for %s: %s", ticker, exc)
        return None


class CrossAssetFetcher:
    """Fetches cross-asset context for a given sector."""

    def __init__(self, cache_hours: int = 4) -> None:
        self._cache: dict[str, tuple[datetime, CrossAssetContext]] = {}
        self._cache_hours: int = cache_hours

    def fetch(self, sector: str) -> Optional[CrossAssetContext]:
        """Fetch cross-asset context for a sector.

        Returns CrossAssetContext or None on complete failure.
        """
        # Check cache
        cache_key = sector
        if cache_key in self._cache:
            cached_at, cached_result = self._cache[cache_key]
            if (datetime.now() - cached_at).total_seconds() < self._cache_hours * 3600:
                return cached_result

        try:
            sector_etf = SECTOR_ETF_MAP.get(sector) or _SECTOR_ALIASES.get(sector, "SPY")

            # Fetch all ROCs
            spy_roc = _safe_roc_20("SPY")
            sector_roc = _safe_roc_20(sector_etf)
            dxy_roc = _safe_roc_20("DX-Y.NYB")
            hyg_roc = _safe_roc_20("HYG")
            ief_roc = _safe_roc_20("IEI")
            cper_roc = _safe_roc_20("CPER")
            gld_roc = _safe_roc_20("GLD")

            # Credit spread proxy: HYG/IEI ratio change (rising = risk-on)
            credit_spread = None
            if hyg_roc is not None and ief_roc is not None:
                credit_spread = hyg_roc - ief_roc  # Positive = HYG outperforming = credit tightening

            # Cu/Au ratio
            copper_gold_ratio = None
            copper_gold_roc = None
            if cper_roc is not None and gld_roc is not None:
                copper_gold_roc = cper_roc - gld_roc  # Positive = copper outperforming gold
                # Approximate ratio level from ETF prices
                try:
                    cper_df = yf.download("CPER", period="5d", progress=False, auto_adjust=True)
                    gld_df = yf.download("GLD", period="5d", progress=False, auto_adjust=True)
                    if cper_df is not None and gld_df is not None and len(cper_df) > 0 and len(gld_df) > 0:
                        cper_close = cper_df["Close"]
                        gld_close = gld_df["Close"]
                        if hasattr(cper_close, "columns"):
                            cper_close = cper_close.iloc[:, 0]
                        if hasattr(gld_close, "columns"):
                            gld_close = gld_close.iloc[:, 0]
                        copper_gold_ratio = float(cper_close.iloc[-1]) / float(gld_close.iloc[-1])
                except Exception:
                    pass

            # --- Score computation ---
            score = 50.0

            # Sector RS: sector ETF vs SPY 20d return
            if sector_roc is not None and spy_roc is not None:
                sector_excess = sector_roc - spy_roc
                score += _clamp(sector_excess * 200, -20, 20)

            # DXY: weak dollar = tailwind for large multinationals
            if dxy_roc is not None:
                score += _clamp(-dxy_roc * 300, -10, 10)

            # Credit: rising HYG/IEI spread = risk-on
            if credit_spread is not None:
                score += _clamp(credit_spread * 500, -10, 10)

            # Cu/Au trend: rising Cu/Au = growth expectations rising
            if copper_gold_roc is not None:
                score += _clamp(copper_gold_roc * 300, -10, 10)

            score = _clamp(score, 0, 100)

            # Sector RS sub-score (0-100 scale for the sector_rs_score field)
            sector_rs_score = 50.0
            if sector_roc is not None and spy_roc is not None:
                sector_rs_score = _clamp(50 + (sector_roc - spy_roc) * 400, 0, 100)

            result = CrossAssetContext(
                dxy_roc_20=round(dxy_roc, 4) if dxy_roc is not None else None,
                sector_etf=sector_etf,
                sector_roc_20=round(sector_roc, 4) if sector_roc is not None else None,
                sector_rs_score=round(sector_rs_score, 1),
                credit_spread_proxy=round(credit_spread, 4) if credit_spread is not None else None,
                copper_gold_ratio=round(copper_gold_ratio, 4) if copper_gold_ratio is not None else None,
                copper_gold_roc_20=round(copper_gold_roc, 4) if copper_gold_roc is not None else None,
                cross_asset_score=round(score, 1),
            )

            self._cache[cache_key] = (datetime.now(), result)
            return result

        except Exception as exc:
            logger.warning("Cross-asset fetch failed for sector %s: %s", sector, exc)
            return None
