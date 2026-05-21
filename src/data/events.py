"""Event Risk Quantifier — earnings gap history, implied move, macro calendar.

Quantifies near-term event risk that could cause gap moves regardless of
fundamental or technical signals.
"""
from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta
from typing import Optional

import yfinance as yf

from src.data.models import EarningsInfo, EventRisk, OptionsSnapshot

logger = logging.getLogger(__name__)

# Hard-coded FOMC meeting dates for 2025-2026 (can be updated annually)
# Source: Federal Reserve Board
_FOMC_DATES: list[date] = [
    # 2025
    date(2025, 1, 29), date(2025, 3, 19), date(2025, 5, 7),
    date(2025, 6, 18), date(2025, 7, 30), date(2025, 9, 17),
    date(2025, 10, 29), date(2025, 12, 17),
    # 2026
    date(2026, 1, 28), date(2026, 3, 18), date(2026, 4, 29),
    date(2026, 6, 17), date(2026, 7, 29), date(2026, 9, 16),
    date(2026, 10, 28), date(2026, 12, 16),
]

# CPI release dates (typically ~12th-13th of each month)
_CPI_DATES: list[date] = [
    # 2025
    date(2025, 1, 15), date(2025, 2, 12), date(2025, 3, 12),
    date(2025, 4, 10), date(2025, 5, 13), date(2025, 6, 11),
    date(2025, 7, 15), date(2025, 8, 12), date(2025, 9, 10),
    date(2025, 10, 14), date(2025, 11, 12), date(2025, 12, 10),
    # 2026
    date(2026, 1, 14), date(2026, 2, 11), date(2026, 3, 11),
    date(2026, 4, 14), date(2026, 5, 12), date(2026, 6, 10),
    date(2026, 7, 14), date(2026, 8, 12), date(2026, 9, 16),
    date(2026, 10, 13), date(2026, 11, 10), date(2026, 12, 9),
]


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _is_within_n_days(target: date, n: int = 5) -> bool:
    """Check if target date is within the next n calendar days."""
    today = date.today()
    return today <= target <= today + timedelta(days=n)


def _fetch_earnings_gap_history(symbol: str, quarters: int = 8) -> list[float]:
    """Fetch historical earnings surprise percentages as gap proxies.

    Returns list of absolute surprise percentages (e.g., [5.2, 3.1, ...]).
    """
    gaps: list[float] = []
    try:
        ticker = yf.Ticker(symbol)
        # Use earnings_history for surprise data
        eh = getattr(ticker, "earnings_history", None)
        if eh is not None and hasattr(eh, "iterrows"):
            for _, row in eh.iterrows():
                surprise = row.get("surprisePercent") or row.get("epsActual", 0) - row.get("epsEstimate", 0)
                if surprise is not None:
                    try:
                        gaps.append(abs(float(surprise)))
                    except (ValueError, TypeError):
                        pass
        # Fallback: use earnings_dates for gap estimation
        if not gaps:
            ed = getattr(ticker, "earnings_dates", None)
            if ed is not None and hasattr(ed, "iterrows"):
                for _, row in ed.iterrows():
                    surprise = row.get("Surprise(%)")
                    if surprise is not None:
                        try:
                            gaps.append(abs(float(surprise)))
                        except (ValueError, TypeError):
                            pass
    except Exception as exc:
        logger.debug("Failed to fetch earnings gap history for %s: %s", symbol, exc)

    return gaps[:quarters]


class EventRiskFetcher:
    """Fetches and scores event risk for a symbol."""

    def __init__(self, macro_alert_days: int = 5, earnings_gap_quarters: int = 8) -> None:
        self._macro_alert_days = macro_alert_days
        self._earnings_gap_quarters = earnings_gap_quarters

    def fetch(
        self,
        symbol: str,
        options: Optional[OptionsSnapshot] = None,
        earnings: Optional[EarningsInfo] = None,
    ) -> Optional[EventRisk]:
        """Compute event risk for a symbol.

        Returns EventRisk or None on complete failure.
        """
        try:
            # --- Earnings proximity ---
            days_until_earnings = None
            if earnings and earnings.days_until_earnings is not None:
                days_until_earnings = earnings.days_until_earnings

            # --- Historical earnings gaps ---
            historical_gaps = _fetch_earnings_gap_history(
                symbol, self._earnings_gap_quarters,
            )
            avg_gap = sum(historical_gaps) / len(historical_gaps) if historical_gaps else 0.0
            max_gap = max(historical_gaps) if historical_gaps else 0.0

            # --- Implied move from options ---
            implied_move_pct = None
            realized_vs_implied = None
            if options and options.atm_iv is not None and days_until_earnings is not None and days_until_earnings > 0:
                # ATM straddle implied move ≈ IV × sqrt(DTE / 252)
                implied_move_pct = options.atm_iv * math.sqrt(days_until_earnings / 252.0)
                # Compare with iv_percentile_proxy as realized/implied ratio
                if options.iv_percentile_proxy is not None and implied_move_pct > 0:
                    realized_vs_implied = options.iv_percentile_proxy

            # --- Macro calendar checks ---
            fomc_within_5d = any(
                _is_within_n_days(d, self._macro_alert_days) for d in _FOMC_DATES
            )
            cpi_within_5d = any(
                _is_within_n_days(d, self._macro_alert_days) for d in _CPI_DATES
            )

            # --- Event risk score (100 = no risk, 0 = very high risk) ---
            score = 100.0

            # Earnings proximity penalty
            if days_until_earnings is not None:
                if days_until_earnings <= 3:
                    score -= 30
                elif days_until_earnings <= 7:
                    score -= 20
                elif days_until_earnings <= 14:
                    score -= 10

            # Historical gap magnitude penalty
            if avg_gap > 10:
                score -= 15
            elif avg_gap > 5:
                score -= 8
            elif avg_gap > 3:
                score -= 3

            # Large max gap penalty
            if max_gap > 15:
                score -= 5

            # Macro event penalties
            if fomc_within_5d:
                score -= 10
            if cpi_within_5d:
                score -= 5

            score = _clamp(score, 0, 100)

            return EventRisk(
                days_until_earnings=days_until_earnings,
                historical_earnings_gaps=[round(g, 2) for g in historical_gaps],
                avg_earnings_gap_pct=round(avg_gap, 2),
                max_earnings_gap_pct=round(max_gap, 2),
                implied_move_pct=round(implied_move_pct, 4) if implied_move_pct is not None else None,
                realized_vs_implied=round(realized_vs_implied, 2) if realized_vs_implied is not None else None,
                fomc_within_5d=fomc_within_5d,
                cpi_within_5d=cpi_within_5d,
                event_risk_score=round(score, 1),
            )

        except Exception as exc:
            logger.warning("Event risk fetch failed for %s: %s", symbol, exc)
            return None
