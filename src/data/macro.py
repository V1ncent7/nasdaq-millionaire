"""FRED macroeconomic data fetcher + Macro Context (RAG) layer.

Two public surfaces:

  - `MacroDataFetcher.fetch_macro_data() -> MacroData`
        Legacy fetcher used by `src/pipeline.py`, `src/ml/predictor.py`,
        `src/data/regime.py`. Signature and return shape are preserved.

  - `MacroDataFetcher.fetch_macro_context() -> MacroContext`
        New RAG-oriented fetcher: current value + 30-day trend for VIX,
        DGS10, DGS2, plus the 10Y2Y spread; and up to five macro headlines.
        Robust to missing API keys — returns a MacroContext with whatever
        fields were retrievable and `data_quality` reflecting coverage.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import requests

from .models import MacroContext, MacroData, MacroHeadline, MacroSeries

logger = logging.getLogger(__name__)

SERIES = {
    "fed_funds_rate": "FEDFUNDS",
    "cpi_yoy": "CPIAUCSL",
    "unemployment": "UNRATE",
    "gdp_growth": "A191RL1Q225SBEA",
    "ten_year_yield": "GS10",
    "vix": "VIXCLS",
}

_TREND_FLAT_THRESHOLD_PCT = 0.01  # <1% change counts as "flat"
_YF_LOOKBACK_DAYS = 60             # enough to always contain ≥30 trading days
_FRED_LOOKBACK_DAYS = 90
_NEWS_TIMEOUT_SEC = 5


class MacroDataFetcher:

    def __init__(self):
        self.client = None
        api_key = os.getenv("FRED_API_KEY")
        if api_key:
            try:
                from fredapi import Fred
                self.client = Fred(api_key=api_key)
            except ImportError:
                logger.warning("fredapi not installed, macro data disabled")
        else:
            logger.info("FRED_API_KEY not set, macro data disabled")

    # ------------------------------------------------------------------
    # Legacy API (unchanged behaviour)
    # ------------------------------------------------------------------

    def fetch_macro_data(self) -> MacroData:
        if not self.client:
            return MacroData()

        data = {}
        start = datetime.now() - timedelta(days=120)

        for field, series_id in SERIES.items():
            try:
                series = self.client.get_series(series_id, observation_start=start)
                if series is not None and not series.empty:
                    val = series.dropna().iloc[-1]
                    data[field] = round(float(val), 2)
            except Exception as e:
                logger.warning(f"Failed to fetch {field} ({series_id}): {e}")

        # CPI needs YoY% calculation
        if "cpi_yoy" in data:
            try:
                cpi_series = self.client.get_series("CPIAUCSL", observation_start=datetime.now() - timedelta(days=400))
                cpi_clean = cpi_series.dropna()
                if len(cpi_clean) >= 13:
                    current = float(cpi_clean.iloc[-1])
                    year_ago = float(cpi_clean.iloc[-13])
                    data["cpi_yoy"] = round((current - year_ago) / year_ago * 100, 2)
            except Exception:
                pass

        logger.info(f"Macro data: Fed={data.get('fed_funds_rate')}%, VIX={data.get('vix')}")
        return MacroData(**data)

    # ------------------------------------------------------------------
    # New API — RAG-oriented context with 30-day trends + headlines
    # ------------------------------------------------------------------

    def fetch_macro_context(self) -> MacroContext:
        """Return a `MacroContext` with VIX, DGS10, DGS2, 10Y2Y, and headlines.

        Every sub-fetch is wrapped in try/except — a failure in one indicator
        never aborts the others. Result always has a non-None `stress_level`
        and `data_quality` field so the caller can reason about coverage.
        """
        vix = self._fetch_vix()
        dgs10 = self._fetch_dgs10()
        dgs2 = self._fetch_dgs2()
        spread = self._compute_spread_10y2y(dgs10, dgs2)
        headlines = self._fetch_headlines(limit=5)

        stress_level, stress_reasons = self._classify_stress(vix, spread)
        data_quality = self._classify_quality([vix, dgs10, dgs2, spread])

        ctx = MacroContext(
            vix=vix,
            dgs10=dgs10,
            dgs2=dgs2,
            spread_10y2y=spread,
            headlines=headlines,
            stress_level=stress_level,
            stress_reasons=stress_reasons,
            data_quality=data_quality,
        )
        logger.info(
            "MacroContext: VIX=%s, DGS10=%s, 10Y2Y=%s, stress=%s, headlines=%d, quality=%s",
            _fmt(vix), _fmt(dgs10), _fmt(spread), stress_level, len(headlines), data_quality,
        )
        return ctx

    # ------------------------------------------------------------------
    # Indicator fetchers
    # ------------------------------------------------------------------

    def _fetch_vix(self) -> Optional[MacroSeries]:
        """VIX — prefer yfinance `^VIX` (no key needed), fallback to FRED VIXCLS."""
        yf_series = _fetch_yfinance_series("^VIX")
        if yf_series is not None:
            return _build_series("VIX", yf_series, source="yfinance")

        if self.client is not None:
            fred_vals = _fetch_fred_series(self.client, "VIXCLS")
            if fred_vals is not None:
                return _build_series("VIX", fred_vals, source="fred")
        return None

    def _fetch_dgs10(self) -> Optional[MacroSeries]:
        """10-Year yield — prefer yfinance `^TNX`, fallback to FRED DGS10.

        yfinance returns `^TNX` as the yield in percent directly (e.g. 4.27),
        so no rescaling is needed.
        """
        yf_series = _fetch_yfinance_series("^TNX")
        if yf_series is not None:
            return _build_series("DGS10", yf_series, source="yfinance")

        if self.client is not None:
            fred_vals = _fetch_fred_series(self.client, "DGS10")
            if fred_vals is not None:
                return _build_series("DGS10", fred_vals, source="fred")
        return None

    def _fetch_dgs2(self) -> Optional[MacroSeries]:
        """2-Year yield — no free yfinance proxy; FRED DGS2 only."""
        if self.client is not None:
            fred_vals = _fetch_fred_series(self.client, "DGS2")
            if fred_vals is not None:
                return _build_series("DGS2", fred_vals, source="fred")
        return None

    def _compute_spread_10y2y(
        self,
        dgs10: Optional[MacroSeries],
        dgs2: Optional[MacroSeries],
    ) -> Optional[MacroSeries]:
        """Derive 10Y-2Y from DGS10 and DGS2; fallback to FRED T10Y2Y series."""
        if (
            dgs10 is not None and dgs2 is not None
            and dgs10.current is not None and dgs2.current is not None
        ):
            current = round(dgs10.current - dgs2.current, 3)
            prior = None
            if dgs10.prior_30d is not None and dgs2.prior_30d is not None:
                prior = round(dgs10.prior_30d - dgs2.prior_30d, 3)
            return _series_from_points("10Y2Y_SPREAD", current, prior, source="derived")

        if self.client is not None:
            fred_vals = _fetch_fred_series(self.client, "T10Y2Y")
            if fred_vals is not None:
                return _build_series("10Y2Y_SPREAD", fred_vals, source="fred")
        return None

    # ------------------------------------------------------------------
    # Headlines — NewsAPI first, FMP second, empty list otherwise
    # ------------------------------------------------------------------

    def _fetch_headlines(self, limit: int = 5) -> list[MacroHeadline]:
        news_api_key = os.getenv("NEWS_API_KEY")
        if news_api_key:
            try:
                return _newsapi_top_business(news_api_key, limit)
            except Exception as e:
                logger.warning("NewsAPI fetch failed: %s", e)

        fmp_key = os.getenv("FMP_API_KEY")
        if fmp_key:
            try:
                return _fmp_general_news(fmp_key, limit)
            except Exception as e:
                logger.warning("FMP news fetch failed: %s", e)

        logger.info(
            "NEWS_API_KEY / FMP_API_KEY not set — returning empty headline list",
        )
        return []

    # ------------------------------------------------------------------
    # Stress classifier + data-quality classifier
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_stress(
        vix: Optional[MacroSeries],
        spread: Optional[MacroSeries],
    ) -> tuple[str, list[str]]:
        reasons: list[str] = []
        level = "NORMAL"

        vix_val = vix.current if vix else None
        if vix_val is not None:
            if vix_val >= 30:
                level = "HIGH"
                reasons.append(f"VIX {vix_val:.1f} ≥ 30 (panic territory)")
            elif vix_val >= 20:
                level = "ELEVATED" if level == "NORMAL" else level
                reasons.append(f"VIX {vix_val:.1f} ≥ 20 (elevated fear)")

        spread_val = spread.current if spread else None
        if spread_val is not None and spread_val < 0:
            level = "HIGH" if abs(spread_val) >= 0.5 else ("ELEVATED" if level == "NORMAL" else level)
            reasons.append(
                f"10Y2Y spread {spread_val:+.2f}pp — curve inverted",
            )

        if vix and vix.trend == "rising" and (vix_val or 0) >= 18:
            reasons.append("VIX trending higher over 30d")

        return level, reasons

    @staticmethod
    def _classify_quality(series: list[Optional[MacroSeries]]) -> str:
        populated = sum(1 for s in series if s is not None and s.current is not None)
        if populated == 0:
            return "empty"
        if populated >= len(series):
            return "full"
        return "partial"


# ----------------------------------------------------------------------
# Module-level helpers (pure functions — easier to unit-test in isolation)
# ----------------------------------------------------------------------

def _fetch_yfinance_series(ticker: str) -> Optional[list[float]]:
    """Return the last ~40 daily closes for `ticker`, or None on any failure."""
    try:
        import yfinance as yf
    except ImportError:
        return None

    try:
        t = yf.Ticker(ticker)
        hist = t.history(period=f"{_YF_LOOKBACK_DAYS}d", auto_adjust=False)
        if hist is None or hist.empty or "Close" not in hist.columns:
            return None
        closes = hist["Close"].dropna().tolist()
        return [float(c) for c in closes] or None
    except Exception as e:
        logger.debug("yfinance fetch failed for %s: %s", ticker, e)
        return None


def _fetch_fred_series(client, series_id: str) -> Optional[list[float]]:
    try:
        start = datetime.now() - timedelta(days=_FRED_LOOKBACK_DAYS)
        s = client.get_series(series_id, observation_start=start)
        if s is None or s.empty:
            return None
        clean = s.dropna()
        return [float(v) for v in clean.tolist()] or None
    except Exception as e:
        logger.debug("FRED fetch failed for %s: %s", series_id, e)
        return None


def _build_series(name: str, values: list[float], source: str) -> MacroSeries:
    """Build a MacroSeries from a list of (oldest → newest) close values."""
    if not values:
        return MacroSeries(name=name, source=source)

    current = round(float(values[-1]), 3)
    # ~30 trading days = 21 bars; fall back to "oldest available" when short.
    idx_prior = -22 if len(values) >= 22 else 0
    prior_raw = float(values[idx_prior])
    prior = round(prior_raw, 3)

    return _series_from_points(name, current, prior, source=source)


def _series_from_points(
    name: str,
    current: Optional[float],
    prior: Optional[float],
    source: str,
) -> MacroSeries:
    if current is None or prior is None:
        return MacroSeries(name=name, current=current, prior_30d=prior, source=source)

    change_abs = round(current - prior, 3)
    denom = abs(prior) if prior != 0 else None
    change_pct = round(change_abs / denom, 4) if denom else None
    trend = _classify_trend(change_pct)

    return MacroSeries(
        name=name,
        current=current,
        prior_30d=prior,
        change_30d_abs=change_abs,
        change_30d_pct=change_pct,
        trend=trend,
        source=source,
    )


def _classify_trend(change_pct: Optional[float]) -> Optional[str]:
    if change_pct is None:
        return None
    if change_pct > _TREND_FLAT_THRESHOLD_PCT:
        return "rising"
    if change_pct < -_TREND_FLAT_THRESHOLD_PCT:
        return "falling"
    return "flat"


def _fmt(s: Optional[MacroSeries]) -> str:
    if s is None or s.current is None:
        return "n/a"
    return f"{s.current:.2f}"


# ----------------------------------------------------------------------
# Headline providers
# ----------------------------------------------------------------------

def _newsapi_top_business(api_key: str, limit: int) -> list[MacroHeadline]:
    """NewsAPI `top-headlines` in business category, US."""
    url = "https://newsapi.org/v2/top-headlines"
    params = {
        "country": "us",
        "category": "business",
        "pageSize": limit,
        "apiKey": api_key,
    }
    resp = requests.get(url, params=params, timeout=_NEWS_TIMEOUT_SEC)
    resp.raise_for_status()
    payload = resp.json()
    out: list[MacroHeadline] = []
    for art in (payload.get("articles") or [])[:limit]:
        out.append(
            MacroHeadline(
                title=(art.get("title") or "").strip(),
                source=(art.get("source") or {}).get("name"),
                published_at=art.get("publishedAt"),
                url=art.get("url"),
                summary=art.get("description"),
            )
        )
    return [h for h in out if h.title]


def _fmp_general_news(api_key: str, limit: int) -> list[MacroHeadline]:
    """Financial Modeling Prep `general_news` endpoint."""
    url = "https://financialmodelingprep.com/api/v4/general_news"
    params = {"page": 0, "apikey": api_key}
    resp = requests.get(url, params=params, timeout=_NEWS_TIMEOUT_SEC)
    resp.raise_for_status()
    payload = resp.json() or []
    out: list[MacroHeadline] = []
    for art in payload[:limit]:
        out.append(
            MacroHeadline(
                title=(art.get("title") or "").strip(),
                source=art.get("site") or art.get("publisher"),
                published_at=art.get("publishedDate"),
                url=art.get("url"),
                summary=art.get("text"),
            )
        )
    return [h for h in out if h.title]
