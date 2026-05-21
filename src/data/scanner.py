"""Market scanner: batch-scan S&P500 for stocks matching filter criteria.

Filter taxonomy
───────────────
Momentum shifts  (weight 3): macd_bullish_cross, macd_bearish_cross
Trend reclaims   (weight 3-4): ma_reclaim_50, ma_reclaim_200
Breakouts        (weight 3): bb_breakout_up, bb_breakout_down
Volatility setup (weight 2): bb_squeeze
Exhaustion       (weight 4): volume_climax_bull, volume_climax_bear
Relative strength(weight 3): rs_outperform
Oversold/bought  (weight 2-3): rsi_oversold, rsi_oversold_extreme, rsi_overbought
Volume/price     (weight 1-2): volume_anomaly, top_gainer, top_loser,
                               near_52w_high, near_52w_low
"""

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
import ta as ta_lib

from .models import ScannerResult

logger = logging.getLogger(__name__)

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_SP500_CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sp500.json")
_SP500_CACHE_TTL_DAYS = 7  # refresh weekly

FALLBACK_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "BRK-B",
    "LLY", "AVGO", "JPM", "V", "UNH", "MA", "XOM", "JNJ", "PG", "HD",
    "COST", "ABBV", "MRK", "CRM", "AMD", "NFLX", "KO", "PEP", "TMO",
    "ADBE", "BAC", "WMT", "CSCO", "ACN", "LIN", "MCD", "ABT", "ORCL",
    "DHR", "TXN", "CMCSA", "NKE", "PM", "INTC", "INTU", "NEE", "QCOM",
    "UPS", "RTX", "AMAT", "LOW", "ISRG",
]

# Weight table: each tag → contribution to scan_score
FILTER_WEIGHTS: dict[str, float] = {
    # High-conviction momentum shifts
    "macd_bullish_cross":    3.0,
    "macd_bearish_cross":    3.0,
    # Trend reclaims (structural significance)
    "ma_reclaim_50":         3.0,
    "ma_reclaim_200":        4.0,
    "ma_break_50":           2.0,
    "ma_break_200":          3.0,
    # Breakouts from compression
    "bb_breakout_up":        3.0,
    "bb_breakout_down":      3.0,
    "bb_squeeze":            2.0,
    # Volume climax / exhaustion reversal
    "volume_climax_bull":    4.0,
    "volume_climax_bear":    4.0,
    # Relative strength vs SPY
    "rs_outperform":         3.0,
    "rs_underperform":       2.0,
    # Classic oversold/overbought
    "rsi_oversold_extreme":  3.0,
    "rsi_oversold":          2.0,
    "rsi_overbought":        2.0,
    # Basic price/volume filters
    "volume_anomaly":        2.0,
    "near_52w_high":         2.0,
    "near_52w_low":          2.0,
    "top_gainer":            1.0,
    "top_loser":             1.0,
    "trend_aligned_bull":    2.0,
    "trend_aligned_bear":    2.0,
}


class MarketScanner:

    def __init__(self, config: dict):
        self.config = config.get("scanner", {})
        self.top_n = self.config.get("top_n", 10)
        self.filters = self.config.get("filters", [
            "rsi_oversold", "volume_anomaly", "top_gainers", "near_52w_low",
        ])
        # Normalise legacy filter names used in config
        self._filter_set = set()
        for f in self.filters:
            if f == "top_gainers":
                self._filter_set.add("top_gainer")
            elif f == "top_losers":
                self._filter_set.add("top_loser")
            else:
                self._filter_set.add(f)

    def get_universe(self) -> list[str]:
        universe = self.config.get("universe", "sp500")
        if universe == "sp500":
            return self._get_sp500_universe()
        elif universe == "custom":
            return self.config.get("custom_tickers", FALLBACK_UNIVERSE)
        return FALLBACK_UNIVERSE

    def _get_sp500_universe(self) -> list[str]:
        """Return S&P 500 symbols, using a weekly-refreshed local cache.

        Cache path: data/sp500.json
        Eliminates runtime dependency on yfinance Screener or Wikipedia scraping
        for every scan run. Falls back to live fetch when cache is stale or missing.
        """
        cache_path = os.path.abspath(_SP500_CACHE_PATH)

        # Try cache first
        if os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    cached = json.load(f)
                fetched_at = datetime.fromisoformat(cached.get("fetched_at", "2000-01-01"))
                if datetime.utcnow() - fetched_at < timedelta(days=_SP500_CACHE_TTL_DAYS):
                    symbols = cached.get("symbols", [])
                    if len(symbols) >= 400:
                        logger.info(f"Universe from cache ({len(symbols)} stocks, age={(datetime.utcnow()-fetched_at).days}d)")
                        return symbols
                    logger.info("Cache has too few symbols — refreshing")
            except Exception:
                logger.warning("Failed to read sp500.json cache — will refresh")

        # Cache miss or stale — fetch and store
        symbols = self._fetch_sp500_live()
        if symbols:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump({"fetched_at": datetime.utcnow().isoformat(), "symbols": symbols}, f)
            logger.info(f"Cached {len(symbols)} S&P 500 symbols to {cache_path}")
        return symbols or FALLBACK_UNIVERSE

    def _fetch_sp500_live(self) -> list[str]:
        """Fetch live S&P 500 list. Tries Wikipedia first, then screener."""
        # Level 1: Wikipedia (true S&P 500 constituents)
        try:
            table = pd.read_html(SP500_URL)[0]
            symbols = table["Symbol"].str.replace(".", "-", regex=False).tolist()
            if len(symbols) >= 400:
                logger.info(f"Universe via Wikipedia: {len(symbols)} stocks")
                return symbols
        except Exception:
            logger.warning("Wikipedia S&P 500 fetch failed")

        # Level 2: yfinance Screener
        symbols = self._get_universe_via_screener()
        if symbols and len(symbols) >= 50:
            return symbols

        logger.warning("All live universe fetches failed — using hardcoded fallback")
        return FALLBACK_UNIVERSE

    def _get_universe_via_screener(self) -> list[str]:
        """Fetch S&P 500-equivalent universe using yfinance Screener."""
        try:
            from yfinance import Screener

            screener = Screener()
            # Use most_actives as a broad starting point, then filter by market cap
            # yfinance predefined screens return up to 250 results
            result = screener.get_screener("most_actives", count=250)
            if result and "quotes" in result:
                symbols = [q["symbol"] for q in result["quotes"] if "symbol" in q]
                if symbols:
                    logger.info(f"Universe via yfinance Screener: {len(symbols)} stocks")
                    return symbols
        except ImportError:
            logger.debug("yfinance Screener not available in this version")
        except Exception as e:
            logger.debug(f"yfinance Screener failed: {e}")
        return []

    def scan(self) -> list[ScannerResult]:
        universe = self.get_universe()
        logger.info(f"Scanning {len(universe)} stocks with filters: {self._filter_set}...")

        # Download all tickers + SPY in one batch request
        tickers_to_fetch = list(set(universe + ["SPY"]))
        try:
            data = yf.download(
                tickers_to_fetch, period="6mo",
                group_by="ticker", threads=True, progress=False,
            )
        except Exception as e:
            logger.error(f"Batch download failed: {e}")
            return []

        # Pre-compute SPY reference metrics for relative-strength filter
        spy_return_1m = self._compute_spy_return(data)

        candidates: list[ScannerResult] = []
        for symbol in universe:
            try:
                df = data[symbol].dropna() if len(universe) > 1 else data.dropna()
                if df.empty or len(df) < 30:
                    continue
                result = self._analyze_ticker(symbol, df, spy_return_1m)
                if result and result.filter_tags:
                    candidates.append(result)
            except Exception:
                continue

        # Sort by scan_score descending, then by absolute price change as tiebreaker
        candidates.sort(key=lambda x: (-x.scan_score, -abs(x.change_pct)))
        logger.info(f"Scanner found {len(candidates)} candidates, returning top {self.top_n}")
        return candidates[:self.top_n]

    # ──────────────────────────────────────────────────────────────
    # SPY reference
    # ──────────────────────────────────────────────────────────────

    def _compute_spy_return(self, data) -> float:
        """Return SPY 1-month price return (fraction). Returns 0.0 on failure."""
        try:
            spy_df = data["SPY"].dropna()
            if len(spy_df) < 21:
                return 0.0
            spy_close = spy_df["Close"]
            return float((spy_close.iloc[-1] - spy_close.iloc[-21]) / spy_close.iloc[-21])
        except Exception:
            return 0.0

    # ──────────────────────────────────────────────────────────────
    # Per-ticker analysis
    # ──────────────────────────────────────────────────────────────

    def _analyze_ticker(
        self, symbol: str, df: pd.DataFrame, spy_return_1m: float
    ) -> Optional[ScannerResult]:
        close  = df["Close"].astype(float)
        high   = df["High"].astype(float)
        low    = df["Low"].astype(float)
        volume = df["Volume"].astype(float)
        open_  = df["Open"].astype(float)

        if len(close) < 30:
            return None

        current_price = float(close.iloc[-1])
        prev_close    = float(close.iloc[-2])
        change_pct    = (current_price - prev_close) / prev_close * 100

        avg_vol_20    = float(volume.tail(20).mean())
        current_vol   = float(volume.iloc[-1])
        volume_ratio  = current_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0

        # ── Pre-compute indicators ──────────────────────────────
        rsi_series = self._rsi(close)
        rsi_val    = float(rsi_series.iloc[-1]) if not rsi_series.empty else None

        macd_line, macd_signal = self._macd(close)

        bb_upper, bb_lower, bb_mid = self._bollinger(close)

        sma50  = close.rolling(50).mean()
        sma200 = close.rolling(200).mean() if len(close) >= 200 else pd.Series([np.nan] * len(close), index=close.index)

        tags: list[str] = []

        # ── 1. MACD crossover (last 3 bars) ─────────────────────
        if self._active("macd_bullish_cross") and len(macd_line) >= 4:
            cross = self._bullish_cross(macd_line, macd_signal, lookback=3)
            if cross:
                tags.append("macd_bullish_cross")
        if self._active("macd_bearish_cross") and len(macd_line) >= 4:
            cross = self._bearish_cross(macd_line, macd_signal, lookback=3)
            if cross:
                tags.append("macd_bearish_cross")

        # ── 2. MA reclaim / break (last 3 bars) ─────────────────
        if not sma50.isna().iloc[-1]:
            if self._active("ma_reclaim_50") and self._bullish_cross(close, sma50, lookback=3):
                tags.append("ma_reclaim_50")
            if self._active("ma_break_50") and self._bearish_cross(close, sma50, lookback=3):
                tags.append("ma_break_50")

        if not sma200.isna().iloc[-1]:
            if self._active("ma_reclaim_200") and self._bullish_cross(close, sma200, lookback=3):
                tags.append("ma_reclaim_200")
            if self._active("ma_break_200") and self._bearish_cross(close, sma200, lookback=3):
                tags.append("ma_break_200")

        # ── 3. Bollinger Band breakout / squeeze ─────────────────
        if bb_upper is not None:
            if self._active("bb_breakout_up") and current_price > float(bb_upper.iloc[-1]):
                tags.append("bb_breakout_up")
            if self._active("bb_breakout_down") and current_price < float(bb_lower.iloc[-1]):
                tags.append("bb_breakout_down")
            if self._active("bb_squeeze"):
                bb_width_now = float((bb_upper - bb_lower).iloc[-1])
                bb_width_hist = (bb_upper - bb_lower).tail(90)
                pct20 = float(bb_width_hist.quantile(0.20))
                if bb_width_now <= pct20:
                    tags.append("bb_squeeze")

        # ── 4. Volume climax reversal ────────────────────────────
        vol_90th = float(volume.tail(90).quantile(0.90))
        if current_vol >= vol_90th:
            day_range = float(high.iloc[-1]) - float(low.iloc[-1])
            if day_range > 0:
                close_position = (current_price - float(low.iloc[-1])) / day_range
                # Bullish climax: high-volume day, price closed in upper 25% of range
                if self._active("volume_climax_bull") and close_position >= 0.75:
                    tags.append("volume_climax_bull")
                # Bearish climax: high-volume day, price closed in lower 25% of range
                if self._active("volume_climax_bear") and close_position <= 0.25:
                    tags.append("volume_climax_bear")

        # ── 5. Relative strength vs SPY (1-month) ────────────────
        if len(close) >= 21:
            stock_return_1m = (float(close.iloc[-1]) - float(close.iloc[-21])) / float(close.iloc[-21])
            if self._active("rs_outperform") and stock_return_1m > spy_return_1m + 0.05:
                tags.append("rs_outperform")
            if self._active("rs_underperform") and stock_return_1m < spy_return_1m - 0.05:
                tags.append("rs_underperform")

        # ── 6. RSI levels ────────────────────────────────────────
        if rsi_val is not None:
            if self._active("rsi_oversold_extreme") and rsi_val < 20:
                tags.append("rsi_oversold_extreme")
            elif self._active("rsi_oversold") and rsi_val < 30:
                tags.append("rsi_oversold")
            if self._active("rsi_overbought") and rsi_val > 70:
                tags.append("rsi_overbought")

        # ── 7. Volume anomaly ─────────────────────────────────────
        if self._active("volume_anomaly") and volume_ratio > 2.0:
            tags.append("volume_anomaly")

        # ── 8. 52-week high / low ─────────────────────────────────
        high_52w = float(close.tail(252).max()) if len(close) >= 252 else float(close.max())
        low_52w  = float(close.tail(252).min()) if len(close) >= 252 else float(close.min())
        if self._active("near_52w_high") and current_price >= high_52w * 0.95:
            tags.append("near_52w_high")
        if self._active("near_52w_low") and current_price <= low_52w * 1.05:
            tags.append("near_52w_low")

        # ── 9. Top gainers / losers ───────────────────────────────
        if self._active("top_gainer") and change_pct > 3.0:
            tags.append("top_gainer")
        if self._active("top_loser") and change_pct < -3.0:
            tags.append("top_loser")

        # ── 10. Trend alignment (SMA20 > SMA50 = bullish structure) ──
        if not sma50.isna().iloc[-1] and len(close) >= 50:
            sma20 = close.rolling(20).mean()
            if not sma20.isna().iloc[-1]:
                sma20_val = float(sma20.iloc[-1])
                sma50_val = float(sma50.iloc[-1])
                # Price above both MAs AND MAs are stacked bullish = strong trend
                if (current_price > sma20_val > sma50_val and
                    self._active("trend_aligned_bull")):
                    tags.append("trend_aligned_bull")
                # Price below both MAs AND MAs are stacked bearish
                elif (current_price < sma20_val < sma50_val and
                      self._active("trend_aligned_bear")):
                    tags.append("trend_aligned_bear")

        if not tags:
            return None

        scan_score = sum(FILTER_WEIGHTS.get(t, 1.0) for t in tags)
        scan_score += self._compute_confirmation_bonus(tags)
        scan_score += self._compute_coherence_penalty(tags)
        scan_score = max(0.0, scan_score)  # Floor at 0

        return ScannerResult(
            symbol=symbol,
            current_price=round(current_price, 2),
            change_pct=round(change_pct, 2),
            volume_ratio=round(volume_ratio, 2),
            rsi_14=round(rsi_val, 2) if rsi_val is not None else None,
            filter_tags=tags,
            scan_score=round(scan_score, 1),
        )

    # ──────────────────────────────────────────────────────────────
    # Indicator helpers
    # ──────────────────────────────────────────────────────────────

    def _compute_confirmation_bonus(self, tags: list[str]) -> float:
        """Bonus when multiple independent signal types confirm each other."""
        bonus = 0.0

        # Define signal groups (signals within a group are similar, across groups are independent)
        bullish_momentum = {"macd_bullish_cross", "rsi_oversold", "rsi_oversold_extreme"}
        bullish_trend = {"ma_reclaim_50", "ma_reclaim_200", "near_52w_high"}
        bullish_volume = {"volume_climax_bull", "volume_anomaly"}
        bullish_breakout = {"bb_breakout_up", "bb_squeeze"}
        bullish_relative = {"rs_outperform", "top_gainer"}

        bearish_momentum = {"macd_bearish_cross", "rsi_overbought"}
        bearish_trend = {"ma_break_50", "ma_break_200", "near_52w_low"}
        bearish_volume = {"volume_climax_bear"}
        bearish_breakout = {"bb_breakout_down"}
        bearish_relative = {"rs_underperform", "top_loser"}

        tag_set = set(tags)

        # Count how many independent bullish/bearish groups are present
        bull_groups = sum(1 for g in [bullish_momentum, bullish_trend, bullish_volume, bullish_breakout, bullish_relative]
                        if g & tag_set)
        bear_groups = sum(1 for g in [bearish_momentum, bearish_trend, bearish_volume, bearish_breakout, bearish_relative]
                        if g & tag_set)

        # Multi-group confirmation bonus: 2 groups = +2, 3+ groups = +5
        for count in [bull_groups, bear_groups]:
            if count >= 3:
                bonus += 5.0
            elif count >= 2:
                bonus += 2.0

        return bonus

    def _compute_coherence_penalty(self, tags: list[str]) -> float:
        """Penalty when bullish and bearish signals contradict each other."""
        tag_set = set(tags)

        bullish_tags = {"macd_bullish_cross", "ma_reclaim_50", "ma_reclaim_200", "bb_breakout_up",
                        "volume_climax_bull", "rs_outperform", "rsi_oversold", "rsi_oversold_extreme",
                        "near_52w_high", "top_gainer", "bb_squeeze"}
        bearish_tags = {"macd_bearish_cross", "ma_break_50", "ma_break_200", "bb_breakout_down",
                        "volume_climax_bear", "rs_underperform", "rsi_overbought", "near_52w_low", "top_loser"}

        has_bullish = bool(tag_set & bullish_tags)
        has_bearish = bool(tag_set & bearish_tags)

        if has_bullish and has_bearish:
            # Contradictory signals — reduce score
            return -3.0

        return 0.0

    def _active(self, name: str) -> bool:
        """Return True if this filter is in the active filter set."""
        return name in self._filter_set

    @staticmethod
    def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
        try:
            return ta_lib.momentum.RSIIndicator(close, window=window).rsi().dropna()
        except Exception:
            return pd.Series(dtype=float)

    @staticmethod
    def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
        try:
            ind = ta_lib.trend.MACD(close, window_fast=fast, window_slow=slow, window_sign=signal)
            return ind.macd(), ind.macd_signal()
        except Exception:
            return pd.Series(dtype=float), pd.Series(dtype=float)

    @staticmethod
    def _bollinger(close: pd.Series, window: int = 20, std: float = 2.0):
        try:
            ind = ta_lib.volatility.BollingerBands(close, window=window, window_dev=std)
            return ind.bollinger_hband(), ind.bollinger_lband(), ind.bollinger_mavg()
        except Exception:
            return None, None, None

    @staticmethod
    def _bullish_cross(series_a: pd.Series, series_b: pd.Series, lookback: int = 3) -> bool:
        """True if series_a crossed ABOVE series_b within the last `lookback` bars."""
        try:
            a = series_a.dropna()
            b = series_b.reindex(a.index).dropna()
            common = a.index.intersection(b.index)
            if len(common) < lookback + 1:
                return False
            a, b = a.loc[common].iloc[-(lookback + 1):], b.loc[common].iloc[-(lookback + 1):]
            for i in range(1, lookback + 1):
                if a.iloc[i - 1] <= b.iloc[i - 1] and a.iloc[i] > b.iloc[i]:
                    return True
            return False
        except Exception:
            return False

    @staticmethod
    def _bearish_cross(series_a: pd.Series, series_b: pd.Series, lookback: int = 3) -> bool:
        """True if series_a crossed BELOW series_b within the last `lookback` bars."""
        try:
            a = series_a.dropna()
            b = series_b.reindex(a.index).dropna()
            common = a.index.intersection(b.index)
            if len(common) < lookback + 1:
                return False
            a, b = a.loc[common].iloc[-(lookback + 1):], b.loc[common].iloc[-(lookback + 1):]
            for i in range(1, lookback + 1):
                if a.iloc[i - 1] >= b.iloc[i - 1] and a.iloc[i] < b.iloc[i]:
                    return True
            return False
        except Exception:
            return False
