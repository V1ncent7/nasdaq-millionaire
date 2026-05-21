"""Market Regime Detection — determines macro market environment.

Analyzes SPY (broad market), VIX (volatility), and yield data to classify
the current market regime. This context is critical for calibrating signals:
a BUY in a bear market requires higher conviction than in a bull market.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import yfinance as yf

from .models import MacroData

logger = logging.getLogger(__name__)


@dataclass
class MarketRegime:
    """Current market regime assessment."""

    regime: str             # "BULL", "BEAR", "RANGING", "CORRECTION", "RECOVERY"
    regime_score: float     # -100 (deep bear) to +100 (strong bull)
    vix_level: str          # "LOW" (<15), "MODERATE" (15-25), "HIGH" (25-35), "EXTREME" (>35)
    vix_value: Optional[float] = None
    spy_trend: str = ""     # "UPTREND", "DOWNTREND", "SIDEWAYS"
    spy_above_200sma: bool = True
    spy_above_50sma: bool = True
    spy_50_above_200: bool = True   # Golden/death cross
    spy_change_1m: Optional[float] = None
    spy_change_3m: Optional[float] = None
    breadth_note: str = ""  # Market breadth observation
    yield_curve_note: str = ""

    def summary(self) -> str:
        parts = [
            f"Market Regime: {self.regime} (Score: {self.regime_score:+.0f}/100)",
            f"VIX: {self.vix_value or 'N/A'} ({self.vix_level})",
            f"SPY Trend: {self.spy_trend}",
            f"SPY vs 200-SMA: {'Above' if self.spy_above_200sma else 'Below'}, "
            f"vs 50-SMA: {'Above' if self.spy_above_50sma else 'Below'}",
            f"50/200 Cross: {'Golden' if self.spy_50_above_200 else 'Death'}",
        ]
        if self.spy_change_1m is not None:
            parts.append(f"SPY 1M: {self.spy_change_1m:+.1f}%, 3M: {self.spy_change_3m:+.1f}%")
        if self.breadth_note:
            parts.append(f"Breadth: {self.breadth_note}")
        if self.yield_curve_note:
            parts.append(f"Yield Curve: {self.yield_curve_note}")
        return "\n".join(parts)

    def summary_zh(self) -> str:
        regime_zh = {
            "BULL": "牛市", "BEAR": "熊市", "RANGING": "震荡市",
            "CORRECTION": "回调", "RECOVERY": "复苏",
        }
        vix_zh = {"LOW": "低", "MODERATE": "适中", "HIGH": "高", "EXTREME": "极高"}
        trend_zh = {"UPTREND": "上升趋势", "DOWNTREND": "下降趋势", "SIDEWAYS": "横盘"}
        parts = [
            f"市场状态: {regime_zh.get(self.regime, self.regime)} (得分: {self.regime_score:+.0f}/100)",
            f"VIX: {self.vix_value or 'N/A'} ({vix_zh.get(self.vix_level, self.vix_level)})",
            f"SPY趋势: {trend_zh.get(self.spy_trend, self.spy_trend)}",
            f"SPY {'站上' if self.spy_above_200sma else '跌破'} 200日均线, "
            f"{'站上' if self.spy_above_50sma else '跌破'} 50日均线",
        ]
        if self.spy_change_1m is not None:
            parts.append(f"SPY 近1月: {self.spy_change_1m:+.1f}%, 近3月: {self.spy_change_3m:+.1f}%")
        return "\n".join(parts)


def detect_market_regime(macro: Optional[MacroData] = None) -> MarketRegime:
    """Detect the current market regime using SPY, VIX, and macro data."""
    regime = MarketRegime(
        regime="RANGING", regime_score=0.0,
        vix_level="MODERATE", spy_trend="SIDEWAYS",
    )

    try:
        # Fetch SPY data (6 months for SMA calculations)
        spy = yf.Ticker("SPY")
        spy_hist = spy.history(period="6mo")

        if spy_hist.empty or len(spy_hist) < 50:
            logger.warning("Insufficient SPY data for regime detection")
            return regime

        close = spy_hist["Close"]
        current_spy = float(close.iloc[-1])

        # Moving averages
        sma_50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
        sma_200 = None
        try:
            spy_long = spy.history(period="1y")
            if len(spy_long) >= 200:
                sma_200 = float(spy_long["Close"].rolling(200).mean().iloc[-1])
        except Exception:
            pass

        # SPY trend signals
        if sma_50:
            regime.spy_above_50sma = current_spy > sma_50
        if sma_200:
            regime.spy_above_200sma = current_spy > sma_200
        if sma_50 and sma_200:
            regime.spy_50_above_200 = sma_50 > sma_200

        # Returns
        if len(close) >= 21:
            regime.spy_change_1m = round(
                (current_spy - float(close.iloc[-21])) / float(close.iloc[-21]) * 100, 2
            )
        if len(close) >= 63:
            regime.spy_change_3m = round(
                (current_spy - float(close.iloc[-63])) / float(close.iloc[-63]) * 100, 2
            )

        # SPY trend classification
        if regime.spy_above_200sma and regime.spy_above_50sma:
            regime.spy_trend = "UPTREND"
        elif not regime.spy_above_200sma and not regime.spy_above_50sma:
            regime.spy_trend = "DOWNTREND"
        else:
            regime.spy_trend = "SIDEWAYS"

    except Exception as e:
        logger.warning(f"SPY data fetch failed: {e}")

    # VIX level
    vix_val = None
    if macro and macro.vix:
        vix_val = macro.vix
    else:
        try:
            vix_ticker = yf.Ticker("^VIX")
            vix_info = vix_ticker.info
            vix_val = vix_info.get("regularMarketPrice") or vix_info.get("previousClose")
        except Exception:
            pass

    if vix_val:
        regime.vix_value = round(vix_val, 2)
        if vix_val < 15:
            regime.vix_level = "LOW"
        elif vix_val < 25:
            regime.vix_level = "MODERATE"
        elif vix_val < 35:
            regime.vix_level = "HIGH"
        else:
            regime.vix_level = "EXTREME"

    # Yield curve context
    if macro and macro.ten_year_yield and macro.fed_funds_rate:
        spread = macro.ten_year_yield - macro.fed_funds_rate
        if spread < -0.5:
            regime.yield_curve_note = f"Inverted ({spread:+.2f}%) — recession signal"
        elif spread < 0:
            regime.yield_curve_note = f"Flat/Slightly inverted ({spread:+.2f}%)"
        elif spread < 1.0:
            regime.yield_curve_note = f"Normal-flat ({spread:+.2f}%)"
        else:
            regime.yield_curve_note = f"Steep ({spread:+.2f}%) — growth favorable"

    # --- Compute regime score and classification ---
    score = 0.0

    # SPY trend contribution (biggest factor)
    if regime.spy_above_200sma:
        score += 25
    else:
        score -= 25

    if regime.spy_above_50sma:
        score += 15
    else:
        score -= 15

    if regime.spy_50_above_200:
        score += 10
    else:
        score -= 10

    # Short-term momentum
    if regime.spy_change_1m is not None:
        score += max(-20, min(20, regime.spy_change_1m * 2))

    if regime.spy_change_3m is not None:
        score += max(-15, min(15, regime.spy_change_3m * 1))

    # VIX contribution (inverse — high VIX = bearish)
    if regime.vix_level == "LOW":
        score += 10
    elif regime.vix_level == "MODERATE":
        score += 0
    elif regime.vix_level == "HIGH":
        score -= 15
    elif regime.vix_level == "EXTREME":
        score -= 25

    regime.regime_score = round(max(-100, min(100, score)), 1)

    # Classify regime
    if score >= 40:
        regime.regime = "BULL"
    elif score >= 15:
        regime.regime = "RECOVERY" if not regime.spy_50_above_200 else "BULL"
    elif score >= -15:
        regime.regime = "RANGING"
    elif score >= -40:
        regime.regime = "CORRECTION"
    else:
        regime.regime = "BEAR"

    logger.info(f"Market regime: {regime.regime} (score={regime.regime_score})")
    return regime
