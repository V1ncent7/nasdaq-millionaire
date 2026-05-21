"""Technical indicator computation — expands from 13 to 25+ indicators.

Tier 2 additions: ATR, Stochastic RSI, OBV (+ trend), MFI, VWAP, Keltner
Channels, RSI divergence, MACD divergence.
All computations use the `ta` library already in requirements.txt.
"""

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd
import ta as ta_lib

from .models import TechnicalIndicators

logger = logging.getLogger(__name__)


def _safe(val) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else round(f, 4)
    except (TypeError, ValueError):
        return None


def _detect_rsi_divergence(
    close: pd.Series, rsi: pd.Series, lookback: int = 20,
) -> Optional[str]:
    """Detect bullish or bearish RSI divergence over the last `lookback` bars.

    Bullish divergence: price makes a lower low but RSI makes a higher low.
    Bearish divergence: price makes a higher high but RSI makes a lower high.
    Returns "bullish", "bearish", or None.
    """
    try:
        if len(close) < lookback or len(rsi) < lookback:
            return None
        c = close.dropna().tail(lookback).values
        r = rsi.dropna().tail(lookback).values
        if len(c) < 4 or len(r) < 4:
            return None

        # Split into two halves — compare second half vs first half
        mid = len(c) // 2
        c1, c2 = c[:mid], c[mid:]
        r1, r2 = r[:mid], r[mid:]

        price_low1, price_low2 = float(np.min(c1)), float(np.min(c2))
        price_high1, price_high2 = float(np.max(c1)), float(np.max(c2))
        rsi_low1, rsi_low2 = float(np.min(r1)), float(np.min(r2))
        rsi_high1, rsi_high2 = float(np.max(r1)), float(np.max(r2))

        # Bullish: price lower low + RSI higher low
        if price_low2 < price_low1 * 0.995 and rsi_low2 > rsi_low1 + 2:
            return "bullish"
        # Bearish: price higher high + RSI lower high
        if price_high2 > price_high1 * 1.005 and rsi_high2 < rsi_high1 - 2:
            return "bearish"
        return None
    except Exception:
        return None


def _detect_macd_divergence(
    close: pd.Series, macd_hist: pd.Series, lookback: int = 20,
) -> Optional[str]:
    """Detect bullish or bearish MACD histogram divergence."""
    try:
        if len(close) < lookback or len(macd_hist) < lookback:
            return None
        c = close.dropna().tail(lookback).values
        m = macd_hist.dropna().tail(lookback).values
        if len(c) < 4 or len(m) < 4:
            return None

        mid = len(c) // 2
        c1, c2 = c[:mid], c[mid:]
        m1, m2 = m[:mid], m[mid:]

        price_low1, price_low2 = float(np.min(c1)), float(np.min(c2))
        price_high1, price_high2 = float(np.max(c1)), float(np.max(c2))
        macd_low1, macd_low2 = float(np.min(m1)), float(np.min(m2))
        macd_high1, macd_high2 = float(np.max(m1)), float(np.max(m2))

        if price_low2 < price_low1 * 0.995 and macd_low2 > macd_low1 + 0.01:
            return "bullish"
        if price_high2 > price_high1 * 1.005 and macd_high2 < macd_high1 - 0.01:
            return "bearish"
        return None
    except Exception:
        return None


def _compute_obv_trend(obv_series: pd.Series, lookback: int = 10) -> Optional[str]:
    """Determine OBV trend over the last `lookback` bars."""
    try:
        obv_tail = obv_series.dropna().tail(lookback)
        if len(obv_tail) < 4:
            return None
        first_half = float(obv_tail.iloc[:len(obv_tail) // 2].mean())
        second_half = float(obv_tail.iloc[len(obv_tail) // 2:].mean())
        if first_half == 0:
            return "flat"
        pct = (second_half - first_half) / abs(first_half) * 100
        if pct > 2:
            return "rising"
        if pct < -2:
            return "falling"
        return "flat"
    except Exception:
        return None


class TechnicalDataFetcher:

    def compute_indicators(
        self,
        symbol: str,
        history_df: pd.DataFrame,
        rsi_length: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_length: int = 20,
        bb_std: float = 2.0,
        sma_short: int = 20,
        sma_long: int = 50,
        ema_short: int = 12,
        ema_long: int = 26,
    ) -> TechnicalIndicators:
        df = history_df.copy()

        if df.empty:
            raise ValueError(f"Empty history DataFrame for {symbol}")

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        # ── Existing indicators ────────────────────────────────────────────
        rsi_indicator = ta_lib.momentum.RSIIndicator(close, window=rsi_length)
        rsi = rsi_indicator.rsi()

        macd_indicator = ta_lib.trend.MACD(
            close, window_slow=macd_slow, window_fast=macd_fast, window_sign=macd_signal,
        )
        macd_line = macd_indicator.macd()
        macd_sig = macd_indicator.macd_signal()
        macd_hist = macd_indicator.macd_diff()

        bb_indicator = ta_lib.volatility.BollingerBands(close, window=bb_length, window_dev=bb_std)
        bb_upper = bb_indicator.bollinger_hband()
        bb_middle = bb_indicator.bollinger_mavg()
        bb_lower = bb_indicator.bollinger_lband()

        sma_s = ta_lib.trend.SMAIndicator(close, window=sma_short).sma_indicator()
        sma_l = ta_lib.trend.SMAIndicator(close, window=sma_long).sma_indicator()
        ema_s = ta_lib.trend.EMAIndicator(close, window=ema_short).ema_indicator()
        ema_l = ta_lib.trend.EMAIndicator(close, window=ema_long).ema_indicator()

        # ── Tier 2: New indicators ─────────────────────────────────────────

        # ATR (14) — volatility in price units and as % of price
        atr_series = None
        atr_14_val = None
        atr_pct_val = None
        try:
            atr_ind = ta_lib.volatility.AverageTrueRange(high, low, close, window=14)
            atr_series = atr_ind.average_true_range()
            atr_14_val = _safe(atr_series.iloc[-1])
            if atr_14_val and float(close.iloc[-1]) > 0:
                atr_pct_val = round(atr_14_val / float(close.iloc[-1]) * 100, 4)
        except Exception as e:
            logger.debug(f"ATR failed for {symbol}: {e}")

        # Stochastic RSI (smooth1=3, smooth2=3)
        stoch_k_val = None
        stoch_d_val = None
        try:
            stoch_rsi = ta_lib.momentum.StochRSIIndicator(
                close, window=rsi_length, smooth1=3, smooth2=3,
            )
            stoch_k_val = _safe(stoch_rsi.stochrsi_k().iloc[-1])
            stoch_d_val = _safe(stoch_rsi.stochrsi_d().iloc[-1])
            # Scale to 0-100 if returned as 0-1
            if stoch_k_val is not None and stoch_k_val <= 1.0:
                stoch_k_val = round(stoch_k_val * 100, 4)
            if stoch_d_val is not None and stoch_d_val <= 1.0:
                stoch_d_val = round(stoch_d_val * 100, 4)
        except Exception as e:
            logger.debug(f"StochRSI failed for {symbol}: {e}")

        # OBV + trend
        obv_val = None
        obv_trend_val = None
        try:
            obv_series = ta_lib.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
            obv_val = _safe(obv_series.iloc[-1])
            obv_trend_val = _compute_obv_trend(obv_series)
        except Exception as e:
            logger.debug(f"OBV failed for {symbol}: {e}")

        # MFI (14)
        mfi_val = None
        try:
            mfi_ind = ta_lib.volume.MFIIndicator(high, low, close, volume, window=14)
            mfi_val = _safe(mfi_ind.money_flow_index().iloc[-1])
        except Exception as e:
            logger.debug(f"MFI failed for {symbol}: {e}")

        # VWAP (rolling 20-day approximation)
        vwap_val = None
        try:
            vwap_ind = ta_lib.volume.VolumeWeightedAveragePrice(
                high, low, close, volume, window=14,
            )
            vwap_val = _safe(vwap_ind.volume_weighted_average_price().iloc[-1])
        except Exception as e:
            logger.debug(f"VWAP failed for {symbol}: {e}")

        # Keltner Channels (window=20, ATR multiplier=2)
        keltner_upper_val = None
        keltner_lower_val = None
        try:
            kc = ta_lib.volatility.KeltnerChannel(high, low, close, window=20, window_atr=10)
            keltner_upper_val = _safe(kc.keltner_channel_hband().iloc[-1])
            keltner_lower_val = _safe(kc.keltner_channel_lband().iloc[-1])
        except Exception as e:
            logger.debug(f"Keltner failed for {symbol}: {e}")

        # Divergence detection
        rsi_div = _detect_rsi_divergence(close, rsi) if len(df) >= 20 else None
        macd_div = _detect_macd_divergence(close, macd_hist) if len(df) >= 20 else None

        # SMA-200 for trend gate (requires at least 205 bars for a 5-bar slope proxy)
        sma_200_val = None
        sma_200_prev_val = None
        if len(df) >= 200:
            sma200 = ta_lib.trend.SMAIndicator(close, window=200).sma_indicator()
            sma_200_val = _safe(sma200.iloc[-1])
            # 5-bar-ago value as slope proxy; fall back to None if not enough history
            if len(df) >= 205:
                sma_200_prev_val = _safe(sma200.iloc[-6])

        # ── Price momentum (purely OHLCV — no look-ahead bias) ────────────────
        # 6M and 12M momentum are among the most academically validated alpha
        # factors (Jegadeesh & Titman 1993). 1M is included for short-term
        # reversal detection (1M return is often a MEAN-REVERTING signal).
        n_bars = len(df)
        mom_1m_val: Optional[float] = None
        mom_6m_val: Optional[float] = None
        mom_12m_val: Optional[float] = None
        try:
            close_last = float(close.iloc[-1])
            if n_bars >= 22 and close_last > 0:
                prev_1m = float(close.iloc[-22])
                if prev_1m > 0:
                    mom_1m_val = round((close_last - prev_1m) / prev_1m, 6)
            if n_bars >= 127 and close_last > 0:
                prev_6m = float(close.iloc[-127])
                if prev_6m > 0:
                    mom_6m_val = round((close_last - prev_6m) / prev_6m, 6)
            if n_bars >= 253 and close_last > 0:
                prev_12m = float(close.iloc[-253])
                if prev_12m > 0:
                    mom_12m_val = round((close_last - prev_12m) / prev_12m, 6)
        except Exception as e:
            logger.debug(f"Momentum computation failed for {symbol}: {e}")

        idx = -1
        current_price = float(close.iloc[idx])

        return TechnicalIndicators(
            symbol=symbol,
            current_price=round(current_price, 2),
            # Original indicators
            rsi_14=_safe(rsi.iloc[idx]),
            macd=_safe(macd_line.iloc[idx]),
            macd_signal=_safe(macd_sig.iloc[idx]),
            macd_histogram=_safe(macd_hist.iloc[idx]),
            bb_upper=_safe(bb_upper.iloc[idx]),
            bb_middle=_safe(bb_middle.iloc[idx]),
            bb_lower=_safe(bb_lower.iloc[idx]),
            sma_20=_safe(sma_s.iloc[idx]),
            sma_50=_safe(sma_l.iloc[idx]),
            ema_12=_safe(ema_s.iloc[idx]),
            ema_26=_safe(ema_l.iloc[idx]),
            # Tier 2 additions
            atr_14=atr_14_val,
            atr_pct=atr_pct_val,
            stoch_rsi_k=stoch_k_val,
            stoch_rsi_d=stoch_d_val,
            obv=obv_val,
            obv_trend=obv_trend_val,
            mfi_14=mfi_val,
            vwap=vwap_val,
            keltner_upper=keltner_upper_val,
            keltner_lower=keltner_lower_val,
            rsi_divergence=rsi_div,
            macd_divergence=macd_div,
            sma_200=sma_200_val,
            sma_200_prev=sma_200_prev_val,
            mom_1m=mom_1m_val,
            mom_6m=mom_6m_val,
            mom_12m=mom_12m_val,
        )
