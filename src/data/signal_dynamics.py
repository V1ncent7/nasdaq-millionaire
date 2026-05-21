"""Signal Dynamics — velocity, acceleration, consensus, and regime classification.

Computes how the quant score is *changing* (not just its level) to distinguish
breakouts, continuations, and exhaustion patterns.
"""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from src.data.models import SignalDynamics, TechnicalIndicators

logger = logging.getLogger(__name__)


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _compute_technical_score_from_history(
    history_df: pd.DataFrame,
) -> tuple[float, Optional[TechnicalIndicators]]:
    """Lightweight recompute of technical-only quant score from OHLCV slice.

    Returns (technical_composite, technicals) or (50.0, None) on failure.
    Only computes the 4 technical sub-scores (trend, momentum, volatility, volume)
    to avoid the expense of fundamental / enrichment data re-fetch.
    """
    from src.data.technical import TechnicalDataFetcher

    try:
        if history_df is None or len(history_df) < 30:
            return 50.0, None

        fetcher = TechnicalDataFetcher()
        technicals = fetcher.compute_indicators("__dynamics__", history_df)
        if technicals is None:
            return 50.0, None

        # Minimal price data for scoring
        from src.data.models import PriceData

        last_row = history_df.iloc[-1]
        price = PriceData(
            symbol="__dynamics__",
            current_price=float(last_row["Close"]),
            previous_close=float(history_df.iloc[-2]["Close"]) if len(history_df) > 1 else float(last_row["Close"]),
            change_pct=0.0,
            high_52w=float(history_df["High"].max()),
            low_52w=float(history_df["Low"].min()),
            volume=int(last_row.get("Volume", 0)),
            avg_volume=int(history_df["Volume"].tail(20).mean()) if "Volume" in history_df.columns else 0,
            history_csv="",
        )

        from src.data.quant_score import compute_technical_scores

        trend, momentum, volatility, volume = compute_technical_scores(price, technicals)
        composite = 0.35 * trend + 0.35 * momentum + 0.15 * volatility + 0.15 * volume
        return composite, technicals
    except Exception as exc:
        logger.debug("Signal dynamics recompute failed: %s", exc)
        return 50.0, None


def compute_signal_dynamics(
    symbol: str,
    history_df: pd.DataFrame,
    current_quant_score: float,
    current_technicals: TechnicalIndicators,
    lookback_bars: int = 5,
) -> Optional[SignalDynamics]:
    """Compute signal dynamics from OHLCV history + current quant score.

    Parameters
    ----------
    symbol : str
        Ticker symbol (for logging).
    history_df : pd.DataFrame
        Full OHLCV history (60+ bars). Must have columns: Open, High, Low, Close, Volume.
    current_quant_score : float
        Already-computed overall quant score (0-100).
    current_technicals : TechnicalIndicators
        Current technical indicators.
    lookback_bars : int
        Number of bars for delta computation (default 5 = 1 trading week).

    Returns
    -------
    SignalDynamics or None on failure.
    """
    try:
        if history_df is None or len(history_df) < lookback_bars * 3:
            return None

        # --- 1. Score delta: recompute technical score on t-5 and t-10 slices ---
        score_5d_ago, tech_5d = _compute_technical_score_from_history(
            history_df.iloc[:-lookback_bars],
        )
        score_10d_ago, _ = _compute_technical_score_from_history(
            history_df.iloc[:-lookback_bars * 2],
        )

        # Use blended score (current overall includes fundamental; we approximate
        # the delta from the technical composite delta assuming fund is stable)
        score_delta_5d = current_quant_score - score_5d_ago
        score_delta_prev = score_5d_ago - score_10d_ago
        score_acceleration = score_delta_5d - score_delta_prev

        # --- 2. RSI delta ---
        rsi_now = current_technicals.rsi_14 or 50.0
        rsi_5d_ago = tech_5d.rsi_14 if tech_5d and tech_5d.rsi_14 else rsi_now
        rsi_delta_5d = rsi_now - rsi_5d_ago

        # --- 3. MACD histogram slope (last 3 bars vs prev 3 bars) ---
        macd_hist_slope = 0.0
        if "Close" in history_df.columns and len(history_df) >= 30:
            try:
                import ta

                close = history_df["Close"].astype(float)
                macd_indicator = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
                hist = macd_indicator.macd_diff()
                if hist is not None and len(hist) >= 6:
                    recent_3 = hist.iloc[-3:].mean()
                    prev_3 = hist.iloc[-6:-3].mean()
                    if pd.notna(recent_3) and pd.notna(prev_3):
                        macd_hist_slope = recent_3 - prev_3
            except Exception:
                pass

        # --- 4. Consensus count: count sub-scores aligned with signal direction ---
        # We only have the current technicals; approximate consensus from available data
        consensus_count = 0
        signal_bullish = current_quant_score >= 50
        threshold_hi, threshold_lo = 60.0, 40.0

        # Check available indicator-level signals
        indicator_scores = []
        if current_technicals.rsi_14 is not None:
            rsi_score = 70 if current_technicals.rsi_14 < 35 else (30 if current_technicals.rsi_14 > 65 else 50)
            indicator_scores.append(rsi_score)
        if current_technicals.macd_histogram is not None:
            indicator_scores.append(65 if current_technicals.macd_histogram > 0 else 35)
        if current_technicals.sma_20 and current_technicals.sma_50:
            indicator_scores.append(65 if current_technicals.sma_20 > current_technicals.sma_50 else 35)
        if current_technicals.obv_trend:
            indicator_scores.append(65 if current_technicals.obv_trend == "rising" else (35 if current_technicals.obv_trend == "falling" else 50))
        if current_technicals.mfi_14 is not None:
            indicator_scores.append(65 if current_technicals.mfi_14 > 60 else (35 if current_technicals.mfi_14 < 40 else 50))
        if current_technicals.stoch_rsi_k is not None:
            indicator_scores.append(65 if current_technicals.stoch_rsi_k < 20 else (35 if current_technicals.stoch_rsi_k > 80 else 50))
        if current_technicals.rsi_divergence:
            indicator_scores.append(70 if current_technicals.rsi_divergence == "bullish" else 30)
        if current_technicals.macd_divergence:
            indicator_scores.append(70 if current_technicals.macd_divergence == "bullish" else 30)

        for s in indicator_scores:
            if signal_bullish and s >= threshold_hi:
                consensus_count += 1
            elif not signal_bullish and s <= threshold_lo:
                consensus_count += 1

        # --- 5. Threshold freshness: approximate from score trajectory ---
        threshold_freshness_days = 0
        buy_threshold, sell_threshold = 65.0, 35.0

        if current_quant_score >= buy_threshold:
            # Recompute backwards to find when it crossed
            for offset in range(1, min(21, len(history_df) - 30)):
                past_score, _ = _compute_technical_score_from_history(
                    history_df.iloc[:-offset],
                )
                if past_score < buy_threshold:
                    threshold_freshness_days = offset
                    break
            else:
                threshold_freshness_days = 20  # been above for 20+ bars
        elif current_quant_score <= sell_threshold:
            for offset in range(1, min(21, len(history_df) - 30)):
                past_score, _ = _compute_technical_score_from_history(
                    history_df.iloc[:-offset],
                )
                if past_score > sell_threshold:
                    threshold_freshness_days = offset
                    break
            else:
                threshold_freshness_days = 20
        else:
            threshold_freshness_days = 0  # not currently at a threshold

        # --- 6. Regime classification ---
        if current_quant_score > 65 and score_delta_5d > 5 and score_acceleration > 0:
            regime = "breakout"
        elif current_quant_score > 55 and score_delta_5d > 0:
            regime = "continuation"
        elif current_quant_score > 55 and score_delta_5d < -3:
            regime = "exhaustion"
        elif current_quant_score < 35 and score_delta_5d < -5 and score_acceleration < 0:
            regime = "breakdown"
        elif current_quant_score < 45 and score_delta_5d < 0:
            regime = "deterioration"
        else:
            regime = "neutral"

        # --- 7. Dynamics score (0-100) ---
        max_indicators = max(len(indicator_scores), 1)
        dynamics_score = 50.0
        dynamics_score += _clamp(score_delta_5d * 2, -20, 20)
        dynamics_score += _clamp(score_acceleration * 3, -10, 10)
        dynamics_score += (consensus_count / max_indicators) * 20 - 10
        # Freshness bonus: penalize stale signals
        if threshold_freshness_days > 10:
            dynamics_score -= 5
        elif threshold_freshness_days <= 3 and threshold_freshness_days > 0:
            dynamics_score += 5  # fresh breakout bonus
        dynamics_score = _clamp(dynamics_score, 0, 100)

        momentum_accelerating = score_delta_5d > 0 and score_acceleration > 0

        return SignalDynamics(
            score_delta_5d=round(score_delta_5d, 2),
            score_acceleration=round(score_acceleration, 2),
            consensus_count=consensus_count,
            rsi_delta_5d=round(rsi_delta_5d, 2),
            macd_hist_slope=round(macd_hist_slope, 4),
            momentum_accelerating=momentum_accelerating,
            regime_of_signal=regime,
            threshold_freshness_days=threshold_freshness_days,
            dynamics_score=round(dynamics_score, 1),
        )

    except Exception as exc:
        logger.warning("Signal dynamics computation failed for %s: %s", symbol, exc)
        return None
