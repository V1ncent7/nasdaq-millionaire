"""Quantitative pre-scoring module — computes hard numeric scores before LLM analysis.

Grounds the LLM agents in objective, repeatable metrics rather than relying solely on
natural-language reasoning. Each score is 0-100 (higher = more bullish).
"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd

from .models import (
    AnalystIntelligence, FundamentalData, InstitutionalData, OptionsSnapshot,
    PriceData, SignalDynamics, TechnicalIndicators,
)

logger = logging.getLogger(__name__)


# ── Sector-relative P/E medians (update quarterly) ───────────────────────────
# Source: trailing 12-month sector median forward P/E for US equities.
# These prevent penalising high-growth sectors (tech) for "expensive" P/E and
# rewarding capital-heavy sectors (energy) for "cheap" P/E.
SECTOR_MEDIAN_PE: dict[str, float] = {
    "Technology": 28.0,
    "Information Technology": 28.0,
    "Healthcare": 22.0,
    "Health Care": 22.0,
    "Financial Services": 14.0,
    "Financials": 14.0,
    "Consumer Cyclical": 20.0,
    "Consumer Discretionary": 20.0,
    "Communication Services": 18.0,
    "Industrials": 19.0,
    "Consumer Defensive": 23.0,
    "Consumer Staples": 23.0,
    "Energy": 12.0,
    "Utilities": 17.0,
    "Real Estate": 35.0,
    "Basic Materials": 15.0,
    "Materials": 15.0,
}

# ── Regime-dependent composite weights ───────────────────────────────────────
# In bull markets trust momentum (tech composite); in bear markets lean on
# value/quality (fund composite). Weights sum to 1.0 for the base
# (pre-enrichment) blend.
REGIME_TECH_FUND_WEIGHTS: dict[str, tuple[float, float]] = {
    "low_vol_bull":  (0.55, 0.45),   # Momentum reliable — favour technical
    "high_vol_bull": (0.45, 0.55),   # Fundamentals as anchor in choppy bull
    "low_vol_bear":  (0.38, 0.62),   # Value/quality defensive positioning
    "high_vol_bear": (0.30, 0.70),   # Maximum fundamental bias; avoid momentum traps
    "bull":          (0.45, 0.55),   # Default when only binary bull/bear known
    "bear":          (0.38, 0.62),
}


def check_trend_gate(
    current_price: float,
    sma_200: Optional[float],
    sma_200_prev: Optional[float] = None,
) -> tuple[bool, str]:
    """Check whether the long-term trend supports a BUY signal.

    Returns (passes_gate, reason).

    Rules (for BUY signals only — SELL/HOLD always pass):
      1. Price must be above SMA-200, AND
      2. SMA-200 must have a non-negative slope (prev ≤ current).

    When SMA-200 is unavailable the gate is disabled (returns True).
    """
    if sma_200 is None:
        return True, "SMA-200 unavailable — trend gate disabled"

    above = current_price > sma_200
    rising = True
    if sma_200_prev is not None:
        rising = sma_200 >= sma_200_prev

    if above and rising:
        return True, (
            f"Trend confirmed: price {current_price:.2f} > SMA200 {sma_200:.2f} (rising)"
        )
    if above and not rising:
        # Price above but slope declining — still pass but note caution
        return True, (
            f"Price above SMA200 {sma_200:.2f} but slope declining — caution"
        )
    return False, (
        f"Trend gate BLOCKED: price {current_price:.2f} < SMA200 {sma_200:.2f}. "
        "BUY signals suppressed in downtrend."
    )


@dataclass
class QuantScores:
    """Quantitative scores for a single stock. Each 0-100 (higher = more bullish)."""

    # Technical sub-scores
    trend_score: float = 50.0           # Moving average alignment & direction
    momentum_score: float = 50.0        # RSI, MACD momentum
    volatility_score: float = 50.0      # Bollinger bandwidth, price range position
    volume_score: float = 50.0          # Volume confirmation

    # Fundamental sub-scores
    valuation_score: float = 50.0       # P/E, P/B, PEG relative attractiveness
    growth_score: float = 50.0          # Revenue & earnings growth
    quality_score: float = 50.0         # Margins, ROE, balance sheet
    analyst_score: float = 50.0         # Target price upside, consensus

    # Enrichment sub-scores (V4)
    options_sentiment_score: float = 50.0    # Put/call ratio, IV signals
    institutional_score: float = 50.0        # Institutional & insider activity
    earnings_quality_score: float = 50.0     # Beat rate, revision direction

    # Signal dynamics (V6)
    dynamics_score: float = 50.0            # Signal velocity, acceleration, consensus

    # Composite scores
    technical_composite: float = 50.0   # Weighted average of technical sub-scores
    fundamental_composite: float = 50.0 # Weighted average of fundamental sub-scores
    enrichment_composite: float = 50.0  # Weighted average of enrichment sub-scores
    overall_score: float = 50.0         # Final blended score

    # Data confidence: fraction of expected inputs that were available (0-1).
    # 1.0 = all data present; lower = some fields defaulted to neutral 50.
    # Use this to distinguish "genuinely neutral" from "data missing".
    data_confidence: float = 1.0

    # Per-category confidence: how much real data backed each composite.
    # Downstream consumers can weight composites by these values.
    technical_confidence: float = 1.0
    fundamental_confidence: float = 1.0
    enrichment_confidence: float = 0.0   # 0 when no enrichment data provided

    # Cross-sectional rank (0-100, from cross_sectional_score module)
    # When available, this reflects the stock's relative attractiveness vs peers.
    # None means cross-sectional scoring was not computed (single-stock analysis).
    cross_sectional_rank: Optional[float] = None

    # Trend gate result (200-SMA filter — False means BUY signals should be suppressed)
    trend_gate_passes: bool = True
    trend_gate_reason: str = ""

    # Timestamp for signal decay
    computed_at: datetime = field(default_factory=datetime.utcnow)

    def summary(self) -> str:
        conf_parts = []
        if self.technical_confidence < 0.8:
            conf_parts.append(f"tech={self.technical_confidence:.0%}")
        if self.fundamental_confidence < 0.8:
            conf_parts.append(f"fund={self.fundamental_confidence:.0%}")
        if self._has_enrichment() and self.enrichment_confidence < 0.8:
            conf_parts.append(f"enrich={self.enrichment_confidence:.0%}")
        conf_note = f", confidence=[{', '.join(conf_parts)}]" if conf_parts else ""
        cs_note = f", CS-Rank: {self.cross_sectional_rank:.0f}" if self.cross_sectional_rank is not None else ""
        lines = [
            f"Overall: {self.overall_score:.0f}/100 "
            f"(Tech: {self.technical_composite:.0f}, Fund: {self.fundamental_composite:.0f}"
            f"{f', Enrichment: {self.enrichment_composite:.0f}' if self._has_enrichment() else ''}"
            f"{cs_note}{conf_note})",
            f"  Tech breakdown — Trend: {self.trend_score:.0f}, Momentum: {self.momentum_score:.0f}, "
            f"Volatility: {self.volatility_score:.0f}, Volume: {self.volume_score:.0f}",
            f"  Fund breakdown — Valuation: {self.valuation_score:.0f}, Growth: {self.growth_score:.0f}, "
            f"Quality: {self.quality_score:.0f}, Analyst: {self.analyst_score:.0f}",
        ]
        if self._has_enrichment():
            lines.append(
                f"  Enrichment — Options: {self.options_sentiment_score:.0f}, "
                f"Institutional: {self.institutional_score:.0f}, "
                f"Earnings Quality: {self.earnings_quality_score:.0f}"
            )
        return "\n".join(lines)

    def _has_enrichment(self) -> bool:
        """Check if any enrichment scores differ from default 50."""
        return (
            self.options_sentiment_score != 50.0
            or self.institutional_score != 50.0
            or self.earnings_quality_score != 50.0
        )

    def decayed_overall_score(self, half_life_days: int = 7) -> float:
        """Return overall_score decayed toward neutral (50) based on age.

        Scores older than half_life_days lose half their signal strength.
        Forces re-confirmation of signals rather than holding stale data.
        """
        days_old = (datetime.utcnow() - self.computed_at).total_seconds() / 86400.0
        return apply_signal_decay(self.overall_score, days_old, half_life_days)


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _interp(value: float, breakpoints: list[tuple[float, float]]) -> float:
    """Piecewise-linear interpolation between (x, score) control points.

    Eliminates cliff-edge artefacts from discrete if/elif scoring.  Values
    outside the range are clamped to the terminal breakpoint scores.
    """
    if not breakpoints:
        return 50.0
    if value <= breakpoints[0][0]:
        return float(breakpoints[0][1])
    if value >= breakpoints[-1][0]:
        return float(breakpoints[-1][1])
    for i in range(len(breakpoints) - 1):
        x0, y0 = breakpoints[i]
        x1, y1 = breakpoints[i + 1]
        if x0 <= value <= x1:
            t = (value - x0) / (x1 - x0)
            return float(y0 + t * (y1 - y0))
    return 50.0


def _score_price_momentum(mom_frac: Optional[float]) -> float:
    """Score medium-term price momentum (fraction, e.g. 0.15 = +15%).

    Based on Jegadeesh & Titman (1993) cross-sectional momentum premium.
    Strong positive momentum is bullish; negative is bearish.
    Very extreme positive (>80%) gets a slight penalty for mean-reversion risk.
    """
    if mom_frac is None:
        return 50.0
    pct = mom_frac * 100
    return _clamp(_interp(pct, [
        (-60, 8), (-30, 20), (-15, 32), (-5, 44),
        (0, 50), (5, 57), (15, 66), (30, 74), (50, 71), (80, 64),
    ]))


# ── Configurable thresholds ───────────────────────────────────────────────────
# Defaults are textbook values.  Run scripts/calibrate_thresholds.py to sweep
# these on your universe and override in config/settings.yaml → scoring.

class ScoringThresholds:
    """Container for all externalisable scoring cutoffs.

    Constructed once from config dict at startup, then threaded through
    compute_quant_scores().  If not provided, textbook defaults apply.
    """

    def __init__(self, cfg: Optional[dict] = None):
        c = cfg or {}
        # RSI
        self.rsi_oversold: float = c.get("rsi_oversold", 30.0)
        self.rsi_overbought: float = c.get("rsi_overbought", 70.0)
        # Valuation — P/E bands
        self.pe_cheap: float = c.get("pe_cheap", 15.0)
        self.pe_fair: float = c.get("pe_fair", 25.0)
        self.pe_expensive: float = c.get("pe_expensive", 50.0)
        # PEG
        self.peg_undervalued: float = c.get("peg_undervalued", 1.0)
        self.peg_fair: float = c.get("peg_fair", 1.5)
        self.peg_overvalued: float = c.get("peg_overvalued", 3.0)
        # Enrichment blend weight (0-1, fraction of overall score)
        self.enrichment_weight: float = c.get("enrichment_weight", 0.15)


# Module-level default — replaced by passing ScoringThresholds to compute_quant_scores
_DEFAULT_THRESHOLDS = ScoringThresholds()


def _score_rsi(rsi: Optional[float], thr: ScoringThresholds = _DEFAULT_THRESHOLDS) -> float:
    """Score RSI: oversold=bullish, overbought=bearish, middle=neutral."""
    if rsi is None:
        return 50.0
    oversold = thr.rsi_oversold
    overbought = thr.rsi_overbought
    mid_lo = oversold + (overbought - oversold) * 0.375   # ~45 at defaults
    mid_hi = oversold + (overbought - oversold) * 0.625   # ~55 at defaults
    if rsi <= oversold:
        return _clamp(80 + (oversold - rsi) * 0.67)
    elif rsi <= mid_lo:
        return _clamp(60 + (mid_lo - rsi) / (mid_lo - oversold) * 20)
    elif rsi <= mid_hi:
        return 50.0
    elif rsi <= overbought:
        return _clamp(50 - (rsi - mid_hi) / (overbought - mid_hi) * 20)
    else:
        return _clamp(30 - (rsi - overbought) * 1.0)


def _score_macd(macd: Optional[float], signal: Optional[float], histogram: Optional[float]) -> float:
    """Score MACD: bullish crossover = high, bearish = low."""
    if macd is None or signal is None:
        return 50.0
    score = 50.0
    # Histogram direction (most actionable)
    if histogram is not None:
        if histogram > 0:
            score += min(20, abs(histogram) * 10)
        else:
            score -= min(20, abs(histogram) * 10)
    # MACD above/below signal
    diff = macd - signal
    if diff > 0:
        score += min(15, diff * 5)
    else:
        score -= min(15, abs(diff) * 5)
    # MACD above/below zero
    if macd > 0:
        score += 5
    else:
        score -= 5
    return _clamp(score)


def compute_technical_scores(price: PriceData, tech: TechnicalIndicators) -> tuple[float, float, float, float]:
    """Returns (trend_score, momentum_score, volatility_score, volume_score)."""
    cp = tech.current_price

    # --- Trend Score ---
    trend = 50.0
    # Price vs SMA20
    if tech.sma_20 and cp:
        pct_above_sma20 = (cp - tech.sma_20) / tech.sma_20 * 100
        trend += _clamp(pct_above_sma20 * 3, -15, 15)
    # Price vs SMA50
    if tech.sma_50 and cp:
        pct_above_sma50 = (cp - tech.sma_50) / tech.sma_50 * 100
        trend += _clamp(pct_above_sma50 * 2, -15, 15)
    # SMA20 vs SMA50 (golden/death cross)
    if tech.sma_20 and tech.sma_50:
        if tech.sma_20 > tech.sma_50:
            trend += 10
        else:
            trend -= 10
    # EMA alignment
    if tech.ema_12 and tech.ema_26:
        if tech.ema_12 > tech.ema_26:
            trend += 5
        else:
            trend -= 5
    trend = _clamp(trend)

    # Tier 2: VWAP — price above VWAP = bullish, below = bearish
    if tech.vwap and cp and tech.vwap > 0:
        vwap_pct = (cp - tech.vwap) / tech.vwap * 100
        trend += _clamp(vwap_pct * 2, -8, 8)
    trend = _clamp(trend)

    # ── Price momentum factor (strongest academic alpha: J&T 1993) ──────────
    # 12M momentum (skip most recent month to avoid short-term reversal)
    # Weight: 20% of trend_score component (additive adjustment from 50-baseline)
    mom_12m_score = _score_price_momentum(tech.mom_12m)
    mom_6m_score = _score_price_momentum(tech.mom_6m)
    # Short-term (1M) is often mean-reverting — score it inversely
    mom_1m_reversal = 50.0
    if tech.mom_1m is not None:
        mom_1m_reversal = _score_price_momentum(-tech.mom_1m * 0.5)  # dampened reversal

    if tech.mom_12m is not None or tech.mom_6m is not None:
        # Blend: 60% 12M + 40% 6M (skip-1M composite)
        if tech.mom_12m is not None and tech.mom_6m is not None:
            mom_composite = mom_12m_score * 0.60 + mom_6m_score * 0.40
        elif tech.mom_12m is not None:
            mom_composite = mom_12m_score
        else:
            mom_composite = mom_6m_score
        # Adjust trend by momentum deviation from neutral (50)
        trend = _clamp(trend * 0.80 + mom_composite * 0.20)
    trend = _clamp(trend)

    # --- Momentum Score ---
    momentum = 50.0
    rsi_score = _score_rsi(tech.rsi_14)
    macd_score = _score_macd(tech.macd, tech.macd_signal, tech.macd_histogram)

    # Tier 2: Stochastic RSI (same scoring logic as RSI)
    stoch_score = _score_rsi(tech.stoch_rsi_k)  # stochRSI 0-100, same zones

    # Tier 2: Divergence adjustments (+10 bullish, -10 bearish per indicator)
    div_adj = 0.0
    if tech.rsi_divergence == "bullish":
        div_adj += 10
    elif tech.rsi_divergence == "bearish":
        div_adj -= 10
    if tech.macd_divergence == "bullish":
        div_adj += 8
    elif tech.macd_divergence == "bearish":
        div_adj -= 8

    # Weighted momentum: 35% RSI + 35% MACD + 20% StochRSI + 10% divergence
    if tech.stoch_rsi_k is not None:
        momentum = rsi_score * 0.35 + macd_score * 0.35 + stoch_score * 0.20 + _clamp(50 + div_adj) * 0.10
    else:
        momentum = rsi_score * 0.45 + macd_score * 0.45 + _clamp(50 + div_adj) * 0.10

    # --- Volatility Score (higher = lower risk, more stable) ---
    vol_score = 50.0
    bb_component = 50.0
    if tech.bb_upper and tech.bb_lower and tech.bb_middle and tech.bb_middle > 0:
        bb_width = (tech.bb_upper - tech.bb_lower) / tech.bb_middle * 100
        if bb_width < 5:
            bb_component = 70
        elif bb_width < 10:
            bb_component = 60
        elif bb_width < 20:
            bb_component = 50
        else:
            bb_component = _clamp(50 - (bb_width - 20) * 1.5)

        if cp and tech.bb_lower and tech.bb_upper:
            band_range = tech.bb_upper - tech.bb_lower
            if band_range > 0:
                position = (cp - tech.bb_lower) / band_range
                if position < 0.2:
                    bb_component += 10
                elif position > 0.8:
                    bb_component -= 10

    # Tier 2: ATR — normalised volatility (high ATR% = risky, low = stable)
    atr_component = 50.0
    if tech.atr_pct is not None:
        if tech.atr_pct < 1.0:
            atr_component = 70   # Very low volatility
        elif tech.atr_pct < 2.0:
            atr_component = 60
        elif tech.atr_pct < 4.0:
            atr_component = 50
        elif tech.atr_pct < 6.0:
            atr_component = 40
        else:
            atr_component = _clamp(40 - (tech.atr_pct - 6) * 2)

    # Tier 2: Keltner Channel position
    kc_component = 50.0
    if tech.keltner_upper and tech.keltner_lower and cp:
        kc_range = tech.keltner_upper - tech.keltner_lower
        if kc_range > 0:
            kc_pos = (cp - tech.keltner_lower) / kc_range
            if kc_pos < 0.2:
                kc_component = 65   # Near lower band = oversold opportunity
            elif kc_pos > 0.8:
                kc_component = 35   # Near upper band = extended
            else:
                kc_component = 50

    # Blend: 60% Bollinger + 25% ATR + 15% Keltner
    if tech.atr_pct is not None:
        vol_score = bb_component * 0.60 + atr_component * 0.25 + kc_component * 0.15
    else:
        vol_score = bb_component

    # --- Volume Score ---
    vol = 50.0
    raw_vol = 50.0
    if price.volume and price.avg_volume and price.avg_volume > 0:
        ratio = price.volume / price.avg_volume
        if ratio > 2.0:
            if price.change_pct > 0:
                raw_vol = _clamp(70 + min(20, (ratio - 2) * 10))
            else:
                raw_vol = _clamp(30 - min(20, (ratio - 2) * 10))
        elif ratio > 1.2:
            raw_vol = 55 if price.change_pct > 0 else 45
        elif ratio < 0.5:
            raw_vol = 45

    # Tier 2: MFI — Money Flow Index (like RSI for money flow)
    mfi_component = 50.0
    if tech.mfi_14 is not None:
        mfi_component = _score_rsi(tech.mfi_14)  # same zones apply

    # Tier 2: OBV trend
    obv_component = 50.0
    if tech.obv_trend == "rising":
        obv_component = 65
    elif tech.obv_trend == "falling":
        obv_component = 35

    # Blend: 50% raw volume ratio + 30% MFI + 20% OBV trend
    has_new_vol = tech.mfi_14 is not None or tech.obv_trend is not None
    if has_new_vol:
        vol = raw_vol * 0.50 + mfi_component * 0.30 + obv_component * 0.20
    else:
        vol = raw_vol

    return _clamp(trend), _clamp(momentum), _clamp(vol_score), _clamp(vol)


def _score_pe_value(
    pe: float,
    sector: Optional[str],
    thr: ScoringThresholds,
    is_forward: bool = True,
) -> float:
    """Score a P/E ratio, preferring sector-relative comparison when sector is known.

    Sector-relative: ratio = pe / sector_median.
      <0.6 → 85  (significantly cheap for sector)
      <0.8 → 72
      <1.0 → 60
      <1.2 → 48
      <1.5 → 35
      ≥1.5 → 20  (significantly expensive)

    Absolute fallback (when sector unknown): uses ScoringThresholds cutoffs.
    """
    if sector and sector in SECTOR_MEDIAN_PE:
        median = SECTOR_MEDIAN_PE[sector]
        if median > 0:
            ratio = pe / median
            if ratio < 0.60:
                return 85.0
            if ratio < 0.80:
                return 72.0
            if ratio < 1.00:
                return 60.0
            if ratio < 1.20:
                return 48.0
            if ratio < 1.50:
                return 35.0
            return 20.0

    # Absolute fallback
    if is_forward:
        if pe < thr.pe_cheap:
            return 80.0
        if pe < (thr.pe_cheap + thr.pe_fair) / 2:
            return 70.0
        if pe < thr.pe_fair:
            return 60.0
        if pe < (thr.pe_fair + thr.pe_expensive) / 2:
            return 50.0
        if pe < thr.pe_expensive:
            return 35.0
        return 20.0
    else:
        # trailing P/E — slightly more lenient cheap threshold
        if pe < thr.pe_cheap + 3:
            return 75.0
        if pe < thr.pe_fair:
            return 60.0
        if pe < thr.pe_expensive - 10:
            return 45.0
        return 25.0


def compute_fundamental_scores(
    fund: FundamentalData,
    price: PriceData,
    thr: ScoringThresholds = _DEFAULT_THRESHOLDS,
) -> tuple[float, float, float, float]:
    """Returns (valuation_score, growth_score, quality_score, analyst_score)."""

    # --- Valuation Score (sector-relative preferred, absolute fallback) ---
    val_score = 50.0
    pe_points = 0
    if fund.forward_pe is not None:
        pe = fund.forward_pe
        if pe < 0:
            pe_points = 20
        else:
            pe_points = _score_pe_value(pe, fund.sector, thr, is_forward=True)
    elif fund.trailing_pe is not None:
        pe = fund.trailing_pe
        if pe < 0:
            pe_points = 20
        else:
            pe_points = _score_pe_value(pe, fund.sector, thr, is_forward=False)

    pb_points = 50
    if fund.price_to_book is not None:
        if fund.price_to_book < 1:
            pb_points = 80
        elif fund.price_to_book < 3:
            pb_points = 65
        elif fund.price_to_book < 5:
            pb_points = 50
        elif fund.price_to_book < 10:
            pb_points = 35
        else:
            pb_points = 20

    # PEG-like adjustment: high P/E is okay if growth is also high
    peg_adj = 0
    if fund.forward_pe and fund.earnings_growth and fund.earnings_growth > 0:
        peg = fund.forward_pe / (fund.earnings_growth * 100)
        if peg < thr.peg_undervalued:
            peg_adj = 15
        elif peg < thr.peg_fair:
            peg_adj = 5
        elif peg > thr.peg_overvalued:
            peg_adj = -10

    val_score = _clamp(pe_points * 0.5 + pb_points * 0.3 + 50 * 0.2 + peg_adj)

    # --- Growth Score (continuous interpolation — eliminates cliff-edge artefacts) ---
    # Breakpoints: (growth_pct, score). Values are linearly interpolated between them.
    growth = 50.0
    if fund.revenue_growth is not None:
        rg = fund.revenue_growth * 100
        growth = _interp(rg, [
            (-20, 10), (-5, 32), (0, 46), (5, 56), (10, 63),
            (15, 69), (25, 76), (40, 83), (60, 88),
        ])
    if fund.earnings_growth is not None:
        eg = fund.earnings_growth * 100
        eg_score = _interp(eg, [
            (-30, 10), (-10, 30), (0, 46), (5, 54), (15, 65),
            (25, 73), (40, 82), (60, 88),
        ])
        growth = growth * 0.5 + eg_score * 0.5

    # --- Quality Score (continuous interpolation) ---
    quality = 50.0
    q_components = []
    if fund.profit_margins is not None:
        pm = fund.profit_margins * 100
        q_components.append(_interp(pm, [
            (-20, 8), (0, 28), (5, 44), (10, 55), (15, 67), (25, 80), (40, 90),
        ]))

    if fund.return_on_equity is not None:
        roe = fund.return_on_equity * 100
        q_components.append(_interp(roe, [
            (-20, 8), (0, 28), (5, 42), (10, 54), (15, 65), (25, 80), (40, 90),
        ]))

    if fund.debt_to_equity is not None:
        de = fund.debt_to_equity
        # Inverted: lower D/E is better
        q_components.append(_interp(de, [
            (0, 88), (30, 78), (80, 63), (150, 42), (250, 25), (500, 12),
        ]))

    if fund.free_cashflow is not None:
        # Binary with magnitude: positive FCF is quality signal
        if fund.free_cashflow > 0:
            # Reward larger FCF more
            fcf_b = fund.free_cashflow / 1e9  # normalise to billions
            q_components.append(_interp(fcf_b, [
                (0, 60), (1, 68), (5, 74), (20, 80), (50, 86),
            ]))
        else:
            q_components.append(22.0)

    if q_components:
        quality = sum(q_components) / len(q_components)

    # --- Analyst Score (continuous interpolation) ---
    analyst = 50.0
    if fund.analyst_target_mean and price.current_price and price.current_price > 0:
        upside = (fund.analyst_target_mean - price.current_price) / price.current_price * 100
        analyst = _interp(upside, [
            (-30, 10), (-15, 27), (-5, 44), (0, 50), (5, 57),
            (15, 70), (25, 78), (40, 86),
        ])

    return _clamp(val_score), _clamp(growth), _clamp(quality), _clamp(analyst)


def compute_options_score(options: Optional[OptionsSnapshot]) -> float:
    """Score options market sentiment. Higher = more bullish."""
    if options is None:
        return 50.0
    score = 50.0

    # Put/Call ratio: low = bullish, high = bearish
    pc = options.put_call_ratio_oi
    if pc is not None:
        if pc < 0.5:
            score += 20       # Very bullish options flow
        elif pc < 0.7:
            score += 10
        elif pc > 1.5:
            score -= 20       # Very bearish options flow
        elif pc > 1.2:
            score -= 10

    # IV percentile proxy: elevated IV = uncertainty/caution
    iv_pct = options.iv_percentile_proxy
    if iv_pct is not None:
        if iv_pct > 1.5:
            score -= 10       # IV much higher than realized = fear
        elif iv_pct > 1.3:
            score -= 5
        elif iv_pct < 0.7:
            score += 5        # IV below realized = complacency/calm

    # Unusual activity: presence of many unusual signals = attention
    if options.unusual_activity:
        score += min(5, len(options.unusual_activity))

    return _clamp(score)


def compute_institutional_score(institutional: Optional[InstitutionalData]) -> float:
    """Score institutional and insider activity. Higher = more bullish."""
    if institutional is None:
        return 50.0
    score = 50.0

    # Major holders quality — high institutional % = stability
    if institutional.major_holders_summary:
        summary = institutional.major_holders_summary.lower()
        # Try to extract institutional percentage
        import re
        pct_match = re.search(r'([\d.]+)%.*institut', summary)
        if pct_match:
            inst_pct = float(pct_match.group(1))
            if inst_pct > 80:
                score += 10
            elif inst_pct > 60:
                score += 5
            elif inst_pct < 20:
                score -= 10

    # Insider roster: large insider holdings = alignment
    if institutional.insider_roster:
        large_holders = sum(
            1 for ins in institutional.insider_roster
            if ins.shares_held and ins.shares_held > 100_000
        )
        score += min(10, large_holders * 3)

    return _clamp(score)


def compute_earnings_quality_score(analyst_intel: Optional[AnalystIntelligence]) -> float:
    """Score earnings quality and analyst sentiment. Higher = more bullish."""
    if analyst_intel is None:
        return 50.0
    score = 50.0

    # Beat rate: consistent beats = high quality
    if analyst_intel.beat_rate is not None:
        if analyst_intel.beat_rate >= 90:
            score += 20
        elif analyst_intel.beat_rate >= 75:
            score += 10
        elif analyst_intel.beat_rate >= 50:
            score += 0
        elif analyst_intel.beat_rate >= 25:
            score -= 10
        else:
            score -= 20

    # Average surprise: positive = bullish
    if analyst_intel.avg_surprise_pct is not None:
        if analyst_intel.avg_surprise_pct > 10:
            score += 10
        elif analyst_intel.avg_surprise_pct > 3:
            score += 5
        elif analyst_intel.avg_surprise_pct < -3:
            score -= 10

    # Net upgrades: positive momentum
    if analyst_intel.net_upgrades_90d is not None:
        if analyst_intel.net_upgrades_90d >= 3:
            score += 10
        elif analyst_intel.net_upgrades_90d >= 1:
            score += 5
        elif analyst_intel.net_upgrades_90d <= -3:
            score -= 10
        elif analyst_intel.net_upgrades_90d <= -1:
            score -= 5

    return _clamp(score)


def compute_quant_scores(
    price: PriceData,
    tech: TechnicalIndicators,
    fund: FundamentalData,
    options: Optional[OptionsSnapshot] = None,
    institutional: Optional[InstitutionalData] = None,
    analyst_intel: Optional[AnalystIntelligence] = None,
    thresholds: Optional[ScoringThresholds] = None,
    signal_dynamics: Optional[SignalDynamics] = None,
    market_regime: Optional[str] = None,
    is_etf: bool = False,
) -> QuantScores:
    """Compute all quantitative scores for a stock or ETF.

    When enrichment data (options, institutional, analyst_intel) is provided,
    it contributes enrichment_weight% to the overall score. When absent, the
    tech/fund weighting follows REGIME_TECH_FUND_WEIGHTS for the current regime
    (default 0.45/0.55 when no regime is known).

    ETF-aware scoring:
        When *is_etf* is True, the fundamental composite defaults to 50 (neutral)
        and the tech/fund blend shifts to 90/10 (technical dominant). This
        prevents ETFs from being penalised for lacking P/E, EPS, revenue growth,
        etc., which are structurally absent from ETF data.

    Args:
        thresholds: Configurable scoring cutoffs.  None → textbook defaults.
        market_regime: One of "low_vol_bull", "high_vol_bull", "low_vol_bear",
            "high_vol_bear", "bull", "bear" (from detect_market_regime). When
            None the neutral 0.45/0.55 split applies.
        is_etf: When True, uses technical-dominant scoring blend (ETFs lack
            traditional fundamental metrics).
    """
    thr = thresholds or _DEFAULT_THRESHOLDS

    trend, momentum, volatility, volume = compute_technical_scores(price, tech)
    valuation, growth, quality, analyst = compute_fundamental_scores(fund, price, thr)

    # Technical composite (trend and momentum matter most)
    tech_composite = trend * 0.35 + momentum * 0.35 + volatility * 0.15 + volume * 0.15

    # Fundamental composite (valuation and growth matter most)
    fund_composite = valuation * 0.30 + growth * 0.30 + quality * 0.25 + analyst * 0.15

    # Enrichment scores
    opt_score = compute_options_score(options)
    inst_score = compute_institutional_score(institutional)
    eq_score = compute_earnings_quality_score(analyst_intel)

    has_enrichment = (options is not None or institutional is not None or analyst_intel is not None)
    ew = thr.enrichment_weight

    # Regime-dependent base weights (applied before enrichment blend)
    if is_etf:
        # ETFs lack P/E, EPS, revenue growth — fundamental defaults to 50.
        # Use technical-dominant blend (90/10) to avoid penalising ETFs for
        # structurally absent data.  The 10% fundamental residual accounts
        # for the rare ETF that does carry meaningful fundamental proxies
        # (e.g. dividend yield, expense ratio via analyst_score).
        base_tech_w, base_fund_w = 0.90, 0.10
    else:
        base_tech_w, base_fund_w = REGIME_TECH_FUND_WEIGHTS.get(
            market_regime or "", (0.45, 0.55)
        )

    if has_enrichment:
        enrichment_composite = opt_score * 0.35 + inst_score * 0.25 + eq_score * 0.40
        # Scale base weights down to leave room for enrichment
        tech_w = base_tech_w * (1.0 - ew)
        fund_w = base_fund_w * (1.0 - ew)
        overall = tech_composite * tech_w + fund_composite * fund_w + enrichment_composite * ew
    else:
        enrichment_composite = 50.0
        overall = tech_composite * base_tech_w + fund_composite * base_fund_w

    # V6: Signal dynamics modifier (±5 point adjustment to overall)
    dyn_score = 50.0
    if signal_dynamics is not None:
        dyn_score = signal_dynamics.dynamics_score
        dynamics_modifier = (dyn_score - 50) * 0.10  # ±5 points max
        overall = _clamp(overall + dynamics_modifier)

    # Per-category confidence: fraction of key fields that had real data.
    _tech_fields = [
        tech.rsi_14, tech.macd, tech.bb_upper, tech.bb_lower,
        tech.sma_20, tech.sma_50, tech.atr_14, tech.obv_trend,
    ]
    _fund_fields = [
        fund.trailing_pe, fund.revenue_growth, fund.profit_margins,
        fund.return_on_equity, fund.debt_to_equity, fund.free_cashflow,
    ]
    tech_present = sum(1 for f in _tech_fields if f is not None)
    fund_present = sum(1 for f in _fund_fields if f is not None)
    technical_confidence = round(tech_present / max(len(_tech_fields), 1), 2)
    fundamental_confidence = round(fund_present / max(len(_fund_fields), 1), 2)

    # Enrichment confidence: fraction of the 3 enrichment sources provided
    enrich_sources = sum(1 for x in (options, institutional, analyst_intel) if x is not None)
    enrichment_confidence = round(enrich_sources / 3, 2)

    # Overall data confidence (aggregate of all)
    _all_fields = _tech_fields + _fund_fields
    all_present = tech_present + fund_present
    data_confidence = round(all_present / max(len(_all_fields), 1), 2)

    # Trend gate — uses SMA-200 from TechnicalIndicators
    gate_passes, gate_reason = check_trend_gate(
        current_price=price.current_price,
        sma_200=tech.sma_200,
        sma_200_prev=tech.sma_200_prev,
    )

    return QuantScores(
        trend_score=round(trend, 1),
        momentum_score=round(momentum, 1),
        volatility_score=round(volatility, 1),
        volume_score=round(volume, 1),
        valuation_score=round(valuation, 1),
        growth_score=round(growth, 1),
        quality_score=round(quality, 1),
        analyst_score=round(analyst, 1),
        options_sentiment_score=round(opt_score, 1),
        institutional_score=round(inst_score, 1),
        earnings_quality_score=round(eq_score, 1),
        dynamics_score=round(dyn_score, 1),
        technical_composite=round(tech_composite, 1),
        fundamental_composite=round(fund_composite, 1),
        enrichment_composite=round(enrichment_composite, 1),
        overall_score=round(overall, 1),
        data_confidence=data_confidence,
        technical_confidence=technical_confidence,
        fundamental_confidence=fundamental_confidence,
        enrichment_confidence=enrichment_confidence,
        trend_gate_passes=gate_passes,
        trend_gate_reason=gate_reason,
    )


def compute_cross_sectional_ranks(
    symbols: list[str],
    history_period: str = "1y",
) -> dict[str, float]:
    """Batch-compute cross-sectional factor ranks for a watchlist.

    Downloads recent OHLCV for all symbols and computes cross-sectional
    percentile ranks using the factor scoring module.  Results are cached
    for the session so individual stock analyses can look up their rank.

    Args:
        symbols: List of ticker symbols (watchlist).
        history_period: yfinance period string for data download.

    Returns:
        Dict of {symbol: rank_score (0-100)} where higher = more bullish
        relative to peers.
    """
    try:
        import yfinance as yf
        from .cross_sectional_score import CrossSectionalScorer

        # Download OHLCV for all symbols
        raw = yf.download(
            symbols,
            period=history_period,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if raw.empty:
            logger.warning("Cross-sectional scoring: empty OHLCV download")
            return {}

        universe: dict[str, pd.DataFrame] = {}
        if isinstance(raw.columns, pd.MultiIndex):
            for sym in symbols:
                try:
                    sym_df = raw.xs(sym, axis=1, level=1).dropna(how="all")
                    if len(sym_df) >= 60:
                        universe[sym] = sym_df
                except Exception:
                    pass
        elif len(symbols) == 1:
            if len(raw) >= 60:
                universe[symbols[0]] = raw

        if len(universe) < 2:
            logger.debug("Cross-sectional scoring: need at least 2 symbols")
            return {}

        # Also download SPY for relative strength
        spy_df = None
        try:
            spy = yf.download("SPY", period=history_period,
                              auto_adjust=True, progress=False)
            if not spy.empty:
                if isinstance(spy.columns, pd.MultiIndex):
                    spy.columns = spy.columns.droplevel(1)
                spy_df = spy
        except Exception:
            pass

        scorer = CrossSectionalScorer(universe, hold_days=20, spy_df=spy_df)
        # Score at the latest available date
        min_len = min(len(df) for df in universe.values())
        scores = scorer.score_at(min_len - 1)

        logger.info(
            f"Cross-sectional ranks computed for {len(scores.composite)} symbols "
            f"(factors: {len(scores.available_factors)})"
        )
        return scores.composite

    except Exception as e:
        logger.warning(f"Cross-sectional scoring failed: {e}")
        return {}


def apply_signal_decay(score: float, days_since_signal: float, half_life_days: float = 7.0) -> float:
    """Decay a score toward neutral (50) exponentially over time.

    A score of 75 (bullish) from 7 days ago decays to ~62.5 after one half-life.
    This forces the system to re-confirm signals or exit positions rather than
    holding indefinitely on stale data.

    Args:
        score: Original score (0-100, neutral=50).
        days_since_signal: Calendar days since the score was generated.
        half_life_days: Days for signal strength to halve (default: 7).

    Returns:
        Decayed score, still in [0, 100].
    """
    decay = 0.5 ** (days_since_signal / half_life_days)
    neutral = 50.0
    decayed = neutral + (score - neutral) * decay
    return round(float(_clamp(decayed)), 1)
