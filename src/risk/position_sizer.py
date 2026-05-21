"""Position Sizing — Kelly Criterion, volatility-adjusted, and fixed-risk methods.

Institutional-grade position sizing that replaces the simplistic
percentage-of-NAV approach in signal_router.py.

Usage:
    from src.risk.position_sizer import compute_position_size

    rec = compute_position_size(
        portfolio_nav=500_000,
        current_price=185.0,
        confidence=0.82,
        atr_pct=0.018,     # 1.8% daily ATR
        win_rate=0.56,
        avg_win_pct=0.05,
        avg_loss_pct=0.03,
    )
    # rec.shares, rec.dollar_value, rec.adjusted_fraction
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PositionSizeRecommendation:
    """Immutable position sizing output."""
    method: str
    kelly_fraction: float        # Raw full-Kelly (informational)
    half_kelly_fraction: float   # Half-Kelly fraction
    vol_adjusted_fraction: float # Volatility-equalised fraction
    fixed_risk_fraction: float   # Risk-budget-limited fraction
    raw_fraction: float          # min(half_kelly, vol_adj, fixed_risk)
    adjusted_fraction: float     # After confidence scaling + hard ceiling
    shares: int                  # Concrete share count
    dollar_value: float          # Position value in dollars
    reasoning: str


def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Full Kelly fraction: f* = (p × b - q) / b.

    Args:
        win_rate: Historical fraction of winning trades (0-1).
        avg_win:  Average win size (fraction of capital, e.g. 0.05 = 5%).
        avg_loss: Average loss size (fraction of capital, positive number).

    Returns:
        Kelly fraction clamped to [0, 1].
    """
    if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0
    b = abs(avg_win / avg_loss)   # payoff ratio
    q = 1.0 - win_rate
    f_star = (win_rate * b - q) / b
    return max(0.0, min(f_star, 1.0))


def compute_position_size(
    portfolio_nav: float,
    current_price: float,
    confidence: float,
    atr_pct: float,
    win_rate: float = 0.55,
    avg_win_pct: float = 0.05,
    avg_loss_pct: float = 0.03,
    max_position_pct: float = 10.0,
    max_loss_per_trade_pct: float = 1.0,
    target_portfolio_vol: float = 0.15,
    assumed_positions: int = 10,
    stop_atr_multiplier: float = 2.0,
) -> PositionSizeRecommendation:
    """Multi-method position sizer — takes the minimum of three methods.

    Methods:
      1. **Half-Kelly**: edge-based sizing, halved for safety.
      2. **Volatility-adjusted**: each position contributes equal vol to portfolio.
      3. **Fixed-risk**: size so that a 2×ATR stop-loss equals max_loss_per_trade_pct.

    The three fractions are compared and the smallest is used.  The result is
    then scaled by a confidence factor (high confidence → full size).

    Args:
        portfolio_nav:        Total portfolio value in dollars.
        current_price:        Current stock price.
        confidence:           Signal confidence from FinalRecommendation (0-1).
        atr_pct:              ATR as fraction of price (e.g. 0.018 = 1.8%).
        win_rate:             Historical win rate from backtest (default 0.55).
        avg_win_pct:          Average winning trade return (default 5%).
        avg_loss_pct:         Average losing trade magnitude (default 3%).
        max_position_pct:     Hard cap on position size as % of NAV (default 10%).
        max_loss_per_trade_pct: Maximum acceptable loss per trade as % of NAV (default 1%).
        target_portfolio_vol: Target annualised portfolio volatility (default 15%).
        assumed_positions:    Number of simultaneous positions for vol budget (default 10,
                              reflecting a focused concentrated portfolio rather than
                              the previous 20 which under-sized every position by √2).
        stop_atr_multiplier:  ATR multiplier for stop-loss distance (default 2×).

    Returns:
        PositionSizeRecommendation with per-method fractions and final sizing.
    """
    if portfolio_nav <= 0 or current_price <= 0:
        return PositionSizeRecommendation(
            method="fallback",
            kelly_fraction=0.0,
            half_kelly_fraction=0.0,
            vol_adjusted_fraction=0.0,
            fixed_risk_fraction=0.05,
            raw_fraction=0.05,
            adjusted_fraction=0.05,
            shares=int(portfolio_nav * 0.05 / current_price) if current_price > 0 else 0,
            dollar_value=portfolio_nav * 0.05,
            reasoning="Fallback 5% — invalid portfolio_nav or price",
        )

    # ── Method 1: Half-Kelly ─────────────────────────────────────────────────
    full_kelly = kelly_criterion(win_rate, avg_win_pct, avg_loss_pct)
    half_kelly = full_kelly * 0.5  # Half-Kelly is standard institutional practice

    # ── Method 2: Volatility-adjusted ────────────────────────────────────────
    # Each position contributes equally to portfolio annualised volatility.
    # position_weight = target_vol / (stock_annualised_vol × sqrt(n_positions))
    # where stock_annualised_vol ≈ atr_pct × sqrt(252)
    atr_annualised = atr_pct * math.sqrt(252) if atr_pct > 0 else 0.20
    vol_adjusted = (
        target_portfolio_vol / (atr_annualised * math.sqrt(assumed_positions))
        if atr_annualised > 0 else 0.05
    )

    # ── Method 3: Fixed-risk ─────────────────────────────────────────────────
    # Position size such that: position_weight × stop_distance = max_loss_budget
    # stop_distance = stop_atr_multiplier × atr_pct
    stop_distance = stop_atr_multiplier * atr_pct if atr_pct > 0 else 0.04
    fixed_risk = (
        (max_loss_per_trade_pct / 100.0) / stop_distance
        if stop_distance > 0 else 0.05
    )

    # ── Aggregate: minimum of the three methods ───────────────────────────────
    raw_fraction = min(half_kelly, vol_adjusted, fixed_risk)

    # Clamp to a sensible floor so we don't generate 0-share orders
    raw_fraction = max(raw_fraction, 0.005)

    # ── Confidence scaling ────────────────────────────────────────────────────
    # Maps confidence [0, 1] → scale factor [0.5, 1.0]
    # Low confidence → half-size; full confidence → full size
    confidence_scale = 0.5 + 0.5 * max(0.0, min(confidence, 1.0))
    adjusted_fraction = raw_fraction * confidence_scale

    # ── Hard ceiling ─────────────────────────────────────────────────────────
    adjusted_fraction = min(adjusted_fraction, max_position_pct / 100.0)
    adjusted_fraction = max(adjusted_fraction, 0.0)

    dollar_value = portfolio_nav * adjusted_fraction
    shares = int(dollar_value / current_price)

    reasoning = (
        f"Kelly={full_kelly:.3f} → half={half_kelly:.3f} | "
        f"VolAdj={vol_adjusted:.3f} (ATR_ann={atr_annualised:.2f}) | "
        f"FixedRisk={fixed_risk:.3f} (stop={stop_distance:.2%}) | "
        f"raw=min={raw_fraction:.3f} × conf_scale={confidence_scale:.2f} "
        f"→ {adjusted_fraction:.3f} ({adjusted_fraction * 100:.1f}% of NAV "
        f"= ${dollar_value:,.0f} = {shares} shares)"
    )

    logger.debug("Position sizing: %s", reasoning)

    return PositionSizeRecommendation(
        method="min(half_kelly, vol_adjusted, fixed_risk)",
        kelly_fraction=round(full_kelly, 4),
        half_kelly_fraction=round(half_kelly, 4),
        vol_adjusted_fraction=round(vol_adjusted, 4),
        fixed_risk_fraction=round(fixed_risk, 4),
        raw_fraction=round(raw_fraction, 4),
        adjusted_fraction=round(adjusted_fraction, 4),
        shares=shares,
        dollar_value=round(dollar_value, 2),
        reasoning=reasoning,
    )
