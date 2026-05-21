"""Exit Manager — dynamic exit recommendations for open positions.

Pure function module (no DB, no async). Computes ATR trailing stops,
time stops, profit ladders, and IV crush exits.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

import pandas as pd

from src.data.models import ExitRecommendation, TechnicalIndicators

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PositionContext:
    """Immutable context for an open position."""
    symbol: str
    entry_price: float
    entry_date: str  # ISO date string (YYYY-MM-DD)
    entry_atr_pct: Optional[float] = None  # ATR% at entry for IV crush comparison
    max_hold_days: int = 60
    min_return_for_hold: float = 0.05  # 5% — exit if below this after max_hold_days


def compute_exit_recommendation(
    position: PositionContext,
    current_price: float,
    history_df: pd.DataFrame,
    technicals: TechnicalIndicators,
    atr_trailing_multiplier: float = 2.0,
    profit_take_1: float = 0.10,
    profit_take_2: float = 0.20,
    iv_crush_threshold: float = 0.60,
) -> Optional[ExitRecommendation]:
    """Compute dynamic exit recommendation for an open position.

    Parameters
    ----------
    position : PositionContext
        Position entry details.
    current_price : float
        Current market price.
    history_df : pd.DataFrame
        Recent OHLCV data (30+ bars).
    technicals : TechnicalIndicators
        Current technical indicators (needs atr_14, atr_pct).
    atr_trailing_multiplier : float
        ATR multiplier for trailing stop (default 2.0).
    profit_take_1 : float
        First profit target as fraction (default 0.10 = +10%).
    profit_take_2 : float
        Second profit target as fraction (default 0.20 = +20%).
    iv_crush_threshold : float
        ATR% must drop below this fraction of entry ATR% to trigger IV crush exit.

    Returns
    -------
    ExitRecommendation or None on failure.
    """
    try:
        if history_df is None or len(history_df) < 5:
            return None

        # --- Hold days ---
        try:
            entry_dt = datetime.strptime(position.entry_date, "%Y-%m-%d").date()
            hold_days = (date.today() - entry_dt).days
        except (ValueError, TypeError):
            hold_days = 0

        # --- Unrealized PnL ---
        if position.entry_price <= 0:
            return None
        unrealized_pnl_pct = (current_price - position.entry_price) / position.entry_price

        # --- Trailing Stop (2× ATR below recent 20-bar high) ---
        atr = technicals.atr_14
        if atr is None or atr <= 0:
            # Fallback: use 2% of price as ATR proxy
            atr = current_price * 0.02

        high_col = "High"
        if high_col in history_df.columns:
            high_series = history_df[high_col]
            if hasattr(high_series, "columns"):
                high_series = high_series.iloc[:, 0]
            recent_high = float(high_series.iloc[-20:].max()) if len(history_df) >= 20 else float(high_series.max())
        else:
            recent_high = current_price

        trailing_stop_price = recent_high - (atr_trailing_multiplier * atr)
        trailing_stop_price = max(trailing_stop_price, 0.0)  # Floor at 0
        trailing_stop_pct = (current_price - trailing_stop_price) / current_price if current_price > 0 else 0.0

        # --- Time Stop ---
        time_stop_triggered = (
            hold_days > position.max_hold_days
            and unrealized_pnl_pct < position.min_return_for_hold
        )

        # --- Profit Ladder ---
        if unrealized_pnl_pct >= profit_take_2:
            profit_take_level = "FULL"
        elif unrealized_pnl_pct >= profit_take_1:
            profit_take_level = "PARTIAL_THIRD"
        else:
            profit_take_level = "NONE"

        # --- IV Crush Exit ---
        iv_crush_exit = False
        current_atr_pct = technicals.atr_pct
        if position.entry_atr_pct and current_atr_pct:
            iv_crush_exit = current_atr_pct < (iv_crush_threshold * position.entry_atr_pct)

        # --- Recommendation Logic ---
        reasons: list[str] = []

        if current_price <= trailing_stop_price:
            recommendation = "EXIT"
            reasons.append(
                f"Price ${current_price:.2f} breached trailing stop ${trailing_stop_price:.2f} "
                f"({atr_trailing_multiplier}x ATR below {hold_days}d high ${recent_high:.2f})"
            )
        elif time_stop_triggered:
            recommendation = "EXIT"
            reasons.append(
                f"Time stop: held {hold_days}d > {position.max_hold_days}d max with only "
                f"{unrealized_pnl_pct:.1%} return (threshold: {position.min_return_for_hold:.0%})"
            )
        elif profit_take_level == "FULL":
            recommendation = "TAKE_PARTIAL"
            reasons.append(
                f"Profit target reached: +{unrealized_pnl_pct:.1%} exceeds {profit_take_2:.0%} level. "
                f"Consider booking 50% and moving stop to breakeven ${position.entry_price:.2f}"
            )
        elif profit_take_level == "PARTIAL_THIRD":
            recommendation = "TIGHTEN_STOP"
            reasons.append(
                f"First profit target hit: +{unrealized_pnl_pct:.1%} exceeds {profit_take_1:.0%}. "
                f"Consider booking 1/3 and tightening stop to ${trailing_stop_price:.2f}"
            )
        elif iv_crush_exit:
            recommendation = "TAKE_PARTIAL"
            reasons.append(
                f"IV crush detected: current ATR% {current_atr_pct:.2%} is "
                f"{(current_atr_pct / position.entry_atr_pct):.0%} of entry ATR% "
                f"{position.entry_atr_pct:.2%} (threshold: {iv_crush_threshold:.0%}). "
                f"Volatility contraction may limit further upside"
            )
        else:
            recommendation = "HOLD"
            reasons.append(
                f"No exit trigger. Stop at ${trailing_stop_price:.2f} "
                f"({trailing_stop_pct:.1%} below current). PnL: {unrealized_pnl_pct:+.1%} "
                f"over {hold_days}d"
            )

        return ExitRecommendation(
            symbol=position.symbol,
            entry_price=position.entry_price,
            entry_date=position.entry_date,
            current_price=current_price,
            entry_atr_pct=position.entry_atr_pct,
            trailing_stop_price=round(trailing_stop_price, 2),
            trailing_stop_pct=round(trailing_stop_pct, 4),
            time_stop_triggered=time_stop_triggered,
            profit_take_level=profit_take_level,
            iv_crush_exit=iv_crush_exit,
            hold_days=hold_days,
            unrealized_pnl_pct=round(unrealized_pnl_pct, 4),
            recommendation=recommendation,
            reasoning="; ".join(reasons),
        )

    except Exception as exc:
        logger.warning("Exit recommendation failed for %s: %s", position.symbol, exc)
        return None
