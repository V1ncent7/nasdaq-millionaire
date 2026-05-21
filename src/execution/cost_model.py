"""Transaction Cost Model — slippage estimation and commission modeling.

Implements a simplified Kyle's Lambda model for market impact estimation.
Used in backtesting to replace hardcoded 10bps with dynamic estimates.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CostEstimate:
    """Immutable transaction cost estimate."""
    commission_pct: float       # Flat commission per side (fraction, not %)
    slippage_pct: float         # Estimated market impact per side (fraction)
    total_round_trip_pct: float  # 2 × (commission + slippage)
    effective_tc_bps: float     # Total round-trip in basis points


def estimate_transaction_cost(
    symbol: str,
    avg_volume: float,
    position_size_shares: float,
    current_price: float,
    atr_pct: Optional[float] = None,
    broker_commission_bps: float = 1.0,
    max_adv_participation: float = 0.10,
) -> CostEstimate:
    """Estimate transaction costs using simplified Kyle's Lambda model.

    Parameters
    ----------
    symbol : str
        Ticker symbol (for logging).
    avg_volume : float
        Average daily volume in shares.
    position_size_shares : float
        Number of shares to trade.
    current_price : float
        Current price per share.
    atr_pct : float, optional
        Average True Range as fraction of price (e.g. 0.02 = 2%).
        Defaults to 0.02 if not provided.
    broker_commission_bps : float
        Broker commission per side in basis points (default 1.0 bps).
    max_adv_participation : float
        Maximum assumed fraction of ADV per trade (default 10%).

    Returns
    -------
    CostEstimate with commission, slippage, and total round-trip cost.
    """
    # Sanity checks
    if avg_volume <= 0 or current_price <= 0:
        # Fallback to conservative default
        return CostEstimate(
            commission_pct=broker_commission_bps / 10000,
            slippage_pct=0.001,  # 10bps slippage default
            total_round_trip_pct=0.002 + 2 * broker_commission_bps / 10000,
            effective_tc_bps=20.0 + 2 * broker_commission_bps,
        )

    # Commission (per side)
    commission_per_side = broker_commission_bps / 10000  # Convert bps to fraction

    # Participation rate: fraction of daily volume we're consuming
    effective_adv = avg_volume * max_adv_participation
    participation_rate = min(position_size_shares / effective_adv, 1.0) if effective_adv > 0 else 1.0

    # Volatility proxy for market impact
    vol = atr_pct if atr_pct and atr_pct > 0 else 0.02

    # Kyle's Lambda simplified: impact ∝ participation_rate × volatility
    # The 0.5 coefficient is empirically calibrated for US large-cap equities
    slippage_per_side = participation_rate * 0.5 * vol

    # Floor at 1 bps for liquid names, cap at 100 bps
    slippage_per_side = max(slippage_per_side, 0.0001)
    slippage_per_side = min(slippage_per_side, 0.01)

    # Total round-trip
    total_rt = 2 * (commission_per_side + slippage_per_side)
    effective_bps = total_rt * 10000

    return CostEstimate(
        commission_pct=round(commission_per_side, 6),
        slippage_pct=round(slippage_per_side, 6),
        total_round_trip_pct=round(total_rt, 6),
        effective_tc_bps=round(effective_bps, 2),
    )


def estimate_backtest_cost(
    avg_volume: float,
    current_price: float,
    atr_pct: Optional[float] = None,
    portfolio_allocation_pct: float = 5.0,
    portfolio_nav: float = 100_000,
    broker_commission_bps: float = 1.0,
) -> float:
    """Convenience function for backtesting: returns round-trip cost in bps.

    Estimates position size from allocation %, then computes transaction cost.
    """
    position_value = portfolio_nav * (portfolio_allocation_pct / 100.0)
    if current_price > 0:
        position_shares = position_value / current_price
    else:
        position_shares = 0

    estimate = estimate_transaction_cost(
        symbol="backtest",
        avg_volume=avg_volume,
        position_size_shares=position_shares,
        current_price=current_price,
        atr_pct=atr_pct,
        broker_commission_bps=broker_commission_bps,
    )
    return estimate.effective_tc_bps
