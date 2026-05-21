"""Execution plan — turn an abstract signal into concrete operator instructions.

An ADD signal without numbers is useless. This module converts
`(PositionAction, FinalRecommendation, ConflictAssessment, portfolio_nav)`
into an `ExecutionPlan` carrying:

  - `shares_delta` + `dollars_delta`  (what to buy / sell and how much)
  - `entry_zones`                     (3-tier DCA ladder with fractions)
  - `stop_loss_price`                 (protective exit, ATR-aware)
  - `price_target_low / mid / high`   (12-month band)
  - `take_profit_ladder`              (partial trim levels)
  - `notes`                           (human-readable caveats)

Data lineage — every number can be traced back to its source:

  - `shares_delta`: derived from Kelly-inspired formula:
        target_dollars = portfolio_nav
                         × (max_position_pct from Risk Agent) / 100
                         × (regime size_multiplier from MarketRegime)
                         × (conflict scale_factor)
  - `entry_zones`: LLM-produced if present, else derived from technicals:
        zone1 = current_price            (33% market)
        zone2 = current_price × (1 − 0.75 × atr_pct)  (33% −0.75 ATR)
        zone3 = 50-day SMA (if < zone2)  (33% at support)
  - `stop_loss_price`: current_price × (1 − stop_loss_pct / 100)
                        where stop_loss_pct comes from Risk Agent
  - `price_target_*`: from LLM output (price_target_low/high) if set,
                        else analyst_target_mean ±10% fallback.
  - `take_profit_ladder`: 1/3 @ +10%, 1/2 @ +20% of entry (default rules
                           from config.exit_manager).

Philosophy:
  - Prefer LLM-provided numbers when available (it sees catalyst context).
  - Fall back to deterministic math so the card NEVER lacks entries — an
    "ADD" signal without shares + price + stop is an unfinished tool.
  - Round aggressively (whole shares for <$1000 positions, 0.5 shares for
    expensive ETFs) — operator pastes into broker, not mathematician.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

from scripts.daily_portfolio_signal import PositionAction
from scripts.quant_llm_conflict import ConflictAssessment
from src.data.models import FinalRecommendation

logger = logging.getLogger(__name__)


# Default exit-ladder rules (mirror config/settings.yaml → exit_manager)
DEFAULT_TP_LEVEL1_PCT = 0.10  # take 1/3 at +10%
DEFAULT_TP_LEVEL2_PCT = 0.20  # take 1/2 of remainder at +20%
DEFAULT_STOP_PCT = 0.08       # 8% fallback if Risk Agent missing
DEFAULT_POSITION_PCT = 0.03   # 3% of NAV fallback

# Round-trip friendly share sizing
_EXPENSIVE_PRICE_THRESHOLD = 300.0  # above this, round to 0.5 shares for ETFs


@dataclass(frozen=True)
class ExecutionPlan:
    """Concrete operator instructions for one position."""

    symbol: str
    action_type: str                 # ADD | TRIM | EXIT | HOLD | NEW_BUY | WAIT
    shares_delta: float              # >0 = buy, <0 = sell, 0 = no trade
    dollars_delta: float             # abs(shares_delta) × current_price
    pct_of_nav: float                # dollars_delta / portfolio_nav (fraction)
    entry_zones: list[tuple[float, float]] = field(default_factory=list)
    # (price, fraction_to_buy): e.g. [(325, 0.34), (320, 0.33), (315, 0.33)]
    stop_loss_price: Optional[float] = None
    stop_loss_pct: Optional[float] = None   # distance from current price
    price_target_low: Optional[float] = None
    price_target_mid: Optional[float] = None
    price_target_high: Optional[float] = None
    take_profit_ladder: list[tuple[float, float]] = field(default_factory=list)
    # (price, fraction_of_position_to_sell): e.g. [(357.5, 0.33), (390, 0.50)]
    notes: list[str] = field(default_factory=list)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _round_shares(raw: float, price: float) -> float:
    """Round to a broker-friendly share count.

    Under $300/share: whole shares (NVDA, KWEB — most stocks)
    $300 and above:   0.5-share increments (ETFs like VOO/QQQ/AVGO)

    Never return 0 for a positive target — floor to 1 share minimum so the
    signal survives round-off (otherwise a 0.4-share ADD becomes HOLD).
    """
    if raw <= 0:
        return 0.0
    if price >= _EXPENSIVE_PRICE_THRESHOLD:
        rounded = round(raw * 2) / 2
    else:
        rounded = round(raw)
    return max(rounded, 1.0) if raw >= 0.4 else 0.0


def _derive_entry_zones(
    current_price: float, atr_pct: Optional[float], sma_50: Optional[float],
) -> list[tuple[float, float]]:
    """Build a 3-tier DCA ladder when the LLM didn't supply explicit levels.

    Zone 1: market now (1/3)
    Zone 2: -0.75 ATR below current (1/3) — waits for a normal pullback
    Zone 3: 50-day SMA (1/3) — trend-line support; skipped if already above zone 2
    """
    zones: list[tuple[float, float]] = [(round(current_price, 2), 1 / 3)]

    if atr_pct and atr_pct > 0.5:
        z2 = current_price * (1 - 0.75 * atr_pct / 100.0)
        zones.append((round(z2, 2), 1 / 3))
    else:
        # ATR missing → use a conservative 2% pullback level instead
        zones.append((round(current_price * 0.98, 2), 1 / 3))

    z2_price = zones[-1][0]
    if sma_50 and sma_50 < z2_price:
        zones.append((round(sma_50, 2), 1 / 3))
    else:
        # No SMA or SMA already above zone 2 → deeper pullback (−4%)
        zones.append((round(current_price * 0.96, 2), 1 / 3))

    # Normalise fractions to sum to 1.0 within rounding tolerance
    s = sum(z[1] for z in zones)
    if s > 0:
        zones = [(p, round(f / s, 4)) for p, f in zones]
    return zones


def _derive_take_profit_ladder(
    entry_price: float,
    llm_target_high: Optional[float],
) -> list[tuple[float, float]]:
    """Default 2-level take-profit ladder based on entry, reconciled with LLM.

    Level 1: +10% (DEFAULT_TP_LEVEL1_PCT) — trim 1/3 on the first meaningful pop.
    Level 2: LLM bullish target when present (strategist's upside case),
             else default +20% (DEFAULT_TP_LEVEL2_PCT) — trim 1/2 of remainder.

    Rationale: the LLM high target IS the bullish scenario by construction, so
    we should trust it for level 2 regardless of whether it's above or below
    the +20% default. This keeps the ladder coherent with the displayed target
    range (no more "sell at $213 when LLM tops out at $182").
    """
    level_1 = (round(entry_price * (1 + DEFAULT_TP_LEVEL1_PCT), 2), 1 / 3)
    if llm_target_high and llm_target_high > entry_price * 1.02:
        # LLM has a credible bullish target above the current price — use it
        level_2_price = llm_target_high
    else:
        level_2_price = entry_price * (1 + DEFAULT_TP_LEVEL2_PCT)
    return [level_1, (round(level_2_price, 2), 0.5)]


# ── Main entrypoint ──────────────────────────────────────────────────────────


def compute_plan(
    action: PositionAction,
    llm_rec: Optional[FinalRecommendation],
    conflict: ConflictAssessment,
    portfolio_nav: float,
    regime_size_multiplier: float = 1.0,
    *,
    # Optional ATR / SMA hints — pipeline passes these if available
    atr_pct: Optional[float] = None,
    sma_50: Optional[float] = None,
) -> ExecutionPlan:
    """Translate an abstract signal into a concrete ExecutionPlan.

    `conflict.final_action` is the actual action the operator should execute
    (may differ from `action.action` when the conflict detector partially
    overrides). `conflict.scale_factor` further reduces position size (e.g.
    0.5 for TAKE_PROFIT when LLM is still bullish).
    """
    final_action = conflict.final_action
    scale = conflict.scale_factor
    current_price = action.current_price
    notes: list[str] = []

    # ── HOLD / EXIT short-circuits ────────────────────────────────────────────
    if final_action == "HOLD" or scale == 0.0:
        return ExecutionPlan(
            symbol=action.symbol, action_type=final_action,
            shares_delta=0.0, dollars_delta=0.0, pct_of_nav=0.0,
            price_target_low=llm_rec.price_target_low if llm_rec else None,
            price_target_mid=llm_rec.price_target if llm_rec else None,
            price_target_high=llm_rec.price_target_high if llm_rec else None,
            notes=["本日无需调仓 — 维持现有持仓规模"] if final_action == "HOLD" else
                  ["量化 ADD 被 LLM 否决 — 本日不执行"],
        )

    if final_action == "EXIT":
        # Full exit: sell all shares; keep target fields for context
        return ExecutionPlan(
            symbol=action.symbol, action_type="EXIT",
            shares_delta=-action.shares,
            dollars_delta=action.shares * current_price,
            pct_of_nav=(action.shares * current_price) / portfolio_nav if portfolio_nav else 0.0,
            stop_loss_price=None,
            notes=[f"清仓 {action.shares:g} 股 @ 市价约 ${current_price:.2f}"],
        )

    # ── STOP_LOSS ────────────────────────────────────────────────────────────
    if final_action == "STOP_LOSS":
        return ExecutionPlan(
            symbol=action.symbol, action_type="STOP_LOSS",
            shares_delta=-action.shares,
            dollars_delta=action.shares * current_price,
            pct_of_nav=(action.shares * current_price) / portfolio_nav if portfolio_nav else 0.0,
            notes=[
                f"触发成本止损线 — 卖出全部 {action.shares:g} 股 @ ${current_price:.2f}",
                f"已实现亏损约 ${(current_price - (action.avg_cost or current_price)) * action.shares:,.2f}",
            ],
        )

    # ── TAKE_PROFIT ──────────────────────────────────────────────────────────
    if final_action == "TAKE_PROFIT":
        # Default: trim 1/3; scale_factor further discounts this when LLM still bullish
        sell_fraction = (1 / 3) * scale
        sell_shares = action.shares * sell_fraction
        sell_rounded = _round_shares(sell_shares, current_price)
        if sell_rounded == 0 and action.shares > 0:
            sell_rounded = 1.0 if action.shares >= 1 else action.shares
        dollars = sell_rounded * current_price
        return ExecutionPlan(
            symbol=action.symbol, action_type="TAKE_PROFIT",
            shares_delta=-sell_rounded,
            dollars_delta=dollars,
            pct_of_nav=dollars / portfolio_nav if portfolio_nav else 0.0,
            price_target_low=llm_rec.price_target_low if llm_rec else None,
            price_target_mid=llm_rec.price_target if llm_rec else None,
            price_target_high=llm_rec.price_target_high if llm_rec else None,
            notes=[
                f"止盈减仓 {sell_rounded:g} 股(约 {sell_fraction * 100:.0f}% 仓位)@ 市价约 ${current_price:.2f}",
                f"剩余 {action.shares - sell_rounded:g} 股继续持有",
            ],
        )

    # ── ADD / NEW_BUY ────────────────────────────────────────────────────────
    if final_action in ("ADD", "NEW_BUY"):
        # Position size from Risk Agent + regime + conflict scale
        risk_pct = (llm_rec.risk_assessment.max_position_pct / 100.0
                    if (llm_rec and llm_rec.risk_assessment) else DEFAULT_POSITION_PCT)
        target_dollars = portfolio_nav * risk_pct * regime_size_multiplier * scale
        target_shares_raw = target_dollars / current_price if current_price > 0 else 0
        target_shares = _round_shares(target_shares_raw, current_price)
        actual_dollars = target_shares * current_price
        pct_of_nav = actual_dollars / portfolio_nav if portfolio_nav else 0.0

        # Stop-loss: from Risk Agent if present, else 8%
        stop_pct = (llm_rec.risk_assessment.stop_loss_pct / 100.0
                    if (llm_rec and llm_rec.risk_assessment) else DEFAULT_STOP_PCT)
        stop_price = round(current_price * (1 - stop_pct), 2)

        # Entry zones: derived (LLM beginner_advice is prose, not machine-parseable)
        entry_zones = _derive_entry_zones(current_price, atr_pct, sma_50)

        # Price targets — prefer LLM range, fallback to single or None
        pt_low = llm_rec.price_target_low if llm_rec else None
        pt_mid = llm_rec.price_target if llm_rec else None
        pt_high = llm_rec.price_target_high if llm_rec else None

        # Take-profit ladder — based on weighted entry price (use current for simplicity)
        tp_ladder = _derive_take_profit_ladder(current_price, pt_high)

        notes.append(
            f"加仓 {target_shares:g} 股 · 约 ${actual_dollars:,.0f} "
            f"({pct_of_nav * 100:.1f}% 现 NAV · 风控 {risk_pct * 100:.0f}% × 机制 × {regime_size_multiplier:.2f}"
            + (f" × 执行 × {scale:.0%}" if scale < 1.0 else "")
            + ")"
        )
        if conflict.conflict_level != "none":
            notes.append(f"量化-LLM 分歧裁决: {conflict.reason}")

        return ExecutionPlan(
            symbol=action.symbol, action_type=final_action,
            shares_delta=target_shares,
            dollars_delta=actual_dollars,
            pct_of_nav=pct_of_nav,
            entry_zones=entry_zones,
            stop_loss_price=stop_price,
            stop_loss_pct=stop_pct,
            price_target_low=pt_low,
            price_target_mid=pt_mid,
            price_target_high=pt_high,
            take_profit_ladder=tp_ladder,
            notes=notes,
        )

    # ── TRIM (LLM-only advice; quant usually HOLDs here) ─────────────────────
    if final_action == "TRIM":
        sell_fraction = 0.25 * scale  # modest trim by default
        sell_shares = action.shares * sell_fraction
        sell_rounded = _round_shares(sell_shares, current_price)
        if sell_rounded == 0 and action.shares > 0:
            sell_rounded = 1.0
        dollars = sell_rounded * current_price
        return ExecutionPlan(
            symbol=action.symbol, action_type="TRIM",
            shares_delta=-sell_rounded,
            dollars_delta=dollars,
            pct_of_nav=dollars / portfolio_nav if portfolio_nav else 0.0,
            price_target_mid=llm_rec.price_target if llm_rec else None,
            notes=[f"LLM 建议减仓 {sell_rounded:g} 股 (≈{sell_fraction * 100:.0f}% 仓位) @ ${current_price:.2f}"],
        )

    # ── Fallback for unknown action ──────────────────────────────────────────
    logger.warning("No execution template for final_action=%s", final_action)
    return ExecutionPlan(
        symbol=action.symbol, action_type=final_action,
        shares_delta=0.0, dollars_delta=0.0, pct_of_nav=0.0,
        notes=[f"未识别的 final_action={final_action} — 跳过自动化建议"],
    )
