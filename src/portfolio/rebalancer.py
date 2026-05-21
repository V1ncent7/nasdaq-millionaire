"""Portfolio rebalancer — regime-aware allocation recommendations.

Integrates:
  - src/data/quant_score.py   → per-stock quant scores
  - src/data/regime.py        → market regime for weight shifting
  - src/ml/portfolio.py       → mean-variance optimizer
  - src/risk/position_sizer.py → per-stock sizing
  - src/risk/stress_test.py   → scenario analysis (extended to portfolio)
  - src/portfolio/composition.py → correlation & concentration checks
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Regime → cash / equity allocation bias ────────────────────────────────────
_REGIME_EQUITY_TARGET: dict[str, float] = {
    "BULL":       0.90,   # Deploy aggressively in bull markets
    "RECOVERY":   0.80,   # Recovering — add with moderate conviction
    "RANGING":    0.70,   # Sideways — stay balanced
    "CORRECTION": 0.60,   # Pullback — hold cash for opportunity
    "BEAR":       0.50,   # Capital preservation, selective only
}

# Signal → raw weight multiplier
_SIGNAL_BASE: dict[str, float] = {
    "STRONG_BUY":  1.00,
    "BUY":         0.75,
    "HOLD":        0.40,
    "SELL":        0.10,
    "STRONG_SELL": 0.00,
}


@dataclass(frozen=True)
class RebalanceAction:
    """Single position action recommendation."""
    symbol: str
    current_shares: float
    current_weight_pct: float
    target_weight_pct: float
    delta_weight_pct: float
    action: str             # "ADD", "TRIM", "EXIT", "OPEN", "HOLD"
    shares_delta: int       # Positive=buy, negative=sell
    dollar_delta: float
    rationale: str


@dataclass
class RebalanceResult:
    """Full rebalancing recommendation."""
    regime: str
    regime_score: float
    equity_target_pct: float
    current_equity_pct: float
    actions: list[RebalanceAction]
    portfolio_stress: dict[str, float]  # scenario_name → portfolio impact %
    cash_deploy_suggestion: float       # Dollar amount to deploy
    warnings: list[str] = field(default_factory=list)

    @property
    def has_actions(self) -> bool:
        return any(a.action != "HOLD" for a in self.actions)


def _score_to_signal(score: float) -> str:
    if score >= 68:
        return "STRONG_BUY"
    if score >= 55:
        return "BUY"
    if score >= 45:
        return "HOLD"
    if score >= 35:
        return "SELL"
    return "STRONG_SELL"


def compute_rebalance(
    holdings: dict[str, float],
    prices: dict[str, float],
    quant_scores: dict[str, float],
    sectors: dict[str, str],
    betas: dict[str, float],
    regime: str = "RANGING",
    regime_score: float = 0.0,
    cash_balance: float = 0.0,
    max_position_pct: float = 20.0,
    portfolio_nav: float = 100_000.0,
) -> RebalanceResult:
    """Compute regime-aware rebalancing recommendations.

    Args:
        holdings: {symbol: shares}
        prices: {symbol: current_price}
        quant_scores: {symbol: overall_score (0-100)}
        sectors: {symbol: sector_name}
        betas: {symbol: market_beta}
        regime: Market regime from detect_market_regime()
        regime_score: Regime conviction score (-100 to +100)
        cash_balance: Available cash
        max_position_pct: Maximum single position weight
        portfolio_nav: Total portfolio value including cash

    Returns:
        RebalanceResult with per-position actions and portfolio stress.
    """
    # Market values
    market_values = {
        sym: holdings.get(sym, 0) * prices.get(sym, 0)
        for sym in set(list(holdings.keys()) + list(quant_scores.keys()))
        if prices.get(sym, 0) > 0
    }
    total_equity = sum(mv for mv in market_values.values() if mv > 0)
    total_account = total_equity + cash_balance

    # Current weights
    current_weights = {
        sym: mv / total_equity * 100 if total_equity > 0 else 0
        for sym, mv in market_values.items()
    }

    # Regime-based equity target
    equity_target = _REGIME_EQUITY_TARGET.get(regime, 0.70)
    current_equity_pct = total_equity / total_account * 100 if total_account > 0 else 0

    # ── Signal-weighted target allocation ─────────────────────────────────
    raw_scores: dict[str, float] = {}
    for sym, qs in quant_scores.items():
        signal = _score_to_signal(qs)
        base = _SIGNAL_BASE[signal]
        raw_scores[sym] = base * math.sqrt(qs / 100.0)

    total_raw = sum(raw_scores.values()) or 1.0
    # Normalize → cap → re-normalize
    norm1 = {s: v / total_raw * 100 for s, v in raw_scores.items()}
    capped = {s: min(v, max_position_pct) for s, v in norm1.items()}
    total_capped = sum(capped.values()) or 1.0
    target_weights = {s: v / total_capped * 100 for s, v in capped.items()}

    # ── Per-position actions ──────────────────────────────────────────────
    all_symbols = sorted(
        set(list(holdings.keys()) + list(quant_scores.keys())),
    )
    actions: list[RebalanceAction] = []

    for sym in all_symbols:
        curr_shares = holdings.get(sym, 0)
        curr_w = current_weights.get(sym, 0)
        tgt_w = target_weights.get(sym, 0)
        delta_w = tgt_w - curr_w
        price = prices.get(sym, 0)
        qs = quant_scores.get(sym, 50)
        signal = _score_to_signal(qs)

        # Dollar delta for rebalance
        dollar_delta = (tgt_w - curr_w) / 100 * total_equity
        shares_delta = int(dollar_delta / price) if price > 0 else 0

        # Determine action
        if curr_shares <= 0 and tgt_w > 3:
            action = "OPEN"
            rationale = f"{signal} (quant={qs:.0f}) — initiate position"
        elif tgt_w < 1 and curr_shares > 0:
            action = "EXIT"
            shares_delta = -int(curr_shares)
            dollar_delta = -curr_shares * price
            rationale = f"{signal} — close position"
        elif delta_w > 3:
            action = "ADD"
            rationale = f"Underweight by {delta_w:.1f}pp — {signal}"
        elif delta_w < -3:
            action = "TRIM"
            rationale = f"Overweight by {abs(delta_w):.1f}pp — {signal}"
        else:
            action = "HOLD"
            rationale = f"Near target weight — {signal}"

        actions.append(RebalanceAction(
            symbol=sym,
            current_shares=curr_shares,
            current_weight_pct=round(curr_w, 2),
            target_weight_pct=round(tgt_w, 2),
            delta_weight_pct=round(delta_w, 2),
            action=action,
            shares_delta=shares_delta,
            dollar_delta=round(dollar_delta, 2),
            rationale=rationale,
        ))

    # Sort: actions first, then by absolute delta
    actions.sort(key=lambda a: (
        0 if a.action in ("OPEN", "ADD") else
        1 if a.action in ("TRIM", "EXIT") else 2,
        -abs(a.delta_weight_pct),
    ))

    # ── Portfolio-level stress test ───────────────────────────────────────
    from src.risk.stress_test import _SCENARIOS
    portfolio_stress: dict[str, float] = {}

    for scenario in _SCENARIOS:
        total_impact = 0.0
        for sym, mv in market_values.items():
            if mv <= 0:
                continue
            w = mv / total_equity if total_equity > 0 else 0
            beta = betas.get(sym, 1.0)
            sec = sectors.get(sym, "Unknown")
            market_impact = scenario["market_decline_pct"] * beta
            sector_premium = scenario.get("sector_overrides", {}).get(sec, 0)
            total_impact += (market_impact + sector_premium) * w
        portfolio_stress[scenario["name"]] = round(total_impact * 100, 2)

    # ── Cash deployment suggestion ────────────────────────────────────────
    # In bull/recovery, suggest deploying more cash
    deploy_pct = {
        "BULL":       0.60,
        "RECOVERY":   0.50,
        "RANGING":    0.40,
        "CORRECTION": 0.30,
        "BEAR":       0.20,
    }.get(regime, 0.40)
    cash_deploy = cash_balance * deploy_pct

    # Warnings
    warnings: list[str] = []
    if current_equity_pct > equity_target * 100 + 10:
        warnings.append(
            f"Equity allocation ({current_equity_pct:.0f}%) exceeds "
            f"regime target ({equity_target*100:.0f}%) — consider taking profits"
        )
    worst_scenario = min(portfolio_stress.values()) if portfolio_stress else 0
    if worst_scenario < -25:
        warnings.append(
            f"Worst-case stress scenario: {worst_scenario:.1f}% portfolio loss — "
            f"consider hedging"
        )

    return RebalanceResult(
        regime=regime,
        regime_score=regime_score,
        equity_target_pct=round(equity_target * 100, 1),
        current_equity_pct=round(current_equity_pct, 1),
        actions=actions,
        portfolio_stress=portfolio_stress,
        cash_deploy_suggestion=round(cash_deploy, 2),
        warnings=warnings,
    )
