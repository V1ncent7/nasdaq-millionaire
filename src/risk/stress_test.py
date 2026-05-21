"""Scenario Stress Testing — adversarial scenario analysis for portfolio risk.

Computes estimated impact of predefined market scenarios on a given stock,
factoring in beta, sector exposure, and leverage.
"""
from __future__ import annotations

import logging
from typing import Optional

from src.data.models import StressTestResult, StressTestScenario

logger = logging.getLogger(__name__)

# Predefined stress scenarios
_SCENARIOS: list[dict] = [
    {
        "name": "Rate Spike +100bp",
        "description": "Sudden 100bp rate increase, hitting growth/duration-sensitive names hardest",
        "rate_shock_bps": 100,
        "market_decline_pct": -0.08,
        "sector_overrides": {"Technology": -0.05, "Real Estate": -0.08, "Utilities": -0.06},
    },
    {
        "name": "Mild Recession",
        "description": "Moderate economic contraction with 20% broad market decline",
        "rate_shock_bps": -50,
        "market_decline_pct": -0.20,
        "sector_overrides": {"Consumer Cyclical": -0.08, "Consumer Discretionary": -0.08},
    },
    {
        "name": "Deep Recession",
        "description": "Severe recession with 35% drawdown, credit stress, earnings collapse",
        "rate_shock_bps": -100,
        "market_decline_pct": -0.35,
        "sector_overrides": {"Financial Services": -0.10, "Financials": -0.10},
    },
    {
        "name": "Tech Selloff",
        "description": "Rotation out of tech/growth into value, 30% tech correction",
        "rate_shock_bps": 0,
        "market_decline_pct": -0.15,
        "sector_overrides": {
            "Technology": -0.15, "Information Technology": -0.15,
            "Communication Services": -0.10,
        },
    },
    {
        "name": "Stagflation",
        "description": "High inflation + stagnant growth, rates spike with no growth offset",
        "rate_shock_bps": 200,
        "market_decline_pct": -0.15,
        "sector_overrides": {"Consumer Defensive": 0.03, "Energy": 0.05},
    },
    {
        "name": "Black Swan",
        "description": "Unforeseen systemic event with 40% market crash and VIX spike",
        "rate_shock_bps": 0,
        "market_decline_pct": -0.40,
        "sector_overrides": {},
    },
]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def compute_stress_test(
    symbol: str,
    current_price: float,
    sector: str,
    beta: float,
    debt_to_equity: Optional[float] = None,
    max_position_pct: float = 5.0,
    portfolio_nav: float = 100_000,
) -> Optional[StressTestResult]:
    """Compute stress test for a symbol across predefined scenarios.

    Parameters
    ----------
    symbol : str
        Ticker symbol.
    current_price : float
        Current stock price.
    sector : str
        Company sector (from FundamentalData).
    beta : float
        Market beta (from FundamentalData).
    debt_to_equity : float, optional
        Debt/equity ratio for leverage amplification.
    max_position_pct : float
        Maximum portfolio allocation for risk budget calculation.
    portfolio_nav : float
        Total portfolio value for dollar-amount risk.

    Returns
    -------
    StressTestResult or None on failure.
    """
    try:
        if current_price <= 0:
            return None

        # Leverage amplifier: higher D/E increases downside sensitivity
        leverage_amp = 1.0
        if debt_to_equity is not None and debt_to_equity > 0:
            leverage_amp = 1.0 + _clamp(debt_to_equity / 200.0, 0.0, 0.3)

        scenarios: list[StressTestScenario] = []
        impacts: list[float] = []

        for s in _SCENARIOS:
            # Base market impact through beta
            market_impact = s["market_decline_pct"] * beta

            # Sector-specific premium/discount
            sector_premium = 0.0
            overrides = s.get("sector_overrides", {})
            if sector in overrides:
                sector_premium = overrides[sector]

            # Apply leverage amplifier
            additional = {"sector_premium": sector_premium, "leverage_amp": leverage_amp}
            estimated_impact = (market_impact + sector_premium) * leverage_amp

            scenarios.append(StressTestScenario(
                name=s["name"],
                description=s["description"],
                rate_shock_bps=s["rate_shock_bps"],
                market_decline_pct=s["market_decline_pct"],
                beta=beta,
                estimated_impact_pct=round(estimated_impact, 4),
                additional_factors=additional,
            ))
            impacts.append(estimated_impact)

        # Aggregate metrics
        sorted_impacts = sorted(impacts)  # Most negative first
        worst_case = sorted_impacts[0]
        expected_shortfall = sum(sorted_impacts[:2]) / 2.0  # Mean of worst 2

        # Risk budget: if max position deployed, what % of NAV at risk?
        position_value = portfolio_nav * (max_position_pct / 100.0)
        dollar_risk = position_value * abs(worst_case)
        risk_budget_used = (dollar_risk / portfolio_nav) * 100 if portfolio_nav > 0 else 0.0

        # Stress score: 0-100 (100 = resilient)
        # worst_case of -0.30 → score = 100 + (-0.30) * 200 = 40
        stress_score = _clamp(100 + worst_case * 200, 0, 100)

        return StressTestResult(
            symbol=symbol,
            current_price=current_price,
            beta=beta,
            scenarios=scenarios,
            worst_case_impact_pct=round(worst_case, 4),
            expected_shortfall_pct=round(expected_shortfall, 4),
            risk_budget_used_pct=round(risk_budget_used, 2),
            stress_score=round(stress_score, 1),
        )

    except Exception as exc:
        logger.warning("Stress test failed for %s: %s", symbol, exc)
        return None
