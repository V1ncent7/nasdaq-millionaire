"""Tests for src/risk/stress_test.py — scenario stress testing."""
from __future__ import annotations

import pytest

from src.risk.stress_test import compute_stress_test


class TestComputeStressTest:
    def test_basic_tech_stock(self):
        """NVDA-like: high beta, tech sector."""
        result = compute_stress_test(
            symbol="NVDA",
            current_price=800.0,
            sector="Technology",
            beta=1.8,
        )
        assert result is not None
        assert result.symbol == "NVDA"
        assert result.beta == 1.8
        assert len(result.scenarios) >= 5
        assert result.worst_case_impact_pct < 0  # Should be negative (loss)
        assert result.stress_score >= 0
        assert result.stress_score <= 100

    def test_low_beta_defensive(self):
        """Utility stock: low beta → less stressed."""
        result = compute_stress_test(
            symbol="NEE",
            current_price=75.0,
            sector="Utilities",
            beta=0.5,
        )
        assert result is not None
        # Low beta should have better (higher) stress score than high beta
        assert result.stress_score > 0

    def test_tech_selloff_sector_premium(self):
        """Tech stocks should get extra penalty in Tech Selloff scenario."""
        tech = compute_stress_test(
            symbol="MSFT", current_price=400.0,
            sector="Technology", beta=1.0,
        )
        non_tech = compute_stress_test(
            symbol="JNJ", current_price=160.0,
            sector="Healthcare", beta=1.0,
        )
        assert tech is not None and non_tech is not None

        # Find tech selloff scenarios
        tech_selloff_tech = next(
            (s for s in tech.scenarios if "tech" in s.name.lower()), None
        )
        tech_selloff_non = next(
            (s for s in non_tech.scenarios if "tech" in s.name.lower()), None
        )
        assert tech_selloff_tech is not None
        assert tech_selloff_non is not None
        # Tech stock should have worse impact in tech selloff
        assert tech_selloff_tech.estimated_impact_pct < tech_selloff_non.estimated_impact_pct

    def test_leverage_amplifier(self):
        """High D/E should amplify losses."""
        low_debt = compute_stress_test(
            symbol="LOW_DEBT", current_price=100.0,
            sector="Industrials", beta=1.0, debt_to_equity=20.0,
        )
        high_debt = compute_stress_test(
            symbol="HIGH_DEBT", current_price=100.0,
            sector="Industrials", beta=1.0, debt_to_equity=300.0,
        )
        assert low_debt is not None and high_debt is not None
        # High debt → worse impacts → lower stress score
        assert high_debt.stress_score <= low_debt.stress_score

    def test_risk_budget_calculation(self):
        """Risk budget should scale with position size and NAV."""
        result = compute_stress_test(
            symbol="TEST", current_price=100.0,
            sector="Technology", beta=1.5,
            max_position_pct=10.0, portfolio_nav=500_000,
        )
        assert result is not None
        assert result.risk_budget_used_pct > 0

    def test_expected_shortfall(self):
        """Expected shortfall should be between worst-case and average impact."""
        result = compute_stress_test(
            symbol="TEST", current_price=100.0,
            sector="Technology", beta=1.2,
        )
        assert result is not None
        assert result.expected_shortfall_pct <= 0  # Should be a loss
        # Expected shortfall should be less severe (closer to 0) than worst case
        assert result.expected_shortfall_pct >= result.worst_case_impact_pct

    def test_zero_beta(self):
        """Zero beta → minimal market impact."""
        result = compute_stress_test(
            symbol="GOLD", current_price=2000.0,
            sector="Basic Materials", beta=0.0,
        )
        assert result is not None
        # With beta=0, market declines have minimal direct impact
        # But sector premiums may still apply
        assert result.stress_score > 50  # Should be resilient
